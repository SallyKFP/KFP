import hashlib
import json
import logging
import math
import os
import re
import threading
import time
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import date, time as dt_time
from typing import Callable

from core.confirmation import BOOKING_CONFIRMATION_INSTRUCTION, is_short_acknowledgement
from core.dashboard_store import normalize_phone
from core.patient_dates import validate_patient_dob
from modules.booking.calendar import validate_patient_age_group

logger = logging.getLogger(__name__)

BOOKING_FIELDS = (
    ("service", "Service"),
    ("date", "Date"),
    ("time", "Time"),
    ("child_name", "Patient"),
    ("parent_name", "Parent"),
    ("referral_name", "Referral"),
    ("patient_resides_in_singapore", "Patient resides in Singapore"),
    ("location", "Location"),
)

OBSERVATIONS_INSTRUCTION = (
    "Optional: To share general observations or concerns about your child with the "
    "consultant, reply NOTE: followed by your message. Please do not include specific "
    "or sensitive health details. Your note will be provided to the consultant "
    "prior to the appointment."
)

_GENERAL_ACTIVITY = re.compile(
    r"\b(?:she|he|they|my child|my daughter|my son)\s+"
    r"(?:likes|loves|enjoys|prefers)\s+"
    r"(?:(?:playing with|playing|reading|drawing|listening to)\s+)?"
    r"(?:blocks|toys|books|music|puzzles|dolls|cars|drawing|painting|singing|dancing)"
    r"\b",
    re.IGNORECASE,
)


def extract_general_observations(history: list[dict], user_text: str) -> str | None:
    """Conservatively extract a non-clinical activity stated by the parent."""
    messages = [*history, {"role": "user", "content": user_text}]
    for message in reversed(messages):
        if message.get("role") == "assistant" and "appointment confirmed" in str(message.get("content", "")).casefold():
            break
        if message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, str):
                match = _GENERAL_ACTIVITY.search(content)
                if match:
                    return match.group(0)
    return None


@dataclass(frozen=True)
class PendingBooking:
    details: dict[str, str]
    summary: str
    expires_at: float
    modification: dict | None = None
    awaiting_confirmation: bool = True
    proposed_observations: str | None = None


_REDIS_PREFIX = "pending_booking:v1:"
_redis_client = None


def _default_redis():
    """Shared Redis (REDIS_URL) so a pending booking survives a redeploy; None means memory only."""
    global _redis_client
    if _redis_client is None:
        url = os.environ.get("REDIS_URL")
        if url:
            import redis
            _redis_client = redis.from_url(
                url, decode_responses=True, socket_connect_timeout=3, socket_timeout=3,
            )
    return _redis_client


def _redis_key(key: str) -> str:
    # Hashed so the phone number or chat id is not readable in the key name.
    return _REDIS_PREFIX + hashlib.sha256(key.encode()).hexdigest()


class PendingBookings:
    """Pending booking summaries per conversation.

    Redis (when configured) is the source of truth and expires them after the TTL.
    A copy is also kept in memory: it serves as the fallback when Redis fails.
    """

    def __init__(
        self, ttl: int = 24 * 60 * 60, clock: Callable[[], float] = time.monotonic,
        redis_factory: Callable[[], object | None] | None = None,
    ):
        self._ttl = ttl
        self._clock = clock
        self._redis_factory = redis_factory
        self._items: dict[str, PendingBooking] = {}
        self._timers: dict[str, threading.Timer] = {}
        self._lock = threading.Lock()

    def _expire(self, key: str, expires_at: float) -> None:
        with self._lock:
            record = self._items.get(key)
            if record and record.expires_at == expires_at:
                self._items.pop(key, None)
                self._timers.pop(key, None)

    def _redis(self):
        if self._redis_factory is None:
            return None
        try:
            return self._redis_factory()
        except Exception:
            logger.error("Pending booking store unavailable; using memory")
            return None

    def _load(self, key: str) -> PendingBooking | None:
        """Caller holds the lock."""
        client = self._redis()
        if client is not None:
            try:
                raw = client.get(_redis_key(key))
                if raw is not None:
                    ttl_ms = client.pttl(_redis_key(key))
                    data = json.loads(raw)
                    remaining = ttl_ms / 1000 if ttl_ms and ttl_ms > 0 else self._ttl
                    return PendingBooking(
                        details=data["details"], summary=data["summary"],
                        expires_at=self._clock() + remaining,
                        modification=data.get("modification"),
                        awaiting_confirmation=data.get("awaiting_confirmation", True),
                        proposed_observations=data.get("proposed_observations"),
                    )
            except Exception:
                logger.error("Pending booking store read failed; using memory")
        record = self._items.get(key)
        if record and record.expires_at <= self._clock():
            self._discard(key)
            return None
        return record

    def _save(self, key: str, record: PendingBooking) -> None:
        """Caller holds the lock."""
        self._items[key] = record
        client = self._redis()
        if client is None:
            return
        try:
            remaining = max(1, math.ceil(record.expires_at - self._clock()))
            client.setex(_redis_key(key), remaining, json.dumps({
                "details": record.details, "summary": record.summary,
                "modification": record.modification,
                "awaiting_confirmation": record.awaiting_confirmation,
                "proposed_observations": record.proposed_observations,
            }, ensure_ascii=False))
        except Exception:
            logger.error("Pending booking store write failed; kept in memory")

    def _discard(self, key: str) -> None:
        """Caller holds the lock."""
        self._items.pop(key, None)
        timer = self._timers.pop(key, None)
        if timer:
            timer.cancel()
        client = self._redis()
        if client is not None:
            try:
                client.delete(_redis_key(key))
            except Exception:
                logger.error("Pending booking store delete failed")

    def put(
        self, key: str, details: dict, modification: dict | None = None,
        proposed_observations: str | None = None,
        *, timezone: str = "UTC",
    ) -> PendingBooking:
        """Replace the saved booking only after the new details pass validation."""
        normalized = validate_details(details, timezone=timezone)
        if modification:
            patient = modification.get("patient_name", "")
            if (
                not modification.get("id")
                or not isinstance(patient, str)
                or not patient.strip()
                or patient.strip().casefold() != normalized["child_name"].casefold()
            ):
                raise ValueError(
                    "I couldn't verify which patient's appointment is being changed. "
                    "Please contact the clinic for assistance."
                )
        summary = format_summary(normalized, proposed_observations)
        if modification:
            summary += (
                "\n\nThis will replace the existing appointment for "
                f"{normalized['child_name']} on {modification.get('date', 'the previously selected date')} "
                f"at {modification.get('time', 'the previously selected time')}."
            )
        record = PendingBooking(
            normalized, summary, self._clock() + self._ttl, deepcopy(modification),
            proposed_observations=proposed_observations,
        )
        with self._lock:
            timer = self._timers.pop(key, None)
            if timer:
                timer.cancel()
            self._save(key, record)
            if self._clock is time.monotonic:
                timer = threading.Timer(self._ttl, self._expire, args=(key, record.expires_at))
                timer.daemon = True
                self._timers[key] = timer
                timer.start()
        return record

    def get(self, key: str) -> PendingBooking | None:
        with self._lock:
            return self._load(key)

    def take(self, key: str) -> PendingBooking | None:
        with self._lock:
            record = self._load(key)
            if record and (not record.awaiting_confirmation or record.proposed_observations is not None):
                return None
            self._discard(key)
            return record if record and record.expires_at > self._clock() else None

    def invalidate(self, key: str) -> None:
        with self._lock:
            record = self._load(key)
            if record:
                self._save(key, replace(record, awaiting_confirmation=False))

    def set_observations(self, key: str, text: str | None) -> PendingBooking:
        note = " ".join(text.split()) if text is not None else None
        if note is not None and (not note or len(note) > 1500):
            raise ValueError("Please provide a note of 1 to 1500 characters after NOTE:.")
        with self._lock:
            record = self._load(key)
            if not record or record.expires_at <= self._clock() or not record.awaiting_confirmation:
                raise ValueError("There is no active booking summary. Please prepare a new booking first.")
            details = dict(record.details)
            details.pop("observations", None)
            summary = format_summary(details, note)
            if record.modification:
                summary += (
                    "\n\nThis will replace the existing appointment for "
                    f"{details['child_name']} on {record.modification.get('date', 'the previously selected date')} "
                    f"at {record.modification.get('time', 'the previously selected time')}."
                )
            updated = replace(record, details=details, summary=summary, proposed_observations=note)
            self._save(key, updated)
            return updated

    def approve_observations(self, key: str) -> PendingBooking:
        with self._lock:
            record = self._load(key)
            if (
                not record or record.expires_at <= self._clock()
                or not record.awaiting_confirmation or record.proposed_observations is None
            ):
                raise ValueError("There is no proposed note to approve.")
            details = {**record.details, "observations": record.proposed_observations}
            summary = format_summary(details)
            if record.modification:
                summary += (
                    "\n\nThis will replace the existing appointment for "
                    f"{details['child_name']} on {record.modification.get('date', 'the previously selected date')} "
                    f"at {record.modification.get('time', 'the previously selected time')}."
                )
            updated = replace(record, details=details, summary=summary, proposed_observations=None)
            self._save(key, updated)
            return updated

    def clear(self, key: str) -> None:
        with self._lock:
            self._discard(key)


REFERRAL_QUESTION = (
    "Thanks. Who is the referring doctor or professional for this patient? "
    "If there is no referral, just say so."
)


def patient_facing_error(message: str) -> str:
    """Turn an internal field-validation error into a question the patient can answer."""
    if message == "Please provide a valid Referral.":
        return REFERRAL_QUESTION
    return message


_FOLLOW_UP = re.compile(r"\bfollow[- ]?up\b", re.IGNORECASE)


def is_follow_up_service(service: object) -> bool:
    return isinstance(service, str) and bool(_FOLLOW_UP.search(service))


def validate_details(details: dict, *, timezone: str = "UTC") -> dict[str, str]:
    if is_follow_up_service(details.get("service")):
        # A follow-up patient has already been seen here: no referral or residence questions.
        details = dict(details)
        for key, default in (("referral_name", "None"), ("patient_resides_in_singapore", "yes")):
            if not isinstance(details.get(key), str) or not details[key].strip():
                details[key] = default
    result = {}
    for key, label in BOOKING_FIELDS:
        value = details.get(key)
        if not isinstance(value, str) or not value.strip() or "\n" in value or "\r" in value:
            raise ValueError(f"Please provide a valid {label}.")
        result[key] = value.strip()
    child_dob = details.get("child_dob")
    patient_age_group = details.get("patient_age_group")
    if child_dob is not None:
        if not isinstance(child_dob, str) or not child_dob.strip() or "\n" in child_dob or "\r" in child_dob:
            raise ValueError("Please provide a valid Patient DOB.")
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", child_dob.strip()):
            raise ValueError("Please provide valid dates (YYYY-MM-DD) and time (HH:MM).")
        try:
            result["child_dob"] = date.fromisoformat(child_dob.strip()).isoformat()
        except ValueError as exc:
            raise ValueError("Please provide valid dates (YYYY-MM-DD) and time (HH:MM).") from exc
        validate_patient_dob(result["child_dob"], timezone)
    elif patient_age_group or not is_follow_up_service(result["service"]):
        # A follow-up patient is already on record here: no date of birth or age range needed.
        result["patient_age_group"] = validate_patient_age_group(patient_age_group)
    booking_phone = details.get("booking_phone")
    if booking_phone is not None:
        if not isinstance(booking_phone, str) or "\n" in booking_phone or "\r" in booking_phone:
            raise ValueError("Please provide a valid booking contact phone number.")
        normalized_phone = normalize_phone(booking_phone)
        if normalized_phone is None:
            raise ValueError(
                "Please provide a valid booking contact phone number, including its country code."
            )
        result["booking_phone"] = f"+{normalized_phone}"
    consultant = details.get("consultant")
    if consultant is not None:
        if not isinstance(consultant, str) or "\n" in consultant or "\r" in consultant:
            raise ValueError("Please provide a valid consultant preference.")
        if consultant.strip() and not _NO_PREFERENCE.fullmatch(consultant.strip()):
            result["consultant"] = consultant.strip()
            if details.get("consultant_auto") == "yes":
                result["consultant_auto"] = "yes"
    observations = details.get("observations")
    if observations is not None:
        if not isinstance(observations, str) or not observations.strip() or len(observations) > 1500:
            raise ValueError("Please provide a note of 1 to 1500 characters.")
        result["observations"] = " ".join(observations.split())
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", result["date"]) or not re.fullmatch(
        r"\d{2}:\d{2}", result["time"]
    ):
        raise ValueError("Please provide valid dates (YYYY-MM-DD) and time (HH:MM).")
    try:
        date.fromisoformat(result["date"])
        dt_time.fromisoformat(result["time"])
    except ValueError as exc:
        raise ValueError("Please provide valid dates (YYYY-MM-DD) and time (HH:MM).") from exc
    if result["patient_resides_in_singapore"].casefold() not in {"yes", "no"}:
        raise ValueError("Please confirm whether the patient resides in Singapore (yes or no).")
    return result


def fill_follow_up_from_record(details: dict, past_events: list[dict]) -> None:
    """For a follow-up, take the age range, contact number and parent name from the patient's last appointment.

    Only the patient named in the booking is matched, and only values the patient already
    gave for that earlier appointment are used (changes ``details``).
    """
    if not is_follow_up_service(details.get("service")):
        return
    name = str(details.get("child_name", "")).strip().casefold()
    event = next(
        (e for e in past_events if name and str(e.get("patient_name", "")).strip().casefold() == name),
        None,
    )
    if event is None:
        return
    if not details.get("child_dob") and not details.get("patient_age_group") and event.get("patient_age_group"):
        details["patient_age_group"] = event["patient_age_group"]
    if not details.get("booking_phone") and event.get("booking_phone"):
        details["booking_phone"] = event["booking_phone"]
    if not str(details.get("parent_name") or "").strip() and event.get("parent_name"):
        details["parent_name"] = event["parent_name"]


_NO_PREFERENCE = re.compile(
    r"(?:no preference|no pref|none|any(?:one)?|either|either one|no|n/?a|not specified|nil)[.!]*",
    re.IGNORECASE,
)


def format_summary(details: dict[str, str], proposed_observations: str | None = None) -> str:
    lines = ["Please check these booking details:"]
    default_follow_up = is_follow_up_service(details.get("service"))
    for key, label in BOOKING_FIELDS:
        if default_follow_up and (key, details[key].casefold()) in {
            ("referral_name", "none"), ("patient_resides_in_singapore", "yes"),
        }:
            continue
        lines.append(f"- {label}: {details[key]}")
        if key == "child_name":
            if details.get("child_dob"):
                lines.append(f"- Patient DOB: {details['child_dob']}")
            elif not default_follow_up and details.get("patient_age_group"):
                lines.append(f"- Patient age range: {details['patient_age_group']}")
    if details.get("booking_phone") and not default_follow_up:
        lines.append(f"- Booking contact phone: {details['booking_phone']}")
    if details.get("consultant"):
        lines.append(f"- Consultant: {details['consultant']}")
    else:
        lines.append("- Consultant: No preference")
    if proposed_observations is not None:
        lines.append(f"- Proposed note for consultant (not yet approved): {proposed_observations}")
        lines.extend([
            "",
            "May I include this note in the consultant's calendar appointment? "
            "Please check that it contains no specific or sensitive health details. "
            "Reply APPROVE NOTE to share it, or REMOVE NOTE to continue without it. "
            "To change it, reply NOTE: followed by the replacement.",
            "The appointment is not booked yet.",
        ])
        return "\n".join(lines)
    if details.get("observations"):
        lines.append(f"- Observations for consultant: {details['observations']}")
        notes_action = "To remove this note, reply REMOVE NOTE."
    else:
        notes_action = "If you prefer not to share anything, reply CONFIRM to continue."
    lines.extend(["", f"{OBSERVATIONS_INSTRUCTION} {notes_action}", "", BOOKING_CONFIRMATION_INSTRUCTION])
    return "\n".join(lines)


def preserve_observations(details: dict, pending: PendingBooking | None) -> None:
    # Only retain a note explicitly submitted by the parent for the same patient.
    details.pop("observations", None)
    if (
        pending
        and pending.details.get("observations")
        and isinstance(details.get("child_name"), str)
        and details["child_name"].strip().casefold() == pending.details["child_name"].casefold()
    ):
        details["observations"] = pending.details["observations"]


def existing_proposal(details: dict, pending: PendingBooking | None) -> str | None:
    if (
        pending and pending.proposed_observations
        and isinstance(details.get("child_name"), str)
        and details["child_name"].strip().casefold() == pending.details["child_name"].casefold()
    ):
        return pending.proposed_observations
    return None


def inherit_modification_consultant(details: dict, modification: dict | None, consultants: list[dict]) -> None:
    if not modification or details.get("consultant"):
        return
    name = modification.get("consultant")
    if not name and modification.get("calendar_id"):
        name = next(
            (item["name"] for item in consultants if item.get("calendar_id") == modification["calendar_id"]),
            None,
        )
    if name:
        details["consultant"] = name
    elif len(consultants) > 1:
        raise ValueError("I couldn't identify the existing appointment's consultant. Please contact the clinic.")


def preserves_pending_booking(text: str) -> bool:
    if is_short_acknowledgement(text):
        return True
    return bool(re.fullmatch(
        r"\s*(?:where (?:is|are) (?:the |your )?(?:clinic|location|office)|"
        r"what(?:'s| is) (?:the |your )?(?:address|location|fee|price|cost|"
        r"cancellation policy|opening hours)|how much (?:is it|does it cost))\s*\??\s*",
        text, re.IGNORECASE,
    ))


_CHANGE_CUE = re.compile(
    r"\b(?:change|changing|instead|reschedul\w*|switch\w*|move|moving|actually|different|rather|"
    r"another|other|earlier|later|cancel\w*|stop|abandon|never ?mind|book|"
    r"tomorrow|today|next|mon(?:day)?|tue(?:s|sday)?|wed(?:nesday)?|thu(?:r|rs|rsday)?|"
    r"fri(?:day)?|sat(?:urday)?|sun(?:day)?|jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|"
    r"may|june?|july?|aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?|"
    r"morning|afternoon|evening|noon|typo|misspell\w*|spelling|spelt|spelled|wrong|my name|"
    r"his name|her name|dob|birthday|born|phone number)\b"
    r"|\d{1,2}\s*(?:am|pm)\b|\b\d{1,2}:\d{2}\b|\b\d{1,2}[/-]\d{1,2}\b|\b\d{4}-\d{2}-\d{2}\b",
    re.IGNORECASE,
)
_QUESTION_START = re.compile(
    r"\s*(?:so\s+|and\s+|ok(?:ay)?,?\s+|just\s+)?(?:who|which|what|whats|what's|when|where|why|how|"
    r"is|are|do|does|did|can|could|will|would|should|may|might|am)\b",
    re.IGNORECASE,
)


# A question that does not open the sentence ("oh before I do that, can I check ...").
_QUESTION_WORD = re.compile(
    r"\b(?:who|which|what|whats|what's|when|where|why|how|is|are|do|does|can|could|will|would|should)\b",
    re.IGNORECASE,
)


def is_booking_side_question(text: str) -> bool:
    """A question about the pending booking that does not change it."""
    if len(text) > 300 or _CHANGE_CUE.search(text):
        return False
    return "?" in text or bool(_QUESTION_START.match(text)) or bool(_QUESTION_WORD.search(text))


_CONSULTANT_WORDS = re.compile(r"\b(?:consultants?|physio(?:therapists?)?s?|therapists?)\b", re.IGNORECASE)


def is_consultant_question(text: str) -> bool:
    return bool(_CONSULTANT_WORDS.search(text)) and is_booking_side_question(text)


_CONFIRM_SENTENCE = re.compile(
    r"[^.!?\n]*\b(?:reply|send|type)\s+[*'\"`]*confirm\b[^.!?\n]*[.!?]?"
    r"|[^.!?\n]*\bother repl(?:y|ies)\b[^.!?\n]*\bnot (?:book|confirm)[^.!?\n]*[.!?]?",
    re.IGNORECASE,
)


def answer_without_confirm_prompt(answer: str) -> str:
    """The AI's answer with any stray summary or "reply CONFIRM" instruction removed."""
    answer = answer.split("Please check these booking details", 1)[0]
    return _CONFIRM_SENTENCE.sub("", answer).strip()


def answer_with_summary(answer: str, summary: str) -> str:
    """Keep the answer to the patient's question, then show the unchanged summary again."""
    answer = answer_without_confirm_prompt(answer)
    return f"{answer}\n\n{summary}" if answer else summary


def consultant_question_reply(details: dict, free_names: list[str], summary: str) -> str:
    chosen = details.get("consultant")
    if chosen and details.get("consultant_auto") == "yes":
        answer = (
            f"{chosen} will see the patient at that date and time. "
            "If you would prefer a different consultant, tell me their name and I will update the summary."
        )
    elif chosen:
        answer = f"The summary below has {chosen} as the consultant."
    else:
        answer = "No consultant has been chosen for this booking yet."
        if free_names:
            answer += f" At that time {_join_names(free_names)} can see the patient."
        answer += (
            " If you do not choose one, the clinic assigns an available consultant when you "
            "confirm, and you will see the name in the booking confirmation. "
            "To request a specific consultant, tell me their name and I will update the summary."
        )
    return f"{answer}\n\n{summary}"


def _join_names(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def has_booking_cancellation(text: str) -> bool:
    if "?" in text and not re.match(r"\s*(?:please\s+)?(?:cancel|stop|abandon)\b", text, re.IGNORECASE):
        return False
    return bool(re.search(r"\b(?:cancel|stop|abandon|never mind|nevermind)\b", text, re.IGNORECASE))


BOOKING_UPDATE_CONTEXT = (
    "A booking summary was already prepared for this patient and the system has saved "
    "every detail in it, including the names, date of birth and phone number. If the "
    "patient's message changes something (service, date, time, location, consultant, a "
    "name or the date of birth), emit booking_draft with the intent and ONLY the fields "
    "the patient changed; leave out every other field, because the system keeps the saved "
    "values. Never repeat, guess or alter a name, date of birth, phone number or referral "
    "the patient did not just change. Include a name or date of birth only when the "
    "patient gave a new one after that summary. If the patient is not changing the "
    "booking, answer normally without booking_draft."
)

_DRAFT_FIELDS = {key for key, _ in BOOKING_FIELDS} | {
    "child_dob", "patient_age_group", "booking_phone", "consultant", "observations",
}
_CORRECTION_CUE = re.compile(
    r"\b(?:typo|misspell\w*|misspelt|spelling|spelt|spelled|wrong(?:ly)?|should be|"
    r"correct(?:ed|ion)?)\b",
    re.IGNORECASE,
)


@dataclass
class DraftMerge:
    details: dict | None = None
    question: str | None = None
    not_given: tuple[str, ...] = ()


def messages_since_summary(history: list[dict], current) -> list:
    """The patient's messages after the last booking summary, plus the current one."""
    start = 0
    for index in range(len(history) - 1, -1, -1):
        message = history[index]
        if (
            message.get("role") == "assistant"
            and str(message.get("content", "")).startswith("Please check these booking details")
        ):
            start = index + 1
            break
    recent = [m for m in history[start:] if m.get("role") == "user"]
    if isinstance(current, str):
        recent.append({"role": "user", "content": current})
    return recent


def _within_one_edit(a: str, b: str) -> bool:
    a, b = a.casefold().strip(), b.casefold().strip()
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) <= 1
    short, long_ = sorted((a, b), key=len)
    return any(long_[:i] + long_[i + 1:] == short for i in range(len(long_)))


def _digits(value: str) -> str | None:
    normalized = normalize_phone(value)
    return normalized or None


def merge_booking_draft(
    saved: "PendingBooking | None", draft: dict, *,
    recent: dict[str, set[str]], user_text: str,
) -> DraftMerge:
    """Apply the fields the model sent onto the saved booking.

    Anything the model leaves out, blanks or garbles keeps its saved value. A name,
    date of birth or phone number changes only if the patient gave it after the last
    summary (``recent``). A different patient name asks the patient first.
    """
    fields = {k: v for k, v in draft.items() if k in _DRAFT_FIELDS}
    if saved is None:
        return DraftMerge(details=dict(draft))
    merged = dict(saved.details)
    if merged.get("consultant_auto") == "yes":
        # The system picked this one; pick again for the new details unless the patient names one.
        merged.pop("consultant", None)
        merged.pop("consultant_auto", None)
    not_given: list[str] = []
    people = recent.get("PERSON", set())
    birth_dates = recent.get("DOB", set())
    phones = {
        digits for kind in ("PHONE_NUMBER", "SG_CONTACT", "IDENTIFIER")
        for value in recent.get(kind, set()) if (digits := _digits(value))
    }

    def text(key):
        value = fields.get(key)
        return value.strip() if isinstance(value, str) and value.strip() else None

    new_dob = text("child_dob")
    dob_given = bool(
        new_dob and new_dob != saved.details.get("child_dob") and new_dob in birth_dates
    )
    new_child = text("child_name")
    if new_child and new_child.casefold() != saved.details["child_name"].casefold():
        if new_child.casefold() not in people:
            not_given.append("child_name")
        elif not (
            dob_given
            or _within_one_edit(new_child, saved.details["child_name"])
            or _CORRECTION_CUE.search(user_text or "")
        ):
            return DraftMerge(question=(
                f"This booking is for {saved.details['child_name']}. Is {new_child} a "
                "different patient? If so, please send that patient's full name and "
                "date of birth together. If you are only correcting the spelling, "
                "please say so and give the corrected full name. Nothing has been "
                "changed on the booking."
            ), not_given=tuple(not_given))
        else:
            merged["child_name"] = new_child

    for key, value in fields.items():
        if not isinstance(value, str) or not value.strip():
            continue
        value = value.strip()
        if key == "child_name":
            continue
        if key == "parent_name":
            if value.casefold() == saved.details["parent_name"].casefold():
                continue
            if value.casefold() in people:
                merged[key] = value
            else:
                not_given.append(key)
        elif key == "child_dob":
            if value == saved.details.get("child_dob"):
                continue
            if value in birth_dates:
                merged[key] = value
                merged.pop("patient_age_group", None)
            else:
                not_given.append(key)
        elif key == "booking_phone":
            digits = _digits(value)
            if digits and digits == _digits(saved.details.get("booking_phone", "")):
                continue
            if digits and digits in phones:
                merged[key] = value
            else:
                not_given.append(key)
        elif key == "patient_age_group" and saved.details.get("child_dob"):
            continue
        elif key == "consultant" and _NO_PREFERENCE.fullmatch(value):
            continue
        else:
            merged[key] = value
    return DraftMerge(details=merged, not_given=tuple(not_given))


def rejected_field(message: str) -> str:
    """Which booking field a validation error is about (a fixed vocabulary, never a value)."""
    for key, label in BOOKING_FIELDS:
        if message == f"Please provide a valid {label}.":
            return key
    if "Patient DOB" in message or "date of birth" in message:
        return "child_dob"
    if "phone" in message:
        return "booking_phone"
    if "consultant" in message:
        return "consultant"
    if "dates" in message:
        return "date"
    return "other"


PENDING_BOOKINGS = PendingBookings(redis_factory=_default_redis)


NO_SUMMARY_CONTEXT = (
    "No booking summary is waiting for this patient: the system has none saved, so "
    "CONFIRM would book nothing. Do not tell the patient to reply CONFIRM and do not "
    "write a summary yourself. If the patient wants to book or review the booking, emit "
    "booking_draft now with every detail already given in this conversation (service, "
    "date, time, location, patient, parent, consultant), and the system will show the "
    "summary. If a detail is missing, ask only for that detail. If the patient only asked "
    "a question, answer it."
)


def mentions_confirm_prompt(text: str) -> bool:
    """True when the AI's reply tells the patient to confirm or looks like a summary."""
    from core.confirmation import is_booking_confirmation_prompt
    return is_booking_confirmation_prompt(text) or bool(_CONFIRM_SENTENCE.search(text))
