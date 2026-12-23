import asyncio
import hashlib
import html
import hmac
import json as json_lib
import logging
import os
import re
import secrets
import time
from contextlib import asynccontextmanager
from datetime import date, datetime, time as dt_time, timedelta
from pathlib import Path
from urllib.parse import parse_qs

import pytz
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse
from starlette.middleware.sessions import SessionMiddleware

from config.loader import load_config
from core.ai import (
    attendance_confirmation_details,
    booking_confirmation_guidance,
    consultant_expertise_answer,
    extract_booking_intent,
    get_ai_response,
    is_consultant_expertise_question,
    is_past_appointment_lookup_request,
    is_returning_patient_hint,
    load_knowledge,
    parse_month_appointment_lookup,
    remove_clinical_review_notices,
)
from core.contact_names import format_patient_parent_label
from core.handover import (
    BOOKING_HANDOVER_REPLY,
    HANDOVER_PAUSE_FAILURE_REPLY,
    UNSUPPORTED_FILE_HANDOVER_REASON,
    compose_handover_reply,
    handover_reason,
    is_consultation_booking_request,
    pause_dashboard_for_handover,
)
from core.dashboard_store import ContextGapError, DashboardStore, normalize_phone
from core import cancel_batch
from core.confirmation import (
    BOOKING_CONFIRMATION_INSTRUCTION,
    BOOKING_NOT_CONFIRMED,
    REMINDER_NOT_CONFIRMED,
    awaiting_booking_information,
    is_cancellation_policy_question,
    is_booking_confirmation_prompt,
    is_exact_reply,
    is_short_acknowledgement,
)
from core.history import MessageRevoked, get_history
from core.followups import (
    FOLLOWUP_DELAY_SECONDS,
    is_general_enquiry,
    patient_message_timestamp,
    send_due_followups,
)
from core.booking_log import not_given, rejected
from core.privacy import PRIVACY_UNAVAILABLE, PrivacyError, references_in, remember_calendar_events, warm_privacy
from core.patient_dates import validate_patient_dob
from core.pending_booking import (
    BOOKING_UPDATE_CONTEXT,
    NO_SUMMARY_CONTEXT,
    mentions_confirm_prompt,
    patient_facing_error,
    PENDING_BOOKINGS,
    merge_booking_draft,
    messages_since_summary,
    rejected_field,
    existing_proposal,
    extract_general_observations,
    has_booking_cancellation,
    fill_follow_up_from_record,
    is_follow_up_service,
    inherit_modification_consultant,
    preserve_observations,
    preserves_pending_booking,
    answer_with_summary,
    answer_without_confirm_prompt,
    consultant_question_reply,
    is_booking_side_question,
    is_consultant_question,
)
from core.rescheduling import is_within_rescheduling_window
from core.whatsapp import (
    DialogClient,
    WhatsAppClient,
    validate_360dialog_webhook_signature,
    validate_webhook_signature,
)
from modules.booking.calendar import (
    CalendarClient,
    Slot,
    patient_age_group,
    validate_patient_age_group,
    validate_booking_slot,
)
from modules.booking.availability import (
    availability_range_with_time_constraints, check_availability_range, check_slot_availability,
)
from modules.booking.consultants import (
    allocate_consultant,
    apply_default_consultant,
    configured_consultants,
    consultant_slot_is_reserved,
    free_consultant_names,
    resolve_consultant,
)
from modules.payments.mercadopago import MPClient, validate_mp_signature
from reminders.scheduler import (
    cancel_reminder_lifecycles,
    extract_phone_from_description,
    format_reminder_template_parameters,
    restore_reminder_lifecycles,
    reminder_awaiting_confirmation,
    reminder_confirmation_deadline_passed,
    run_attendance_sync,
    run_daily_reminders,
    schedule_reminder_lifecycle,
    seconds_until_next_reminder as _seconds_until_next_reminder,
    send_reminders,
)

logger = logging.getLogger(__name__)

# Consultant picked during a slot check, keyed by (phone, service, date, time, location),
# so the booking made right after keeps that consultant.
_pending_consultant_assignments: dict[tuple[str, str, str, str, str], str] = {}


def _consultant_assignment_key(phone: str, intent: dict) -> tuple[str, str, str, str, str] | None:
    values = tuple(str(intent.get(k, "")).strip() for k in ("service", "date", "time", "location"))
    return (phone, *values) if all(values) else None

_PERSON_REFERENCE = re.compile(r"<PII_PERSON_[0-9a-f]{32}>")
_DOB_REFERENCE = re.compile(r"<PII_DOB_[0-9a-f]{32}>")
_BOOKING_DETAILS_REQUIRED = (
    "Before I check appointment times, please provide:\n"
    "- The service you would like to book\n"
    "- The patient's full name and date of birth\n"
    "- Your full name as the parent or guardian\n"
    "- Whether the patient resides in Singapore\n"
    "- The referring person's name, or confirm that there is no referral"
)


_FOLLOW_UP_DETAILS_REQUIRED = (
    "Before I check appointment times, please provide:\n"
    "- The patient's full name\n"
    "- Your full name as the parent or guardian"
)


def _details_required_message(service: object) -> str:
    return _FOLLOW_UP_DETAILS_REQUIRED if is_follow_up_service(service) else _BOOKING_DETAILS_REQUIRED


def _booking_details_provided(
    history: list[dict], sanitized_user_message, *, follow_up: bool = False,
) -> bool:
    """True once this conversation holds two names (patient, parent) and a date of birth.

    A follow-up needs only the two names.

    Works on privacy references only, so no patient data is read here.
    """
    text = "\n".join(str(message.get("content", "")) for message in history)
    text += "\n" + str(sanitized_user_message or "")
    return len(set(_PERSON_REFERENCE.findall(text))) >= 2 and (
        follow_up or bool(_DOB_REFERENCE.search(text))
    )



CONFIG = load_config()
KNOWLEDGE = load_knowledge()
HISTORY = get_history(config=CONFIG, knowledge=KNOWLEDGE)

_dashboard_store: DashboardStore | None = None


WHATSAPP_PROVIDER = os.environ.get("WHATSAPP_PROVIDER", "meta").strip().lower()
if WHATSAPP_PROVIDER == "meta":
    WA = WhatsAppClient(
        phone_number_id=os.environ["WHATSAPP_PHONE_NUMBER_ID"],
        access_token=os.environ["WHATSAPP_ACCESS_TOKEN"],
    )
    WHATSAPP_WEBHOOK_SECRET = os.environ["WHATSAPP_APP_SECRET"]
elif WHATSAPP_PROVIDER == "360dialog":
    WA = DialogClient(
        api_key=os.environ["D360_API_KEY"],
        messaging_api_url=os.environ["D360_MESSAGING_API_URL"],
    )
    WHATSAPP_WEBHOOK_SECRET = os.environ["D360_PLATFORM_SECRET"]
else:
    raise RuntimeError("WHATSAPP_PROVIDER must be 'meta' or '360dialog'.")
VERIFY_TOKEN = os.environ.get("WHATSAPP_VERIFY_TOKEN", "")
INTERNAL_SECRET = os.environ.get("INTERNAL_SECRET", "")
MP_WEBHOOK_SECRET = os.environ.get("MP_WEBHOOK_SECRET", "")

_calendar_client: CalendarClient | None = None
_calendar_clients: dict[str, CalendarClient] = {}
_mp_client: MPClient | None = None
_pending_redis = None

# In-memory fallback for pending operations (used when Redis is not available)
_pending_modifications: dict[str, dict] = {}
_pending_cancellations: dict[str, list[dict]] = {}
_pending_month_lookups: dict[str, tuple[dict, float]] = {}
_message_locks: dict[str, float] = {}  # phone -> lock expiry timestamp

# Keywords that indicate the user wants to modify an existing booking
_MODIFICATION_KEYWORDS = {"change", "modify", "move", "reschedule", "switch", "postpone", "cambiar", "modificar", "mover", "reprogramar"}
_BOOKING_REQUEST = re.compile(
    r"\b(?:book(?:ing)?|schedule|arrange|make)\b"
    r"|\b(?:another|new|follow[- ]?up)\s+(?:appointment|session)\b"
    r"|\b(?:would like|want|need)\s+(?:a\s+)?follow[- ]?up\b"
    r"|\bappointment\b.{0,20}\bagain\b",
    re.IGNORECASE,
)


def _returning_patient_lookup_needed(user_text: str, history: list[dict]) -> bool:
    if _BOOKING_REQUEST.search(user_text) or is_returning_patient_hint(user_text):
        return True
    if awaiting_booking_information(history):
        return True
    last_assistant = next(
        (message.get("content", "") for message in reversed(history)
         if message.get("role") == "assistant"),
        "",
    )
    if not re.search(
        r"\b(?:dates?|times?|slots?|available|availability|free)\b",
        last_assistant,
        re.IGNORECASE,
    ):
        return False
    return any(
        message.get("role") == "user"
        and (
            _BOOKING_REQUEST.search(message.get("content", ""))
            or is_returning_patient_hint(message.get("content", ""))
        )
        for message in history
    )


REMINDER_HISTORY_NOTE = (
    "[Appointment reminder sent. Waiting for the patient to reply YES to confirm attendance.]"
)
CANCELLATION_HISTORY_NOTE = (
    "[Appointment cancelled because attendance was not confirmed in time.]"
)


def _record_template_in_history(phone: str, note: str) -> None:
    """Template messages are sent outside the chat flow; record them so a stale
    earlier question is not mistaken for the last thing the patient was asked."""
    try:
        HISTORY.add(phone, "assistant", note)
    except Exception:
        logger.error("Template message not recorded in history")


async def _send_whatsapp_lifecycle_template(
    template_key: str,
    event: dict,
    consultant_name: str,
    deadline: datetime,
    include_deadline: bool = False,
) -> None:
    phone = extract_phone_from_description(event.get("description", ""))
    if not phone:
        raise ValueError(f"Unable to send reminder for event {event.get('id')}: no phone number")
    template = CONFIG["reminders"][template_key]
    await WA.send_template(
        phone,
        template["name"],
        template["language_code"],
        format_reminder_template_parameters(
            event,
            consultant_name,
            deadline if include_deadline else None,
        ),
    )
    _record_template_in_history(
        phone,
        CANCELLATION_HISTORY_NOTE
        if template_key == "whatsapp_cancellation_template"
        else REMINDER_HISTORY_NOTE,
    )


def _schedule_whatsapp_reminder_lifecycle(
    calendar_service,
    calendar_id: str,
    event: dict,
    consultant_name: str,
) -> None:
    async def send_second(current_event: dict, current_consultant: str, deadline: datetime):
        await _send_whatsapp_lifecycle_template(
            "whatsapp_followup_template",
            current_event,
            current_consultant,
            deadline,
        )

    async def send_cancellation(current_event: dict, current_consultant: str, deadline: datetime):
        await _send_whatsapp_lifecycle_template(
            "whatsapp_cancellation_template",
            current_event,
            current_consultant,
            deadline,
            include_deadline=True,
        )

    schedule_reminder_lifecycle(
        CONFIG,
        calendar_service,
        calendar_id,
        event,
        "whatsapp",
        consultant_name,
        send_second,
        send_cancellation,
        should_send=_reminder_allowed,
    )


async def _restore_whatsapp_reminder_lifecycles(calendar_service) -> None:
    async def send_second(event: dict, consultant_name: str, deadline: datetime):
        await _send_whatsapp_lifecycle_template(
            "whatsapp_followup_template",
            event,
            consultant_name,
            deadline,
        )

    async def send_cancellation(event: dict, consultant_name: str, deadline: datetime):
        await _send_whatsapp_lifecycle_template(
            "whatsapp_cancellation_template",
            event,
            consultant_name,
            deadline,
            include_deadline=True,
        )

    await restore_reminder_lifecycles(
        CONFIG,
        calendar_service,
        "whatsapp",
        send_second,
        send_cancellation,
        should_send=_reminder_allowed,
    )


_SATURDAY_RESCHEDULING_MESSAGE = (
    "Saturday appointments are prepaid at SGD 300 for a single intervention and are "
    "non-refundable. Rescheduling is allowed only when requested more than 36 hours "
    "before the appointment. Within or exactly 36 hours, a valid medical certificate "
    "(MC) is required; without one, the appointment must be cancelled and a new "
    "booking made from scratch, and the 100% cancellation charge applies. Saturday "
    "appointment changes must be handled by the administrative team, so please "
    "contact the clinic directly."
)
_RESCHEDULING_MC_QUESTION = (
    "This appointment is within 36 hours. Rescheduling is only possible if you have "
    "a valid medical certificate (MC). Do you have a valid MC? Please reply YES or NO. "
    "Without one, you will need to cancel and make a new booking from scratch, "
    "providing all booking details again; the 100% cancellation charge applies."
)


def _get_mp_client() -> MPClient | None:
    if not CONFIG.get("modules", {}).get("payments"):
        return None
    global _mp_client
    if _mp_client is None:
        sandbox = CONFIG.get("payments", {}).get("sandbox", True)
        _mp_client = MPClient(sandbox=sandbox)
    return _mp_client


def _get_pending_payment_redis():
    global _pending_redis
    if _pending_redis is None:
        redis_url = os.environ.get("REDIS_URL")
        if redis_url:
            import redis
            _pending_redis = redis.from_url(redis_url, decode_responses=True)
    return _pending_redis


def _acquire_message_lock(phone: str, ttl: int = 15) -> bool:
    """Try to acquire a processing lock for this phone. Returns True if acquired."""
    r = _get_pending_payment_redis()
    if r:
        key = f"msg_lock:{phone}"
        return bool(r.set(key, "1", nx=True, ex=ttl))
    # In-memory fallback
    import time
    now = time.time()
    expiry = _message_locks.get(phone, 0)
    if now < expiry:
        return False  # Lock still held
    _message_locks[phone] = now + ttl
    return True


_seen_message_ids: dict[str, float] = {}  # WhatsApp message id -> expiry timestamp
MESSAGE_DEDUPE_TTL = 7 * 24 * 60 * 60
# Patient messages delivered later than this after they were sent (provider
# retries, downtime) are saved to history but not answered.
STALE_MESSAGE_SECONDS = 10 * 60


def _first_delivery(phone: str, message_id: str | None) -> bool:
    """True the first time a WhatsApp message id arrives; False for provider retries.

    The provider resends a webhook it did not get an answer to within a few
    seconds, which would otherwise produce the same reply several times.
    """
    if not isinstance(message_id, str) or not message_id.strip():
        return True
    seen_key = f"{phone}:{message_id}"
    r = _get_pending_payment_redis()
    if r:
        try:
            return bool(r.set(f"msg_seen:{seen_key}", "1", nx=True, ex=MESSAGE_DEDUPE_TTL))
        except Exception:
            logger.error('Could not check for duplicate message; processing it')
            return True
    import time
    now = time.time()
    for key in [k for k, expiry in _seen_message_ids.items() if expiry <= now]:
        del _seen_message_ids[key]
    if seen_key in _seen_message_ids:
        return False
    _seen_message_ids[seen_key] = now + MESSAGE_DEDUPE_TTL
    return True


def _forget_delivery(phone: str, message_id: str | None) -> None:
    """Let the provider's retry through when processing failed unexpectedly."""
    if not isinstance(message_id, str) or not message_id.strip():
        return
    seen_key = f"{phone}:{message_id}"
    r = _get_pending_payment_redis()
    if r:
        try:
            r.delete(f"msg_seen:{seen_key}")
        except Exception:
            pass
    else:
        _seen_message_ids.pop(seen_key, None)


def _release_message_lock(phone: str):
    r = _get_pending_payment_redis()
    if r:
        r.delete(f"msg_lock:{phone}")
    else:
        _message_locks.pop(phone, None)


def _save_pending_modification(phone: str, event: dict, ttl: int = 600):
    """Store event pending modification (will be deleted when new booking is confirmed)."""
    r = _get_pending_payment_redis()
    if r:
        r.setex(f"pending_modification:{phone}", ttl, json_lib.dumps(event))
    else:
        _pending_modifications[phone] = event


def _get_pending_modification(phone: str) -> dict | None:
    r = _get_pending_payment_redis()
    if r:
        raw = r.get(f"pending_modification:{phone}")
        if raw:
            return json_lib.loads(raw)
        return None
    return _pending_modifications.get(phone)


def _delete_pending_modification(phone: str):
    r = _get_pending_payment_redis()
    if r:
        r.delete(f"pending_modification:{phone}")
    else:
        _pending_modifications.pop(phone, None)


def _save_pending_cancellation(phone: str, events: list[dict], ttl: int = 600):
    """Store events pending cancellation for this phone (10 min TTL)."""
    r = _get_pending_payment_redis()
    if r:
        r.setex(f"pending_cancellation:{phone}", ttl, json_lib.dumps(events))
    else:
        _pending_cancellations[phone] = events


def _get_pending_cancellation(phone: str) -> list[dict] | None:
    """Get events pending cancellation for this phone."""
    r = _get_pending_payment_redis()
    if r:
        raw = r.get(f"pending_cancellation:{phone}")
        if raw:
            return json_lib.loads(raw)
        return None
    return _pending_cancellations.get(phone)


def _delete_pending_cancellation(phone: str):
    r = _get_pending_payment_redis()
    if r:
        r.delete(f"pending_cancellation:{phone}")
    else:
        _pending_cancellations.pop(phone, None)


def _save_pending_month_lookup(
    phone: str,
    month: int,
    direction: str | None,
    ttl: int = 600,
):
    data = {"month": month, "direction": direction}
    r = _get_pending_payment_redis()
    if r:
        r.setex(f"pending_month_lookup:{phone}", ttl, json_lib.dumps(data))
    else:
        import time
        _pending_month_lookups[phone] = (data, time.monotonic() + ttl)


def _get_pending_month_lookup(phone: str) -> dict | None:
    r = _get_pending_payment_redis()
    if r:
        raw = r.get(f"pending_month_lookup:{phone}")
        return json_lib.loads(raw) if raw else None
    import time
    pending = _pending_month_lookups.get(phone)
    if pending and time.monotonic() < pending[1]:
        return pending[0]
    _pending_month_lookups.pop(phone, None)
    return None


def _delete_pending_month_lookup(phone: str):
    r = _get_pending_payment_redis()
    if r:
        r.delete(f"pending_month_lookup:{phone}")
    else:
        _pending_month_lookups.pop(phone, None)


def _save_pending_payment(phone: str, data: dict, ttl: int = 1800):
    """Store pending payment keyed by phone (used as external_reference in MP)."""
    r = _get_pending_payment_redis()
    if r:
        r.setex(f"pending_payment:{phone}", ttl, json_lib.dumps(data))


def _get_and_delete_pending_payment(payment: dict) -> dict | None:
    """Look up pending payment using external_reference from the MP payment object."""
    r = _get_pending_payment_redis()
    if not r:
        return None
    phone = payment.get("external_reference", "")
    if not phone:
        return None
    key = f"pending_payment:{phone}"
    raw = r.get(key)
    if raw:
        r.delete(key)
        return json_lib.loads(raw)
    return None


def _configured_calendar_consultants() -> list[dict]:
    return configured_consultants(CONFIG.get("booking", {}))


def _get_calendar_client(
    consultant_name: str | None = None,
    *,
    calendar_id: str | None = None,
) -> CalendarClient | None:
    if not CONFIG.get("modules", {}).get("booking"):
        return None
    global _calendar_client
    booking_cfg = CONFIG["booking"]
    consultants = _configured_calendar_consultants()
    consultant = None
    if calendar_id:
        consultant = next(
            (item for item in consultants if item["calendar_id"] == calendar_id),
            None,
        )
        if consultant is None and booking_cfg.get("calendar_id") != calendar_id:
            raise ValueError("The calendar for this appointment is not configured.")
    elif consultants:
        consultant = resolve_consultant(booking_cfg, consultant_name)

    target_calendar_id = (
        calendar_id
        or (consultant["calendar_id"] if consultant else booking_cfg["calendar_id"])
    )
    existing = _calendar_clients.get(target_calendar_id)
    if existing is not None:
        return existing
    if target_calendar_id == booking_cfg.get("calendar_id") and _calendar_client is not None:
        return _calendar_client

    client = CalendarClient(
            calendar_id=target_calendar_id,
            calendar_owner_email=(
                consultant.get("calendar_owner_email", booking_cfg.get("calendar_owner_email", ""))
                if consultant
                else booking_cfg["calendar_owner_email"]
            ),
            business_hours=booking_cfg["business_hours"],
            timezone=CONFIG["client"].get("timezone", "America/Argentina/Buenos_Aires"),
        )
    _calendar_clients[target_calendar_id] = client
    if target_calendar_id == booking_cfg.get("calendar_id"):
        _calendar_client = client
    return client


def _get_calendar_clients() -> list[CalendarClient]:
    consultants = _configured_calendar_consultants()
    if consultants:
        return [
            _get_calendar_client(consultant["name"])
            for consultant in consultants
        ]
    calendar = _get_calendar_client()
    return [calendar] if calendar else []


def _calendar_client_for_event(event: dict) -> CalendarClient | None:
    calendar_id = event.get("calendar_id")
    if calendar_id:
        return _get_calendar_client(calendar_id=calendar_id)
    return _get_calendar_client()


def _find_upcoming_events_by_phone(phone: str) -> list[dict]:
    events = []
    consultants = _configured_calendar_consultants()
    if consultants:
        calendars = [
            (consultant["name"], _get_calendar_client(consultant["name"]))
            for consultant in consultants
        ]
    else:
        calendars = [("", _get_calendar_client())]
    for consultant_name, calendar in calendars:
        if calendar is None:
            continue
        matching = calendar.find_upcoming_events_by_phone(phone)
        if consultant_name:
            for event in matching:
                event["consultant"] = consultant_name
        events.extend(matching)
    remember_calendar_events(f"whatsapp:{phone}", events)
    return sorted(events, key=lambda event: event.get("start_datetime", ""))


def _find_past_events_by_phone(phone: str) -> list[dict]:
    events = []
    consultants = _configured_calendar_consultants()
    if consultants:
        calendars = [
            (consultant["name"], _get_calendar_client(consultant["name"]))
            for consultant in consultants
        ]
    else:
        calendars = [("", _get_calendar_client())]
    for consultant_name, calendar in calendars:
        if calendar is None:
            continue
        matching = calendar.find_past_events_by_phone(phone)
        if consultant_name:
            for event in matching:
                event["consultant"] = consultant_name
        events.extend(matching)
    remember_calendar_events(f"whatsapp:{phone}", events)
    return sorted(
        events,
        key=lambda event: event.get("start_datetime", ""),
        reverse=True,
    )


def _returning_patient_booking_context(events: list[dict]) -> str:
    """Build minimal prefill context from the most recent event for each patient."""
    latest_by_patient = {}
    for event in events:
        patient_name = str(event.get("patient_name", "")).strip()
        if not patient_name:
            continue
        key = patient_name.casefold()
        if key not in latest_by_patient:
            latest_by_patient[key] = event

    if not latest_by_patient:
        return ""

    services = CONFIG.get("booking", {}).get("services", [])
    follow_up_service = next(
        (
            item["name"] for item in services
            if re.search(r"\bfollow[- ]?up\b", item.get("name", ""), re.IGNORECASE)
        ),
        None,
    )
    lines = [
        "Internal returning-patient suggestions from recent appointments matching this WhatsApp number.",
        "The number may be shared by family members. Ask which patient the booking is for if there are multiple candidates.",
        "Use these details for the selected patient and show reused details in the booking summary. Do not copy the previous date or time.",
    ]
    for index, event in enumerate(latest_by_patient.values(), 1):
        service = str(event.get("service", "")).strip()
        if not service:
            service = str(event.get("summary", "")).partition(" - ")[0].strip()
        lines.append(f"Candidate {index}:")
        for label, key in (
            ("Patient", "patient_name"),
            ("Parent/guardian", "parent_name"),
            ("Previous service", "service"),
            ("Recorded patient age range", "patient_age_group"),
            ("Referring person", "referral_name"),
            ("Booking contact phone", "booking_phone"),
        ):
            value = service if key == "service" else str(event.get(key, "")).strip()
            if value:
                lines.append(f"{label}: {value}")
        if (
            follow_up_service
            and service.casefold() == "initial evaluation"
        ):
            lines.append(
                f"Suggested next service: {follow_up_service}. Offer it as a suggestion and ask the patient to confirm the service."
            )
    return "\n".join(lines)


def _patient_has_upcoming_appointment(patient_name: str) -> bool:
    return any(
        calendar.has_upcoming_appointment_for_patient(patient_name)
        for calendar in _get_calendar_clients()
    )


def _find_service(service_name: str) -> dict | None:
    services = CONFIG.get("booking", {}).get("services", [])
    name = service_name.lower()
    # Exact match first
    for s in services:
        if s["name"].lower() == name:
            return s
    # Substring match: prioritize longest match to avoid partial matches (e.g. "Dental Cleaning" matching before "Cleaning + Checkup (bundle)")
    matches = []
    for s in services:
        s_lower = s["name"].lower()
        if name in s_lower or s_lower in name:
            matches.append(s)
    if matches:
        # Return the service with the longest name (most specific match)
        return max(matches, key=lambda s: len(s["name"]))
    logger.warning('Requested service not found')
    return None


def _find_location(location_name: str) -> dict | None:
    locations = CONFIG.get("booking", {}).get("locations", [])
    name = location_name.lower()
    for loc in locations:
        if loc["name"].lower() == name:
            return loc
    # Substring match
    for loc in locations:
        loc_lower = loc["name"].lower()
        if name in loc_lower or loc_lower in name:
            return loc
    logger.warning('Requested location not found')
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    reminder_task = None
    attendance_task = None
    followup_task = None
    global _dashboard_store
    _dashboard_store = None
    await asyncio.to_thread(warm_privacy, CONFIG, KNOWLEDGE)
    logger.info("Privacy engine ready")
    database_url = os.environ.get("DATABASE_URL")
    if database_url:
        _dashboard_store = DashboardStore(database_url)
        await asyncio.to_thread(_dashboard_store.initialize)
    if CONFIG.get("modules", {}).get("conversation_followups"):
        if _dashboard_store is None:
            logger.error("Conversation follow-ups unavailable: dashboard database is not configured")
        else:
            followup_task = asyncio.create_task(_run_conversation_followups())
    if CONFIG.get("modules", {}).get("reminders"):
        try:
            calendars = _get_calendar_clients()
            if calendars:
                await _restore_whatsapp_reminder_lifecycles(calendars[0]._service)
        except Exception:
            logger.error("Could not restore pending WhatsApp reminder lifecycles")
        reminder_task = asyncio.create_task(_run_daily_reminders())
        timezone = CONFIG.get("client", {}).get("timezone", "Asia/Singapore")
        logger.info('WhatsApp daily reminders scheduled')
    if CONFIG.get("modules", {}).get("booking"):
        async def sync_attendance():
            while True:
                try:
                    calendars = _get_calendar_clients()
                    if not calendars:
                        raise RuntimeError("No booking calendar is configured")

                    async def restore():
                        if CONFIG.get("modules", {}).get("reminders"):
                            await _restore_whatsapp_reminder_lifecycles(calendars[0]._service)

                    await run_attendance_sync(CONFIG, calendars[0]._service, restore)
                except Exception:
                    logger.error("Could not start attendance synchronization")
                    await asyncio.sleep(60)

        attendance_task = asyncio.create_task(sync_attendance())
    try:
        yield
    finally:
        if followup_task:
            followup_task.cancel()
            try:
                await followup_task
            except asyncio.CancelledError:
                pass
        if attendance_task:
            attendance_task.cancel()
            try:
                await attendance_task
            except asyncio.CancelledError:
                pass
        if reminder_task:
            reminder_task.cancel()
            try:
                await reminder_task
            except asyncio.CancelledError:
                pass
        await cancel_reminder_lifecycles("whatsapp")
        _dashboard_store = None


async def _sally_should_reply(phone: str, contact_label: str | None = None) -> bool:
    """Register the contact and report whether the dashboard switches allow Sally to reply."""
    if _dashboard_store is None:
        return True
    try:
        return await asyncio.to_thread(
            _dashboard_store.register_contact, "whatsapp", phone, contact_label
        )
    except Exception:
        logger.error('Could not read dashboard switches; message not processed')
        raise HTTPException(status_code=503, detail="Dashboard storage is unavailable.")


async def _run_conversation_followups() -> None:
    while True:
        try:
            if _dashboard_store is not None:
                await send_due_followups(
                    _dashboard_store, WA, HISTORY, _get_calendar_clients,
                    _find_upcoming_events_by_phone,
                )
        except Exception:
            logger.error("Conversation follow-up scheduler failed")
        await asyncio.sleep(60)


async def _schedule_general_enquiry_followup(
    phone: str, message_id: str | None, user_text: str, patient_at: int | None
) -> None:
    if (not CONFIG.get("modules", {}).get("conversation_followups")
            or _dashboard_store is None or not message_id or patient_at is None
            or not is_general_enquiry(user_text)):
        return
    try:
        history = await asyncio.to_thread(HISTORY.get, phone)
        if not history or history[-1].get("role") != "assistant":
            return
        last_reply = str(history[-1].get("content", ""))
        if (last_reply in {PRIVACY_UNAVAILABLE, HANDOVER_PAUSE_FAILURE_REPLY}
                or re.search(r"\b(?:appointment (?:is )?(?:confirmed|booked)|"
                             r"attendance (?:is )?confirmed)\b", last_reply, re.IGNORECASE)):
            return
        calendars = await asyncio.to_thread(_get_calendar_clients)
        if not calendars:
            logger.error("Conversation follow-up skipped: calendars unavailable")
            return
        if await asyncio.to_thread(_find_upcoming_events_by_phone, phone):
            return
        await asyncio.to_thread(
            _dashboard_store.schedule_conversation_followup,
            phone, message_id, int(time.time()) + FOLLOWUP_DELAY_SECONDS,
        )
    except Exception:
        logger.error("Could not schedule conversation follow-up")


async def _save_confirmed_contact_label(
    phone: str,
    patient_name: str,
    parent_name: str,
) -> None:
    label = format_patient_parent_label(patient_name, parent_name)
    if _dashboard_store is None:
        logger.error('Appointment created; contact label not saved because storage is unavailable')
        return
    try:
        saved = await asyncio.to_thread(
            _dashboard_store.set_canonical_contact_label,
            "whatsapp",
            phone,
            label,
        )
    except Exception:
        logger.error('Appointment created; contact label save failed')
        return
    if not saved:
        logger.error('Appointment created; contact label not saved because contact is missing')


def _booking_intent_fallback(history: list[dict]) -> str:
    last_assistant_message = next(
        (
            str(message.get("content", ""))
            for message in reversed(history)
            if message.get("role") == "assistant"
        ),
        "",
    )
    if re.search(r"\bappointment confirmed\b", last_assistant_message, re.IGNORECASE):
        return "You're welcome! The appointment was confirmed in my previous message."
    return (
        "I can't complete a booking without first showing you the details and getting "
        "your confirmation. Please ask me to book if you'd like to make an appointment."
    )


async def _reminder_allowed(channel: str, contact_id: str) -> bool:
    """Respect the dashboard switches for reminders; if they can't be read, do not send."""
    if _dashboard_store is None:
        return True
    try:
        return await asyncio.to_thread(_dashboard_store.is_contact_enabled, channel, contact_id)
    except Exception:
        logger.error('Could not read dashboard switches; reminder not sent')
        return False


async def _pause_for_handover(channel: str, contact_id: str, reason: str) -> bool:
    return await pause_dashboard_for_handover(
        _dashboard_store,
        channel,
        contact_id,
        reason,
    )


async def _send_whatsapp_handover(
    phone: str,
    reason: str,
    visible_text: str,
    *,
    append_handover_notice: bool = False,
) -> None:
    reply = (
        compose_handover_reply(visible_text)
        if append_handover_notice
        else visible_text.strip()
    )
    if not await _pause_for_handover("whatsapp", phone, reason):
        reply = HANDOVER_PAUSE_FAILURE_REPLY
    HISTORY.add(phone, "assistant", reply)
    await WA.send_text(phone, reply)


async def _send_scheduled_reminders() -> dict:
    if not CONFIG.get("modules", {}).get("reminders"):
        logger.info("Scheduled reminders skipped because the reminders module is disabled")
        return {"sent": 0}

    calendars = _get_calendar_clients()
    if not calendars:
        logger.warning("Scheduled reminders skipped because no booking calendars are configured")
        return {"sent": 0}
    calendar_service = calendars[0]._service

    def schedule_followup(calendar_id: str, event: dict, consultant_name: str) -> None:
        _schedule_whatsapp_reminder_lifecycle(
            calendar_service,
            calendar_id,
            event,
            consultant_name,
        )

    sent = await send_reminders(
        CONFIG,
        calendar_service,
        WA,
        should_send=_reminder_allowed,
        schedule_followup=schedule_followup,
        record_sent=lambda phone: _record_template_in_history(phone, REMINDER_HISTORY_NOTE),
    )
    result = {"sent": sent}
    logger.info('WhatsApp reminder run complete')
    return result


async def _run_daily_reminders() -> None:
    timezone = CONFIG.get("client", {}).get("timezone", "Asia/Singapore")
    await run_daily_reminders(timezone, "WhatsApp", _send_scheduled_reminders)


app = FastAPI(lifespan=lifespan)
app.add_middleware(
    SessionMiddleware,
    secret_key=os.environ.get("DASHBOARD_SESSION_SECRET") or secrets.token_urlsafe(32),
    session_cookie="sally_dashboard_session",
    max_age=8 * 60 * 60,
    same_site="lax",
    https_only=os.environ.get("DASHBOARD_COOKIE_SECURE", "true").casefold() != "false",
)


def _dashboard_accounts() -> dict[str, str] | None:
    raw = os.environ.get("DASHBOARD_ACCOUNTS")
    if raw is None:
        username = os.environ.get("DASHBOARD_USERNAME", "")
        password = os.environ.get("DASHBOARD_PASSWORD", "")
        accounts = {username: password}
    else:
        def unique_accounts(pairs: list[tuple[str, str]]) -> dict[str, str]:
            result = {}
            for username, password in pairs:
                if username in result:
                    raise ValueError("Duplicate dashboard username")
                result[username] = password
            return result

        try:
            accounts = json_lib.loads(raw, object_pairs_hook=unique_accounts)
        except (ValueError, TypeError):
            return None

    if not isinstance(accounts, dict) or not accounts:
        return None
    if any(
        not isinstance(username, str)
        or not username.strip()
        or username != username.strip()
        or not isinstance(password, str)
        or len(password) < 12
        for username, password in accounts.items()
    ):
        return None
    return accounts


def _dashboard_auth_configured() -> bool:
    return len(os.environ.get("DASHBOARD_SESSION_SECRET", "").strip()) >= 32 and (
        _dashboard_accounts() is not None
    )


def _dashboard_session_tag(username: str, password: str) -> str:
    payload = json_lib.dumps([username, password], ensure_ascii=True).encode("utf-8")
    return hmac.digest(
        os.environ["DASHBOARD_SESSION_SECRET"].encode("utf-8"), payload, "sha256"
    ).hex()


def _dashboard_session_username(request: Request) -> str | None:
    if not _dashboard_auth_configured():
        return None
    username = request.session.get("dashboard_username")
    tag = request.session.get("dashboard_session_tag")
    accounts = _dashboard_accounts()
    if not isinstance(username, str) or not isinstance(tag, str) or accounts is None:
        return None
    password = accounts.get(username)
    if password is None or not secrets.compare_digest(
        _dashboard_session_tag(username, password), tag
    ):
        return None
    return username


def _dashboard_html_response(content: str, status_code: int = 200) -> HTMLResponse:
    return HTMLResponse(
        content,
        status_code=status_code,
        headers={
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "Content-Security-Policy": (
                "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                "form-action 'self'; frame-ancestors 'none'; base-uri 'none'"
            ),
        },
    )


def _csrf_token(request: Request) -> str:
    token = request.session.get("csrf_token")
    if not isinstance(token, str):
        token = secrets.token_urlsafe(32)
        request.session["csrf_token"] = token
    return token


def _csrf_matches(request: Request, submitted: str) -> bool:
    expected = request.session.get("csrf_token")
    return isinstance(expected, str) and secrets.compare_digest(expected, submitted)


def _render_dashboard_login(request: Request, error: str = "", status_code: int = 200) -> HTMLResponse:
    page = (
        Path(__file__).resolve().parent.parent / "public" / "dashboard-login.html"
    ).read_text(encoding="utf-8")
    page = page.replace("{{CSRF_TOKEN}}", _csrf_token(request))
    page = page.replace("{{ERROR}}", html.escape(error))
    page = page.replace("{{ERROR_HIDDEN}}", "" if error else "hidden")
    return _dashboard_html_response(page, status_code)


async def require_dashboard_session(request: Request) -> str:
    username = _dashboard_session_username(request)
    if username is None:
        raise HTTPException(status_code=401, detail="Dashboard login required.")
    return username


@app.get("/")
async def health():
    return {"status": "ok"}


@app.get("/dashboard", include_in_schema=False)
async def dashboard_preview(request: Request):
    if not _dashboard_auth_configured():
        return _render_dashboard_login(
            request,
            "Dashboard login isn't configured yet. Ask the administrator to set "
            "DASHBOARD_ACCOUNTS with passwords of at least 12 characters, and "
            "a 32-character-or-longer DASHBOARD_SESSION_SECRET.",
            status_code=503,
        )
    if not _dashboard_session_username(request):
        return RedirectResponse("/dashboard/login", status_code=303)

    page = (Path(__file__).resolve().parent.parent / "public" / "dashboard.html").read_text(
        encoding="utf-8"
    )
    logout_form = (
        '<form method="post" action="/dashboard/logout">'
        f'<input type="hidden" name="csrf_token" value="{_csrf_token(request)}">'
        '<button type="submit">Sign out</button></form>'
    )
    csrf = _csrf_token(request)
    global_enabled = True
    contacts: list[dict] = []
    if _dashboard_store is not None:
        try:
            global_enabled = await asyncio.to_thread(_dashboard_store.get_global_enabled)
            contacts = await asyncio.to_thread(_dashboard_store.list_contacts)
            gaps_by_contact: dict[str, list[dict]] = {}
            for gap in await asyncio.to_thread(_dashboard_store.list_all_handover_gaps):
                gaps_by_contact.setdefault(gap["contact_id"], []).append(gap)
            for contact in contacts:
                if contact["channel"] == "whatsapp":
                    contact["context_gaps"] = gaps_by_contact.get(contact["contact_id"], [])
        except Exception:
            logger.error('Could not load dashboard switches')
            return _dashboard_html_response("Could not load the switches. Please retry.", 503)
        global_html = _switch_row_html("All chats", "", csrf, global_enabled, "global", "", "")
        new_contacts_html = _switch_row_html(
            "New chats",
            "Whether Sally replies to numbers she hasn't seen before",
            csrf,
            await asyncio.to_thread(_dashboard_store.get_new_contacts_enabled),
            "new_contacts",
            "",
            "",
        )
        import_html = _import_form_html(csrf, request.session.pop("import_result", ""))
        contacts_html = "".join(_contact_row_html(c, csrf) for c in contacts) or (
            '<p class="muted">No chats yet.</p>'
        )
    else:
        global_html = contacts_html = new_contacts_html = import_html = (
            '<p class="muted">Switches are unavailable: DATABASE_URL is not configured.</p>'
        )
    page = (
        page.replace("<!-- DASHBOARD_AUTH -->", logout_form)
        .replace("<!-- DASHBOARD_GLOBAL -->", global_html)
        .replace("<!-- DASHBOARD_NEW_CONTACTS -->", new_contacts_html)
        .replace("<!-- DASHBOARD_IMPORT -->", import_html)
        .replace("<!-- DASHBOARD_CONTACTS -->", contacts_html)
    )
    return _dashboard_html_response(page)


def _import_form_html(csrf: str, result: str) -> str:
    esc = html.escape
    return (
        (f'<p class="state on">{esc(result)}</p>' if result else "")
        + '<form method="post" action="/dashboard/import">'
        f'<input type="hidden" name="csrf_token" value="{esc(csrf)}">'
        '<textarea name="numbers" rows="6" required placeholder="+65 9123 4567, Jamie Tan&#10;'
        '91234567&#10;0812-3456-789, Patient name (Parent Name)"></textarea>'
        '<label><input type="checkbox" name="enabled" value="true"> '
        "Switch Sally ON for these chats (leave unticked to import them as OFF)</label>"
        '<button type="submit">Import chats</button></form>'
    )


def _contact_row_html(contact: dict, csrf: str) -> str:
    channel = str(contact["channel"])
    contact_id = str(contact["contact_id"])
    canonical_label = str(contact.get("canonical_label") or "").strip()
    legacy_label = str(contact.get("contact_label") or "").strip()
    profile_name = str(contact.get("whatsapp_profile_name") or "").strip()
    handover_reason = contact.get("handover_reason")

    if channel == "whatsapp":
        title = canonical_label or legacy_label or profile_name or contact_id
        subtitle = f"WhatsApp · {contact_id}"
        if not canonical_label and legacy_label:
            subtitle += " · Existing label not yet verified"
        if profile_name:
            subtitle += f" · WhatsApp profile: {profile_name}"
    else:
        title = legacy_label or contact_id
        subtitle = f"Telegram · {contact_id}"

    if handover_reason and not contact["bot_enabled"]:
        if handover_reason == UNSUPPORTED_FILE_HANDOVER_REASON:
            subtitle += f" · Needs staff ({handover_reason})"
        else:
            subtitle += f" · Needs staff ({handover_reason} question)"
    row = _switch_row_html(
        title,
        subtitle,
        csrf,
        bool(contact["bot_enabled"]),
        "contact",
        channel,
        contact_id,
    )
    if channel != "whatsapp":
        return row

    escaped_label = html.escape(canonical_label, quote=True)
    escaped_csrf = html.escape(csrf, quote=True)
    escaped_channel = html.escape(channel, quote=True)
    escaped_contact_id = html.escape(contact_id, quote=True)
    gaps = contact.get("context_gaps") or []
    warning = ""
    if gaps:
        details = []
        inputs = []
        for gap in gaps:
            timestamp = gap.get("sent_at")
            when = (
                datetime.fromtimestamp(timestamp, pytz.timezone("Asia/Singapore")).strftime(
                    "%d %b %Y %H:%M SGT (GMT+8)"
                )
                if isinstance(timestamp, int) and 0 <= timestamp <= 4102444800
                else "time unavailable"
            )
            status = "not confirmed saved" if gap["status"] == "pending" else "unavailable"
            description = (
                f'{gap["sender"]}, {gap["message_type"]}, {when} — {status}'
            )
            details.append(f"<li>{html.escape(description)}</li>")
            inputs.append(
                f'<input type="hidden" name="gap_id" '
                f'value="{html.escape(str(gap["message_id"]), quote=True)}">'
            )
        warning = (
            '<div class="context-warning"><p class="state off">'
            'Missing conversation context: Sally cannot reply to this chat yet.</p>'
            '<p>Check these messages in WhatsApp if available. '
            'Their contents may not be in Sally’s memory.</p>'
            f'<ul>{"".join(details)}</ul>'
            '<form method="post" action="/dashboard/acknowledge-context">'
            f'<input type="hidden" name="csrf_token" value="{escaped_csrf}">'
            f'<input type="hidden" name="contact_id" value="{escaped_contact_id}">'
            f'{"".join(inputs)}'
            '<label><input type="checkbox" name="acknowledge" value="true" required> '
            'I understand Sally may not see these messages or attachments.</label>'
            '<button type="submit">Acknowledge missing context</button></form></div>'
        )
    return (
        '<div class="contact-entry">'
        + row
        + warning
        + '<form class="label-form" method="post" action="/dashboard/contact-label">'
        + f'<input type="hidden" name="csrf_token" value="{escaped_csrf}">'
        + f'<input type="hidden" name="channel" value="{escaped_channel}">'
        + f'<input type="hidden" name="contact_id" value="{escaped_contact_id}">'
        + '<label>Canonical label (Patient name (Parent Name))'
        + f'<input name="canonical_label" maxlength="200" required value="{escaped_label}" '
        + 'placeholder="Patient name (Parent Name)"></label>'
        + '<button type="submit">Save name</button></form></div>'
    )


def parse_contact_lines(text: str) -> tuple[list[tuple[str, str | None]], list[str]]:
    """Parse pasted CSV lines into unique (number, label) pairs plus unusable entries."""
    contacts: dict[str, str | None] = {}
    skipped: list[str] = []
    for line in text.splitlines():
        cells = [cell.strip().strip('"') for cell in re.split(r"[,;\t]", line) if cell.strip()]
        raw = next((c for c in cells if sum(ch.isdigit() for ch in c) >= 7), None)
        if raw is None:
            if any(ch.isdigit() for ch in line):
                skipped.append(line.strip()[:40])
            continue
        number = normalize_phone(raw)
        if number is None:
            skipped.append(raw[:40])
            continue
        label = next((c for c in cells if c != raw and not any(ch.isdigit() for ch in c)), None)
        contacts.setdefault(number, label)
    return list(contacts.items()), skipped


@app.post("/dashboard/import", include_in_schema=False)
async def dashboard_import(request: Request):
    if not _dashboard_session_username(request):
        return RedirectResponse("/dashboard/login", status_code=303)
    body = await request.body()
    if len(body) > 262144:
        raise HTTPException(status_code=413, detail="Request too large.")
    fields = parse_qs(body.decode("utf-8", errors="replace"), keep_blank_values=True)
    if not _csrf_matches(request, fields.get("csrf_token", [""])[0]):
        raise HTTPException(status_code=403, detail="Invalid dashboard request token.")
    if _dashboard_store is None:
        raise HTTPException(status_code=503, detail="Dashboard storage is not configured.")
    contacts, skipped = parse_contact_lines(fields.get("numbers", [""])[0])
    enabled = fields.get("enabled", [""])[0] == "true"
    try:
        added, existing = await asyncio.to_thread(
            _dashboard_store.import_whatsapp_contacts, contacts, enabled
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    result = f"Added {added} chat(s) as {'ON' if enabled else 'OFF'}."
    if existing:
        result += (
            f" {existing} already existed; their switch was kept and any supplied "
            "canonical label was updated."
        )
    if skipped:
        result += f" Skipped {len(skipped)} unreadable number(s): {', '.join(skipped[:5])}."
    request.session["import_result"] = result
    return RedirectResponse("/dashboard", status_code=303)


@app.post("/dashboard/contact-label", include_in_schema=False)
async def dashboard_contact_label(request: Request):
    if not _dashboard_session_username(request):
        return RedirectResponse("/dashboard/login", status_code=303)
    body = await request.body()
    if len(body) > 8192:
        raise HTTPException(status_code=413, detail="Request too large.")
    fields = parse_qs(body.decode("utf-8", errors="replace"), keep_blank_values=True)
    if not _csrf_matches(request, fields.get("csrf_token", [""])[0]):
        raise HTTPException(status_code=403, detail="Invalid dashboard request token.")
    if _dashboard_store is None:
        raise HTTPException(status_code=503, detail="Dashboard storage is not configured.")
    channel = fields.get("channel", [""])[0]
    if channel != "whatsapp":
        raise HTTPException(
            status_code=400,
            detail="Canonical labels are only supported for WhatsApp.",
        )
    try:
        updated = await asyncio.to_thread(
            _dashboard_store.set_canonical_contact_label,
            channel,
            fields.get("contact_id", [""])[0],
            fields.get("canonical_label", [""])[0],
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not updated:
        raise HTTPException(status_code=404, detail="Unknown chat.")
    return RedirectResponse("/dashboard", status_code=303)


def _switch_row_html(
    title: str, subtitle: str, csrf: str, enabled: bool, scope: str, channel: str, contact_id: str
) -> str:
    state = "ON" if enabled else "OFF"
    esc = html.escape
    return (
        '<form class="row" method="post" action="/dashboard/switch">'
        f'<div><div>{esc(title)}</div>'
        + (f'<div class="muted">{esc(subtitle)}</div>' if subtitle else "")
        + f'</div><div><span class="state {"on" if enabled else "off"}">Sally {state}</span> '
        f'<input type="hidden" name="csrf_token" value="{esc(csrf)}">'
        f'<input type="hidden" name="scope" value="{scope}">'
        f'<input type="hidden" name="channel" value="{esc(channel)}">'
        f'<input type="hidden" name="contact_id" value="{esc(contact_id)}">'
        f'<input type="hidden" name="enabled" value="{"false" if enabled else "true"}">'
        f'<button type="submit">Turn {"off" if enabled else "on"}</button></div></form>'
    )


@app.post("/dashboard/switch", include_in_schema=False)
async def dashboard_switch(request: Request):
    if not _dashboard_session_username(request):
        return RedirectResponse("/dashboard/login", status_code=303)
    body = await request.body()
    if len(body) > 4096:
        raise HTTPException(status_code=413, detail="Request too large.")
    fields = parse_qs(body.decode("utf-8", errors="replace"), keep_blank_values=True)
    if not _csrf_matches(request, fields.get("csrf_token", [""])[0]):
        raise HTTPException(status_code=403, detail="Invalid dashboard request token.")
    if _dashboard_store is None:
        raise HTTPException(status_code=503, detail="Dashboard storage is not configured.")
    enabled = fields.get("enabled", [""])[0] == "true"
    scope = fields.get("scope", [""])[0]
    try:
        if scope == "global":
            await asyncio.to_thread(_dashboard_store.set_global_enabled, enabled)
        elif scope == "new_contacts":
            await asyncio.to_thread(_dashboard_store.set_new_contacts_enabled, enabled)
        elif scope == "contact":
            updated = await asyncio.to_thread(
                _dashboard_store.set_contact_enabled,
                fields.get("channel", [""])[0],
                fields.get("contact_id", [""])[0],
                enabled,
            )
            if not updated:
                raise HTTPException(status_code=404, detail="Unknown chat.")
        else:
            raise HTTPException(status_code=400, detail="Invalid switch.")
    except ContextGapError:
        raise HTTPException(
            status_code=409, detail="Acknowledge missing conversation context on the dashboard first."
        )
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid switch.")
    return RedirectResponse("/dashboard", status_code=303)


@app.post("/dashboard/acknowledge-context", include_in_schema=False)
async def dashboard_acknowledge_context(request: Request):
    if not _dashboard_session_username(request):
        return RedirectResponse("/dashboard/login", status_code=303)
    body = await request.body()
    if len(body) > 32768:
        raise HTTPException(status_code=413, detail="Request too large.")
    fields = parse_qs(body.decode("utf-8", errors="replace"), keep_blank_values=True)
    if not _csrf_matches(request, fields.get("csrf_token", [""])[0]):
        raise HTTPException(status_code=403, detail="Invalid dashboard request token.")
    if fields.get("acknowledge", [""])[0] != "true":
        raise HTTPException(status_code=400, detail="Acknowledgement is required.")
    if _dashboard_store is None:
        raise HTTPException(status_code=503, detail="Dashboard storage is not configured.")
    phone = fields.get("contact_id", [""])[0]
    ids = fields.get("gap_id", [])
    marker_id = "context-gap:" + hashlib.sha256("\0".join(sorted(ids)).encode()).hexdigest()

    def mark_gap():
        HISTORY.add_handover(
            phone, "staff",
            "Some messages or attachments are missing from this conversation. "
            "Do not assume their contents.",
            message_id=marker_id,
        )

    try:
        await asyncio.to_thread(_dashboard_store.acknowledge_handover_gaps, phone, ids, mark_gap)
    except ContextGapError:
        raise HTTPException(status_code=409, detail="Warnings changed. Refresh the dashboard.")
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid contact.")
    except PrivacyError:
        logger.error("Could not save conversation context warning")
        raise HTTPException(status_code=503, detail="Could not save the context warning.")
    except Exception:
        logger.error("Could not acknowledge conversation context warning")
        raise HTTPException(status_code=503, detail="Could not acknowledge the context warning.")
    return RedirectResponse("/dashboard", status_code=303)


@app.get("/dashboard/login", include_in_schema=False)
async def dashboard_login_page(request: Request):
    if not _dashboard_auth_configured():
        return _render_dashboard_login(
            request,
            "Dashboard login isn't configured yet. Ask the administrator to set "
            "DASHBOARD_ACCOUNTS with passwords of at least 12 characters, and "
            "a 32-character-or-longer DASHBOARD_SESSION_SECRET.",
            status_code=503,
        )
    if _dashboard_session_username(request):
        return RedirectResponse("/dashboard", status_code=303)
    return _render_dashboard_login(request)


@app.post("/dashboard/login", include_in_schema=False)
async def dashboard_login(request: Request):
    if not _dashboard_auth_configured():
        return _render_dashboard_login(
            request,
            "Dashboard login isn't configured yet. Ask the administrator to complete setup.",
            status_code=503,
        )
    body = await request.body()
    if len(body) > 4096:
        return _render_dashboard_login(request, "Login request is too large.", status_code=413)
    fields = parse_qs(body.decode("utf-8", errors="replace"), keep_blank_values=True)
    submitted_csrf = fields.get("csrf_token", [""])[0]
    if not _csrf_matches(request, submitted_csrf):
        return _render_dashboard_login(
            request, "Your login session expired. Please try again.", status_code=400
        )

    submitted_username = fields.get("username", [""])[0]
    submitted_password = fields.get("password", [""])[0]
    accounts = _dashboard_accounts()
    configured_password = accounts.get(submitted_username) if accounts else None
    if configured_password is None or not secrets.compare_digest(
        configured_password.encode("utf-8"), submitted_password.encode("utf-8")
    ):
        return _render_dashboard_login(
            request, "The username or password is incorrect.", status_code=401
        )

    request.session.clear()
    request.session["dashboard_username"] = submitted_username
    request.session["dashboard_session_tag"] = _dashboard_session_tag(
        submitted_username, configured_password
    )
    return RedirectResponse("/dashboard", status_code=303)


@app.post("/dashboard/logout", include_in_schema=False)
async def dashboard_logout(request: Request):
    if not _dashboard_session_username(request):
        request.session.clear()
        return RedirectResponse("/dashboard/login", status_code=303)
    body = await request.body()
    fields = parse_qs(body.decode("utf-8", errors="replace"), keep_blank_values=True)
    if not _csrf_matches(request, fields.get("csrf_token", [""])[0]):
        raise HTTPException(status_code=403, detail="Invalid dashboard request token.")
    request.session.clear()
    return RedirectResponse("/dashboard/login", status_code=303)


@app.get("/webhook")
async def verify_webhook(
    hub_mode: str = Query(alias="hub.mode"),
    hub_verify_token: str = Query(alias="hub.verify_token"),
    hub_challenge: str = Query(alias="hub.challenge"),
):
    if hub_mode == "subscribe" and hub_verify_token == VERIFY_TOKEN:
        return PlainTextResponse(hub_challenge)
    raise HTTPException(status_code=403)


async def _capture_whatsapp_handover(phone: str, message: dict, sender: str) -> None:
    if _dashboard_store is None:
        logger.error("Cannot capture handover: dashboard database is unavailable")
        raise HTTPException(status_code=503, detail="Dashboard database is unavailable.")
    message_id = message.get("id")
    if (not isinstance(phone, str) or not re.fullmatch(r"[1-9][0-9]{9,14}", phone)
            or not isinstance(message_id, str) or not message_id.strip()):
        raise HTTPException(status_code=400, detail="Invalid handover message.")
    raw_type = message.get("type")
    message_type = (
        raw_type if isinstance(raw_type, str) and re.fullmatch(r"[a-z_]{1,32}", raw_type)
        else "unknown"
    )
    raw_timestamp = message.get("timestamp")
    timestamp = None
    if isinstance(raw_timestamp, str) and re.fullmatch(r"[0-9]{1,10}", raw_timestamp):
        candidate = int(raw_timestamp)
        if candidate <= 4102444800:
            timestamp = candidate
    text = message.get("text")
    content = text.get("body") if isinstance(text, dict) else None

    def save() -> bool:
        if message_type != "text" or not isinstance(content, str) or not content.strip():
            return False
        try:
            HISTORY.add_handover(
                phone, "staff" if sender == "staff" else "user", content,
                message_id=message_id,
            )
        except MessageRevoked:
            return True
        return True

    try:
        tracked = await asyncio.to_thread(
            _dashboard_store.begin_handover_capture,
            phone, message_id, sender, message_type, timestamp,
        )
        if tracked:
            await asyncio.to_thread(
                _dashboard_store.finish_handover_capture, phone, message_id, save
            )
    except Exception:
        logger.error("Could not save handover message")
        raise HTTPException(status_code=503, detail="Could not save handover message.")


@app.post("/webhook")
async def receive_message(request: Request, background_tasks: BackgroundTasks):
    body = await request.body()
    if WHATSAPP_PROVIDER == "360dialog":
        signature = request.headers.get("x-360dialog-signature", "")
        valid_signature = validate_360dialog_webhook_signature(
            body, signature, WHATSAPP_WEBHOOK_SECRET
        )
    else:
        signature = request.headers.get("X-Hub-Signature-256", "")
        valid_signature = validate_webhook_signature(
            body, signature, WHATSAPP_WEBHOOK_SECRET
        )
    if not valid_signature:
        raise HTTPException(status_code=403, detail="Invalid signature")

    data = await request.json()
    for entry in data.get("entry", []):
        for change in entry.get("changes", []):
            value = change.get("value", {})
            for message in value.get("messages", []):
                if not isinstance(message, dict) or message.get("type") != "revoke":
                    continue
                phone = message.get("from")
                revoke = message.get("revoke")
                original_id = revoke.get("original_message_id") if isinstance(revoke, dict) else None
                if (not isinstance(phone, str) or not re.fullmatch(r"[1-9][0-9]{9,14}", phone)
                        or not isinstance(original_id, str) or not original_id.strip()):
                    raise HTTPException(status_code=400, detail="Invalid message deletion event.")
                try:
                    await asyncio.to_thread(HISTORY.revoke, phone, original_id)
                    if _dashboard_store is not None:
                        await asyncio.to_thread(
                            _dashboard_store.discard_deleted_handover_event, phone, original_id
                        )
                except PrivacyError:
                    logger.error("Could not remove deleted message from history")
                    raise HTTPException(status_code=503, detail="Could not process message deletion.")
                except Exception:
                    logger.error("Could not update deleted handover message")
                    raise HTTPException(status_code=503, detail="Could not process message deletion.")
    for entry in data.get("entry", []):
        for change in entry.get("changes", []):
            if change.get("field") != "smb_message_echoes":
                continue
            value = change.get("value", {})
            metadata = value.get("metadata", {})
            echoes = value.get("message_echoes")
            if (
                metadata.get("phone_number_id") != os.environ["WHATSAPP_PHONE_NUMBER_ID"]
                or not isinstance(echoes, list)
                or not echoes
            ):
                raise HTTPException(status_code=400, detail="Invalid message echo event.")
            if _dashboard_store is None:
                logger.error("Cannot pause for message echo: dashboard database is unavailable")
                raise HTTPException(status_code=503, detail="Dashboard database is unavailable.")
            for echo in echoes:
                if not isinstance(echo, dict):
                    raise HTTPException(status_code=400, detail="Invalid message echo.")
                phone = echo.get("to")
                message_id = echo.get("id")
                if (
                    not isinstance(phone, str)
                    or not re.fullmatch(r"[1-9][0-9]{9,14}", phone)
                    or not isinstance(message_id, str)
                    or not message_id.strip()
                ):
                    raise HTTPException(status_code=400, detail="Invalid message echo.")
                if echo.get("type") == "revoke":
                    revoke = echo.get("revoke")
                    original_id = revoke.get("original_message_id") if isinstance(revoke, dict) else None
                    if not isinstance(original_id, str) or not original_id.strip():
                        raise HTTPException(status_code=400, detail="Invalid message deletion event.")
                    try:
                        await asyncio.to_thread(HISTORY.revoke, phone, original_id)
                        await asyncio.to_thread(
                            _dashboard_store.discard_deleted_handover_event, phone, original_id
                        )
                    except Exception:
                        logger.error("Could not remove deleted staff message")
                        raise HTTPException(status_code=503, detail="Could not process message deletion.")
                await _capture_whatsapp_handover(phone, echo, "staff")

    for entry in data.get("entry", []):
        for item in entry.get("changes", []):
            if item.get("field") == "smb_message_echoes":
                continue
            change = item.get("value", {})
            for message in change.get("messages", []):
                if isinstance(message, dict) and message.get("type") != "revoke":
                    await _receive_whatsapp_message(change, message, background_tasks)
    return Response(status_code=200)


def _message_is_stale(timestamp: object) -> bool:
    sent_at = patient_message_timestamp(timestamp)
    return sent_at is not None and time.time() - sent_at > STALE_MESSAGE_SECONDS


async def _receive_whatsapp_message(
    change: dict, message: dict, background_tasks: BackgroundTasks | None = None
) -> None:
    phone = message.get("from")
    if not isinstance(phone, str) or not re.fullmatch(r"[1-9][0-9]{9,14}", phone):
        raise HTTPException(status_code=400, detail="Invalid WhatsApp sender.")
    msg_type = message.get("type")
    message_id = message.get("id")
    patient_at = patient_message_timestamp(message.get("timestamp"))
    if _dashboard_store is not None and isinstance(message_id, str) and message_id:
        try:
            tracked = await asyncio.to_thread(
                _dashboard_store.handover_event_exists, phone, message_id
            )
        except Exception:
            logger.error("Could not check handover message")
            raise HTTPException(status_code=503, detail="Dashboard database is unavailable.")
        if tracked:
            await _capture_whatsapp_handover(phone, message, "patient")
            return
    if CONFIG.get("modules", {}).get("conversation_followups") and _dashboard_store is not None:
        followup_id = (
            message_id if isinstance(message_id, str) and message_id.strip()
            else "missing:" + secrets.token_urlsafe(16)
        )
        try:
            await asyncio.to_thread(
                _dashboard_store.record_followup_patient_message,
                phone, followup_id, patient_at,
            )
        except Exception:
            logger.error("Could not record conversation follow-up activity")
            raise HTTPException(status_code=503, detail="Could not record message activity.")
    contact_label = None
    for contact in change.get("contacts", []):
        if contact.get("wa_id") == phone:
            profile = contact.get("profile", {})
            contact_label = str(profile.get("name", "")).strip() or None
            break
    if not await _sally_should_reply(phone, contact_label):
        await _capture_whatsapp_handover(phone, message, "patient")
        return

    if background_tasks is not None:
        # Saving and pausing above stay inside the request so a failure is retried by
        # the provider. Only the reply, which can outlast the provider's five-second
        # limit, runs after the 200 is sent.
        background_tasks.add_task(_answer_in_background, phone, msg_type, message, patient_at)
        return
    await _answer_whatsapp_message(phone, msg_type, message, patient_at)


async def _answer_in_background(
    phone: str, msg_type: str | None, message: dict, patient_at: int | None
) -> None:
    try:
        await _answer_whatsapp_message(phone, msg_type, message, patient_at)
    except Exception:
        # The 200 is already sent, so the provider will not retry this message.
        logger.error("Could not reply to WhatsApp message")


async def _answer_whatsapp_message(
    phone: str, msg_type: str | None, message: dict, patient_at: int | None
) -> None:
    message_id = message.get("id")
    if _message_is_stale(message.get("timestamp")):
        logger.info('Late message delivery saved to history without a reply')
        try:
            if msg_type == "text" and _first_delivery(phone, message_id):
                HISTORY.add(phone, "user", message["text"]["body"], message_id=message_id)
        except (MessageRevoked, PrivacyError, KeyError, IndexError):
            pass
        return

    try:
        if msg_type == "text":
            user_text = message["text"]["body"]
        else:
            message_id = message.get("id")
            if not _first_delivery(phone, message_id):
                logger.info('Duplicate media message delivery ignored')
                return
            if _dashboard_store is not None:
                try:
                    await _capture_whatsapp_handover(phone, message, "patient")
                except HTTPException:
                    _forget_delivery(phone, message_id)
                    raise
            await _send_whatsapp_handover(
                phone,
                UNSUPPORTED_FILE_HANDOVER_REASON,
                "",
                append_handover_notice=True,
            )
            return

    except (KeyError, IndexError):
        return

    message_id = message.get("id")
    if not _first_delivery(phone, message_id):
        logger.info('Duplicate message delivery ignored')
        return

    # Prevent concurrent processing for the same phone number
    if not _acquire_message_lock(phone):
        logger.info('Message queued in history while another request is processing')
        # Still add to history so the next response has context
        try:
            HISTORY.add(phone, "user", user_text, message_id=message_id)
        except MessageRevoked:
            return
        except PrivacyError:
            logger.error("Queued message not retained: privacy processing unavailable")
            await WA.send_text(phone, PRIVACY_UNAVAILABLE)
        return

    try:
        await _process_message(phone, user_text, message_id=message_id)
        await _schedule_general_enquiry_followup(phone, message_id, user_text, patient_at)
    except MessageRevoked:
        return
    except PrivacyError:
        logger.error("Message processing blocked: private history unavailable")
        await WA.send_text(phone, PRIVACY_UNAVAILABLE)
    except Exception:
        _forget_delivery(phone, message_id)
        raise
    finally:
        _release_message_lock(phone)

async def _process_message(phone: str, user_text: str, *, message_id: str | None = None):
    """Process a single message with lock already held."""
    # Get conversation history
    history = HISTORY.get(phone)
    sanitized_user_message = (
        HISTORY.add(phone, "user", user_text, message_id=message_id)
        if message_id else HISTORY.add(phone, "user", user_text)
    )

    key = f"whatsapp:{phone}"
    pending = PENDING_BOOKINGS.get(key)
    booking_prompt = pending is not None and pending.awaiting_confirmation
    booking_question = awaiting_booking_information(history)
    keep_summary_for_question = False
    rebuild_summary = False
    if is_exact_reply(user_text, "APPROVE NOTE"):
        try:
            response = PENDING_BOOKINGS.approve_observations(key).summary
        except ValueError as exc:
            response = str(exc)
        HISTORY.add(phone, "assistant", response)
        await WA.send_text(phone, response)
        return
    if user_text.lstrip().casefold().startswith("note:") or is_exact_reply(user_text, "REMOVE NOTE"):
        try:
            note = None if is_exact_reply(user_text, "REMOVE NOTE") else user_text.lstrip()[5:]
            pending = PENDING_BOOKINGS.set_observations(key, note)
            response = pending.summary
        except ValueError as exc:
            response = str(exc)
        HISTORY.add(phone, "assistant", response)
        await WA.send_text(phone, response)
        return
    if is_exact_reply(user_text, "CONFIRM"):
        if pending and pending.awaiting_confirmation and pending.proposed_observations is not None:
            response = "Please approve or remove the proposed note before confirming the booking.\n\n" + pending.summary
            HISTORY.add(phone, "assistant", response)
            await WA.send_text(phone, response)
            return
        pending = PENDING_BOOKINGS.take(key)
        if pending is not None:
            await _handle_booking_intent(
                phone, pending.details, "I'm checking your requested appointment.",
                pending_modification=pending.modification, use_saved_modification=True,
            )
            return
        # Nothing saved to confirm: ask the AI to rebuild the summary from the conversation.
        rebuild_summary = True
    if pending and has_booking_cancellation(user_text):
        PENDING_BOOKINGS.clear(key)
        _delete_pending_modification(phone)
        response = (
            "The pending booking has been cancelled; no appointment was booked. "
            "To cancel an existing appointment, please ask separately."
        )
        HISTORY.add(phone, "assistant", response)
        await WA.send_text(phone, response)
        return
    if booking_prompt and not is_exact_reply(user_text, "CONFIRM"):
        if is_short_acknowledgement(user_text):
            response = (
                "The appointment is not booked yet.\n\n" + pending.summary
                if pending.proposed_observations is not None
                else f"{BOOKING_NOT_CONFIRMED}\n\n{pending.summary}"
            )
            HISTORY.add(phone, "assistant", response)
            await WA.send_text(phone, response)
            return
        if is_consultant_question(user_text):
            free_names = await asyncio.to_thread(
                free_consultant_names, CONFIG.get("booking", {}), pending.details, _get_calendar_client
            )
            response = consultant_question_reply(pending.details, free_names, pending.summary)
            HISTORY.add(phone, "assistant", response)
            await WA.send_text(phone, response)
            return
        if preserves_pending_booking(user_text):
            await WA.send_text(phone, BOOKING_NOT_CONFIRMED)
        elif is_booking_side_question(user_text):
            # A question about the booking: answer it below, then show the same summary again.
            keep_summary_for_question = True
        else:
            PENDING_BOOKINGS.invalidate(key)
            await WA.send_text(
                phone,
                "Your previous booking summary is no longer awaiting confirmation. "
                "If the details change, I'll show you a new summary to confirm.",
            )
    pending_cancellations = _get_pending_cancellation(phone) or []
    if (
        not (booking_prompt or booking_question)
        and len(pending_cancellations) > 1
        and pending_cancellations[0].get("cancel_batch")
    ):
        if cancel_batch.is_cancel_yes(user_text):
            await _handle_cancel_batch_confirmed(phone)
            return
        if cancel_batch.is_cancel_no(user_text):
            _delete_pending_cancellation(phone)
            response = "Understood. Your appointments remain booked. Nothing has been cancelled."
            HISTORY.add(phone, "assistant", response)
            await WA.send_text(phone, response)
            return
    if (
        not (booking_prompt or booking_question)
        and len(pending_cancellations) > 1
        and pending_cancellations[0].get("cancel_list")
        and not pending_cancellations[0].get("cancel_batch")
    ):
        picked = cancel_batch.parse_selection(user_text, len(pending_cancellations))
        if picked and len(picked) > 1:
            chosen = [
                {**pending_cancellations[i - 1], "cancel_batch": True} for i in picked
            ]
            _save_pending_cancellation(phone, chosen)
            response = cancel_batch.confirm_message(
                chosen, CONFIG.get("client", {}).get("timezone", "UTC"),
            )
            HISTORY.add(phone, "assistant", response)
            await WA.send_text(phone, response)
            return
    if (
        not (booking_prompt or booking_question)
        and len(pending_cancellations) == 1
        and pending_cancellations[0].get("rebook_from_scratch")
        and is_exact_reply(user_text, "YES")
    ):
        await _handle_cancellation_confirmed(
            phone,
            {"event_index": 1},
            "",
        )
        return
    if (
        not (booking_prompt or booking_question)
        and len(pending_cancellations) == 1
        and pending_cancellations[0].get("rebook_from_scratch")
        and is_exact_reply(user_text, "NO")
    ):
        _delete_pending_cancellation(phone)
        response = (
            "Understood. Your appointment is still booked. Without a valid MC, it "
            "cannot be rescheduled within 36 hours. Please contact the clinic if you "
            "need help."
        )
        HISTORY.add(phone, "assistant", response)
        await WA.send_text(phone, response)
        return
    if (
        not (booking_prompt or booking_question)
        and len(pending_cancellations) == 1
        and is_exact_reply(user_text, "YES")
    ):
        await _handle_cancellation_confirmed(
            phone,
            {"event_index": 1},
            "",
        )
        return
    if (
        not (booking_prompt or booking_question)
        and len(pending_cancellations) == 1
        and is_exact_reply(user_text, "NO")
    ):
        _delete_pending_cancellation(phone)
        response = (
            "Understood. Your appointment remains booked. "
            "There has been no change to the appointment."
        )
        HISTORY.add(phone, "assistant", response)
        await WA.send_text(phone, response)
        return
    if (
        not (booking_prompt or booking_question)
        and pending_cancellations
        and is_cancellation_policy_question(user_text)
    ):
        policy = CONFIG["booking"].get(
            "cancellation_policy",
            "Please contact the clinic for the cancellation policy.",
        )
        response = f"The cancellation policy is: {policy}"
        if len(pending_cancellations) == 1:
            response += "\n\nDo you confirm that you want to cancel the appointment?"
        else:
            response += "\n\nWhich appointment would you like to cancel?"
        HISTORY.add(phone, "assistant", response)
        await WA.send_text(phone, response)
        return

    pending_modification = _get_pending_modification(phone)
    if (
        not (booking_prompt or booking_question)
        and pending_modification
        and pending_modification.get("awaiting_mc_confirmation")
        and (
            is_exact_reply(user_text, "YES")
            or is_exact_reply(user_text, "NO")
        )
    ):
        await _handle_rescheduling_mc_response(
            phone,
            {"has_valid_mc": is_exact_reply(user_text, "YES")},
        )
        return
    if not (booking_prompt or booking_question):
        if await _handle_whatsapp_attendance_confirmation(phone, user_text):
            return

    if (
        not (booking_prompt or booking_question)
        and CONFIG.get("modules", {}).get("booking")
        and not pending_modification
        and not pending_cancellations
    ):
        pending_month_lookup = _get_pending_month_lookup(phone)
        if pending_month_lookup:
            year_match = re.fullmatch(r"\s*(\d{4})\s*", user_text)
            if year_match:
                _delete_pending_month_lookup(phone)
                await _handle_month_appointment_lookup(
                    phone,
                    pending_month_lookup["month"],
                    int(year_match.group(1)),
                    pending_month_lookup.get("direction"),
                )
                return
            _delete_pending_month_lookup(phone)

        month_lookup = parse_month_appointment_lookup(user_text)
        if month_lookup:
            year = month_lookup["year"]
            if year is None:
                await _prompt_for_month_lookup_year(
                    phone,
                    month_lookup["month"],
                    month_lookup["direction"],
                )
            else:
                await _handle_month_appointment_lookup(
                    phone,
                    month_lookup["month"],
                    year,
                    month_lookup["direction"],
                )
            return

    if (
        not (booking_prompt or booking_question)
        and CONFIG.get("modules", {}).get("booking")
        and not pending_modification
        and not pending_cancellations
        and is_past_appointment_lookup_request(user_text)
    ):
        await _handle_past_appointment_lookup(phone)
        return

    # Proactively detect modification intent from user text and save pending state
    # This ensures the state survives even if many messages pass before booking_confirmed
    if not booking_prompt and not _get_pending_modification(phone):
        words = set(user_text.lower().split())
        if words & _MODIFICATION_KEYWORDS:
            events = _find_upcoming_events_by_phone(phone)
            if len(events) == 1:
                _save_pending_modification(phone, events[0])
                logger.info('Pending appointment modification saved')

    # Get AI response
    returning_patient_context = None
    past_events = []
    if (
        CONFIG.get("modules", {}).get("booking")
        and CONFIG.get("booking", {}).get("services")
        and not pending_modification
        and not pending_cancellations
        and _returning_patient_lookup_needed(user_text, history)
    ):
        try:
            past_events = await asyncio.to_thread(_find_past_events_by_phone, phone)
        except Exception:
            logger.error("Returning-patient appointment lookup failed")
            response = (
                "I couldn't retrieve previous appointment details right now. "
                "I can still help if you provide the booking details again, or you can try shortly."
            )
            HISTORY.add(phone, "assistant", response)
            await WA.send_text(phone, response)
            return
        returning_patient_context = _returning_patient_booking_context(past_events) or None

    ai_kwargs = {
        "whatsapp_phone": phone,
        "sanitized_user_message": sanitized_user_message,
    }
    if returning_patient_context:
        ai_kwargs["returning_patient_context"] = returning_patient_context
    if _modification_already_shown(phone):
        ai_kwargs["pending_reschedule_context"] = (
            "A reschedule is in progress: the patient's current appointment and the "
            "rescheduling policy have already been shown, and the system is waiting "
            "for the new date and time. Treat the patient's message as that new "
            "date/time. Do not emit modification_request or recap the existing "
            "appointment. Appointments start only on the hour. Collect any missing "
            "booking details and emit booking_draft."
        )
        _slot = _get_pending_modification(phone) or {}
        if _slot.get("requested_date") or _slot.get("requested_time"):
            ai_kwargs["pending_reschedule_context"] += (
                " The patient already asked for: date "
                f"{_slot.get('requested_date', 'not given')}, time "
                f"{_slot.get('requested_time', 'not given')}. Use it for the booking draft "
                "unless they change it."
            )
    if pending is not None:
        ai_kwargs["pending_booking_context"] = BOOKING_UPDATE_CONTEXT
    if rebuild_summary:
        ai_kwargs["pending_booking_context"] = NO_SUMMARY_CONTEXT
    ai_response = get_ai_response(
        user_text, history, CONFIG, KNOWLEDGE, **ai_kwargs,
    )

    # Check for intent
    intent, visible_response = extract_booking_intent(ai_response)
    if (
        not intent
        and not keep_summary_for_question
        and not (pending and pending.awaiting_confirmation)
        and mentions_confirm_prompt(ai_response)
    ):
        # The AI talked about confirming but no summary is saved: ask it for the booking again.
        retry_kwargs = dict(ai_kwargs)
        retry_kwargs["pending_booking_context"] = NO_SUMMARY_CONTEXT
        ai_response = get_ai_response(
            user_text, history, CONFIG, KNOWLEDGE, **retry_kwargs,
        )
        intent, visible_response = extract_booking_intent(ai_response)
    if rebuild_summary and not intent:
        response = (
            "There is no active booking summary to confirm. "
            "Please ask me to prepare a new booking summary."
        )
        HISTORY.add(phone, "assistant", response)
        await WA.send_text(phone, response)
        return
    if keep_summary_for_question and not intent:
        response = answer_with_summary(ai_response, pending.summary)
        HISTORY.add(phone, "assistant", response)
        await WA.send_text(phone, response)
        return

    if (
        intent
        and intent.get("intent") == "modification_request"
        and _modification_already_shown(phone)
    ):
        # The lookup already ran. Ask the model once more for the booking draft.
        retry_kwargs = dict(ai_kwargs)
        retry_kwargs["pending_reschedule_context"] = (
            retry_kwargs.get("pending_reschedule_context", "")
            + " Your previous reply wrongly repeated modification_request. Reply again: "
            "use the patient's message as the new date/time, never emit modification_request, "
            "and emit booking_draft once every required detail is known, otherwise ask for "
            "the missing details."
        )
        ai_response = get_ai_response(
            user_text, history, CONFIG, KNOWLEDGE, **retry_kwargs,
        )
        intent, visible_response = extract_booking_intent(ai_response)

    if intent and intent.get("intent") == "handover":
        if (
            handover_reason(intent) == "clinical"
            and is_consultant_expertise_question(user_text)
        ):
            response = remove_clinical_review_notices(visible_response)
            if not response:
                response = consultant_expertise_answer(user_text, KNOWLEDGE) or ""
            if response:
                HISTORY.add(phone, "assistant", response)
                await WA.send_text(phone, response)
                return
        if (
            handover_reason(intent) == "clinical"
            and CONFIG.get("modules", {}).get("booking")
            and is_consultation_booking_request(user_text)
            and visible_response
        ):
            HISTORY.add(phone, "assistant", visible_response)
            await WA.send_text(phone, visible_response)
            return
        await _send_whatsapp_handover(
            phone,
            handover_reason(intent),
            visible_response,
            append_handover_notice=True,
        )
        return

    if intent and intent.get("intent") == "booking_draft":
        recent = (
            references_in(
                messages_since_summary(history, sanitized_user_message), scope=key,
            )
            if pending else {}
        )
        merge = merge_booking_draft(pending, intent, recent=recent, user_text=user_text)
        for field in merge.not_given:
            not_given(field)
        if merge.question:
            HISTORY.add(phone, "assistant", merge.question)
            await WA.send_text(phone, merge.question)
            return
        details = merge.details
        fill_follow_up_from_record(details, past_events)
        proposal = existing_proposal(details, pending) if pending else extract_general_observations(history, user_text)
        preserve_observations(details, pending)
        modification = pending.modification if pending else _get_pending_modification(phone)
        if modification:
            try:
                needs_mc = (
                    modification.get("awaiting_mc_confirmation")
                    or _modification_requires_mc(phone, modification)
                )
            except (TypeError, ValueError):
                logger.error('Rescheduling window verification failed')
                await _send_whatsapp_handover(
                    phone,
                    "admin",
                    "I couldn't verify the rescheduling window.",
                    append_handover_notice=True,
                )
                return
        else:
            needs_mc = False
        if needs_mc:
            modification["awaiting_mc_confirmation"] = True
            _save_pending_modification(phone, modification)
            response = _RESCHEDULING_MC_QUESTION
            HISTORY.add(phone, "assistant", response)
            await WA.send_text(phone, response)
            return
        if modification:
            contact_phone = modification.get("booking_phone") or details.get("booking_phone")
            normalized_sender = normalize_phone(phone)
            if not contact_phone and normalized_sender:
                contact_phone = f"+{normalized_sender}"
            if contact_phone:
                details["booking_phone"] = contact_phone
            else:
                details.pop("booking_phone", None)
        elif not details.get("booking_phone"):
            normalized_sender = normalize_phone(phone)
            sender_display = f"+{normalized_sender}" if normalized_sender else phone
            response = (
                f"May I use this WhatsApp number ({sender_display}) as the booking "
                "contact number? Reply yes to confirm it, or send another number "
                "including its country code."
            )
            HISTORY.add(phone, "assistant", response)
            await WA.send_text(phone, response)
            return
        # Keep the saved booking until the new one passes validation (put replaces it).
        locations = CONFIG.get("booking", {}).get("locations", [])
        if not details.get("location") and len(locations) == 1:
            details["location"] = locations[0]["name"]
        locations = CONFIG.get("booking", {}).get("locations", [])
        if not details.get("location") and len(locations) == 1:
            details["location"] = locations[0]["name"]
        assignment_key = _consultant_assignment_key(phone, details)
        try:
            if modification:
                inherit_modification_consultant(details, modification, _configured_calendar_consultants())
            else:
                await asyncio.to_thread(
                    apply_default_consultant, CONFIG.get("booking", {}), details, _get_calendar_client
                )
            pending = PENDING_BOOKINGS.put(
                key, details, modification, proposed_observations=proposal,
                timezone=CONFIG.get("client", {}).get("timezone", "UTC"),
            )
        except ValueError as exc:
            rejected(rejected_field(str(exc)))
            response = patient_facing_error(str(exc))
        else:
            response = pending.summary
            if modification:
                _delete_pending_modification(phone)
        HISTORY.add(phone, "assistant", response)
        try:
            await WA.send_text(phone, response)
        except Exception:
            PENDING_BOOKINGS.clear(key)
            raise
        if assignment_key is not None and PENDING_BOOKINGS.get(key) is not None:
            _pending_consultant_assignments.pop(assignment_key, None)
        return

    if (
        intent
        and intent.get("intent") in {"availability_check", "availability_range_check"}
        and not _get_pending_modification(phone)
        and (
            (
                not returning_patient_context
                and not _booking_details_provided(
                    history, sanitized_user_message,
                    follow_up=is_follow_up_service(intent.get("service")),
                )
            )
        )
    ):
        # No calendar check until the basic booking details have been given.
        required = _details_required_message(intent.get("service"))
        HISTORY.add(phone, "assistant", required)
        await WA.send_text(phone, required)
        return

    if intent and intent.get("intent") == "availability_check":
        def remember(checked: dict, consultant_name: str) -> None:
            assignment_key = _consultant_assignment_key(phone, checked)
            if assignment_key is not None:
                _pending_consultant_assignments[assignment_key] = consultant_name

        try:
            response = await asyncio.to_thread(
                check_slot_availability, CONFIG, intent, _get_calendar_client, remember
            )
        except ValueError as exc:
            response = str(exc)
        except Exception:
            logger.error('WhatsApp calendar availability check failed')
            response = (
                "I couldn't check the calendar just now. The time is not confirmed as available; "
                "please try again shortly."
            )
        HISTORY.add(phone, "assistant", response)
        await WA.send_text(phone, response)
        return

    if intent and intent.get("intent") == "booking_confirmed":
        logger.warning("Ignored AI booking intent without a saved booking confirmation")
        response = _booking_intent_fallback(history)
        HISTORY.add(phone, "assistant", response)
        await WA.send_text(phone, response)
        return

    if intent and intent.get("intent") == "appointment_lookup":
        await _handle_appointment_lookup_intent(
            phone,
            intent,
            user_text,
            "future",
        )
        return

    if intent and intent.get("intent") == "past_appointment_lookup":
        await _handle_appointment_lookup_intent(
            phone,
            intent,
            user_text,
            "past",
        )
        return

    if intent and intent.get("intent") == "availability_range_check":
        try:
            intent = availability_range_with_time_constraints(intent, user_text, history)
            response = await asyncio.to_thread(
                check_availability_range,
                CONFIG,
                intent,
                _get_calendar_client,
            )
        except ValueError as exc:
            response = str(exc)
        except Exception:
            logger.error('WhatsApp availability range check failed')
            response = "I couldn't check availability just now. Please try again shortly."
        HISTORY.add(phone, "assistant", response)
        await WA.send_text(phone, response)
        return

    if intent and CONFIG.get("modules", {}).get("booking"):
        intent_type = intent.get("intent", "")
        logger.info('Conversation action detected')

        if intent_type == "booking_confirmed":
            await _handle_booking_intent(phone, intent, visible_response)
        elif intent_type == "cancellation_request":
            await _handle_cancellation_request(phone, visible_response)
        elif intent_type == "cancellation_confirmed":
            await _handle_cancellation_confirmed(phone, intent, visible_response)
        elif intent_type == "modification_request" and _modification_already_shown(phone):
            # The appointment and policy were already shown; don't repeat them.
            msg = visible_response or (
                "Thank you. Could you please confirm the new date and time, "
                "and I will show the updated booking details for you to confirm?"
            )
            HISTORY.add(phone, "assistant", msg)
            await WA.send_text(phone, msg)
        elif intent_type == "modification_request":
            await _handle_modification_request(
                phone,
                visible_response,
                valid_mc_confirmed=intent.get("valid_mc_confirmed") is True,
                requested_slot=_requested_slot(intent),
            )
        elif intent_type == "modification_confirmed":
            await _handle_modification_confirmed(phone, intent, visible_response)
        elif intent_type == "rescheduling_mc_response":
            await _handle_rescheduling_mc_response(phone, intent)
        elif intent_type == "rescheduling_handoff":
            await _handle_rescheduling_handoff(phone)
        else:
            HISTORY.add(phone, "assistant", visible_response or ai_response)
            await WA.send_text(phone, visible_response or ai_response)
    else:
        if (
            not intent
            and CONFIG.get("modules", {}).get("booking")
            and not pending_cancellations
            and not pending_modification
            and cancel_batch.claims_cancellation(ai_response)
        ):
            # The AI talked about cancelling without asking the app to. Never let that
            # stand: the app looks up the real appointments and asks the patient itself.
            await _handle_cancellation_request(phone, "I'll look up your appointments.")
            return
        response = visible_response if intent else ai_response
        if (
            is_booking_confirmation_prompt(response)
            or re.search(r"\b(?:reply|send|type)\s+[*'\"`]*confirm\b", response, re.IGNORECASE)
        ):
            active = PENDING_BOOKINGS.get(key)
            response = (
                f"{BOOKING_NOT_CONFIRMED}\n\n{active.summary}"
                if active and active.awaiting_confirmation
                else answer_without_confirm_prompt(response)
                or "I couldn't prepare a booking summary yet. Please ask me to review the booking details again."
            )
        elif returning_patient_context:
            names = {
                name.casefold(): name
                for event in past_events
                if isinstance(event.get("patient_name"), str)
                and (name := event["patient_name"].strip())
            }
            if len(names) == 1:
                patient_name = next(iter(names.values()))
                response = re.sub(
                    r"\bthe same patient(?: as today['’]s (?:initial evaluation|appointment|visit))?\b",
                    lambda match: patient_name,
                    response,
                    flags=re.IGNORECASE,
                )
        HISTORY.add(phone, "assistant", response)
        await WA.send_text(phone, response)


async def _handle_whatsapp_attendance_confirmation(phone: str, user_text: str) -> bool:
    try:
        pending_events = [
            event
            for event in await asyncio.to_thread(_find_upcoming_events_by_phone, phone)
            if reminder_awaiting_confirmation(
                event, CONFIG.get("client", {}).get("timezone", "UTC")
            )
        ]
    except Exception:
        logger.error('Could not check pending WhatsApp reminders')
        response = (
            "I couldn't check your appointment reminders just now. "
            "Attendance hasn't been confirmed; please try again later."
        )
        await WA.send_text(phone, response)
        return is_exact_reply(user_text, "YES")
    if is_exact_reply(user_text, "YES") and any(
        reminder_confirmation_deadline_passed(
            event,
            CONFIG.get("client", {}).get("timezone", "UTC"),
        )
        for event in pending_events
    ):
        response = (
            "The 36-hour confirmation deadline has passed, so I can't confirm this "
            "appointment. It is being treated as cancelled without a fee. Please contact "
            "the clinic if you need assistance."
        )
        HISTORY.add(phone, "assistant", response)
        await WA.send_text(phone, response)
        return True
    if not is_exact_reply(user_text, "YES"):
        if pending_events:
            HISTORY.add(phone, "assistant", REMINDER_NOT_CONFIRMED)
            await WA.send_text(phone, REMINDER_NOT_CONFIRMED)
            return is_short_acknowledgement(user_text)
        return False
    if not pending_events:
        response = (
            "I couldn't find an appointment reminder awaiting confirmation for this number. "
            "Please reply YES to the reminder message or contact the clinic for help."
        )
    elif len(pending_events) > 1:
        choices = "\n".join(
            f"- {event.get('patient_name') or 'Patient'}: "
            f"{event.get('date')} at {event.get('time')}"
            for event in pending_events
        )
        response = (
            "I found more than one appointment awaiting confirmation, so I haven't marked "
            "any as confirmed. Please contact the clinic and specify which appointment "
            "you are confirming:\n"
            f"{choices}"
        )
    else:
        event = pending_events[0]
        calendar = _calendar_client_for_event(event)
        if calendar is None:
            raise RuntimeError("The calendar for the appointment is unavailable.")
        calendar.mark_event_attendance_confirmed(event["id"])
        response = (
            f"Thank you. Attendance is confirmed for {event.get('patient_name') or 'the patient'} "
            f"on {event.get('date')} at {event.get('time')}."
        )
        details = attendance_confirmation_details(KNOWLEDGE)
        if details:
            response = f"{response}\n\n{details}"

    HISTORY.add(phone, "assistant", response)
    await WA.send_text(phone, response)
    return True


def _conversation_suggests_modification(history: list[dict]) -> bool:
    """Check recent conversation history for modification-related keywords."""
    # Look at the last 6 messages (3 exchanges) for modification signals
    recent = history[-6:] if len(history) > 6 else history
    for msg in recent:
        if msg["role"] == "user":
            words = set(msg["content"].lower().split())
            if words & _MODIFICATION_KEYWORDS:
                return True
    return False


async def _handle_booking_intent(
    phone: str, intent: dict, visible_response: str, *,
    pending_modification: dict | None = None,
    use_saved_modification: bool = False,
):
    """Process a confirmed booking intent."""
    pending_mod = (
        pending_modification if use_saved_modification else _get_pending_modification(phone)
    )
    if pending_mod:
        try:
            needs_mc = _modification_requires_mc(phone, pending_mod)
        except (TypeError, ValueError):
            logger.error('Rescheduling window verification failed')
            await _send_whatsapp_handover(
                phone,
                "admin",
                "I couldn't verify the rescheduling window.",
                append_handover_notice=True,
            )
            return
        if pending_mod.get("awaiting_mc_confirmation") or needs_mc:
            pending_mod["awaiting_mc_confirmation"] = True
            _save_pending_modification(phone, pending_mod)
            HISTORY.add(phone, "assistant", _RESCHEDULING_MC_QUESTION)
            await WA.send_text(phone, _RESCHEDULING_MC_QUESTION)
            return
    consultant_name = str(intent.get("consultant", "")).strip() or None
    consultants = _configured_calendar_consultants()
    if pending_mod and not consultant_name:
        consultant_name = pending_mod.get("consultant")
        if not consultant_name and consultants:
            consultant_name = next(
                (
                    consultant["name"]
                    for consultant in consultants
                    if consultant["calendar_id"] == pending_mod.get("calendar_id")
                ),
                None,
            )
    selected_consultant = None
    try:
        if consultants and (consultant_name or len(consultants) == 1):
            selected_consultant = resolve_consultant(
                CONFIG["booking"],
                consultant_name,
            )
            if selected_consultant is None:
                raise ValueError("The selected consultant is not configured.")
            consultant_name = selected_consultant["name"]
            cal = _get_calendar_client(consultant_name)
        elif consultants:
            cal = None
        else:
            cal = _get_calendar_client()
    except ValueError as exc:
        logger.warning('Booking calendar selection failed')
        await _send_whatsapp_handover(phone, "admin", BOOKING_HANDOVER_REPLY)
        return
    booking_phone = intent.get("booking_phone")
    if pending_mod:
        booking_phone = pending_mod.get("booking_phone") or booking_phone
    if not booking_phone:
        booking_phone = phone
    if not booking_phone:
        normalized_sender = normalize_phone(phone)
        sender_display = f"+{normalized_sender}" if normalized_sender else phone
        response = (
            f"May I use this WhatsApp number ({sender_display}) as the booking "
            "contact number? Reply yes to confirm it, or send another number "
            "including its country code."
        )
        HISTORY.add(phone, "assistant", response)
        await WA.send_text(phone, response)
        return
    normalized_booking_phone = normalize_phone(str(booking_phone))
    if normalized_booking_phone is None:
        response = "Please provide a valid booking contact phone number, including its country code."
        HISTORY.add(phone, "assistant", response)
        await WA.send_text(phone, response)
        return
    intent["booking_phone"] = f"+{normalized_booking_phone}"
    if cal is None and not (consultants and selected_consultant is None):
        await _send_whatsapp_handover(phone, "admin", BOOKING_HANDOVER_REPLY)
        return

    logger.info("Processing confirmed booking details")
    service = _find_service(intent.get("service", ""))
    location = _find_location(intent.get("location", ""))

    if not service or not location:
        logger.error('Requested service or location not found')
        await _send_whatsapp_handover(
            phone,
            "admin",
            "There was a problem processing your booking.",
            append_handover_notice=True,
        )
        return

    required_patient_fields = (
        "child_name",
        "parent_name",
        "referral_name",
        "patient_resides_in_singapore",
    )
    missing_patient_fields = [
        key for key in required_patient_fields
        if key not in intent or not str(intent[key]).strip()
    ]
    if missing_patient_fields:
        error_msg = (
            "To complete the booking request, please provide the patient's full name, "
            "the parent's full name, and the referring person's name (or say there is "
            "no referral), and confirm whether the patient resides in Singapore."
        )
        HISTORY.add(phone, "assistant", error_msg)
        await WA.send_text(phone, error_msg)
        return
    follow_up = is_follow_up_service(intent.get("service"))
    if not intent.get("child_dob") and not intent.get("patient_age_group") and not follow_up:
        error_msg = (
            "Please provide the patient's date of birth, or confirm the age range "
            "from the previous appointment."
        )
        HISTORY.add(phone, "assistant", error_msg)
        await WA.send_text(phone, error_msg)
        return
    resides_in_singapore = str(intent["patient_resides_in_singapore"]).strip().casefold()
    if resides_in_singapore not in {"yes", "no", "true", "false"}:
        error_msg = "Please confirm whether the patient resides in Singapore (yes or no)."
        HISTORY.add(phone, "assistant", error_msg)
        await WA.send_text(phone, error_msg)
        return
    if resides_in_singapore in {"no", "false"}:
        logger.warning(
            "Routing WhatsApp booking to admin: booking intent reports patient residency outside Singapore"
        )
        await _send_whatsapp_handover(phone, "admin", BOOKING_HANDOVER_REPLY)
        return
    child_dob = None
    if intent.get("child_dob"):
        try:
            child_dob = validate_patient_dob(
                intent["child_dob"], CONFIG.get("client", {}).get("timezone", "UTC"),
            )
        except ValueError as exc:
            HISTORY.add(phone, "assistant", str(exc))
            await WA.send_text(phone, str(exc))
            return
    elif follow_up and not intent.get("patient_age_group"):
        age_group = ""
    else:
        try:
            age_group = validate_patient_age_group(intent.get("patient_age_group"))
        except ValueError as exc:
            HISTORY.add(phone, "assistant", str(exc))
            await WA.send_text(phone, str(exc))
            return

    try:
        booking_date = date.fromisoformat(intent["date"])
        booking_time = dt_time.fromisoformat(intent["time"])
    except (ValueError, KeyError) as e:
        logger.warning('Booking date or time invalid')
        error_msg = "There was a problem with your booking date. Could you try again?"
        HISTORY.add(phone, "assistant", error_msg)
        await WA.send_text(phone, error_msg)
        return

    if booking_date.weekday() == 5:
        await _send_whatsapp_handover(phone, "admin", BOOKING_HANDOVER_REPLY)
        return

    if child_dob is not None:
        age_group = patient_age_group(child_dob, booking_date)

    try:
        validate_booking_slot(
            booking_date,
            booking_time,
            service["duration_minutes"],
            CONFIG["booking"]["business_hours"],
            location.get("days", []),
            CONFIG["client"].get("timezone", "UTC"),
        )
    except ValueError as e:
        logger.info('Booking slot rejected')
        error_msg = "Could you share another preferred date and time?"
        HISTORY.add(phone, "assistant", error_msg)
        await WA.send_text(phone, error_msg)
        return

    slot_available = False
    if consultants and selected_consultant is None:
        available_consultants = []
        for candidate in consultants:
            if consultant_slot_is_reserved(
                candidate["name"],
                booking_date,
                booking_time,
            ):
                continue
            candidate_calendar = _get_calendar_client(candidate["name"])
            if candidate_calendar.is_slot_available(
                booking_date,
                booking_time,
                service["duration_minutes"],
            ):
                available_consultants.append(candidate)

        selected_consultant = allocate_consultant(available_consultants)
        if selected_consultant is None:
            error_msg = (
                f"That time isn't available with either consultant. "
                "Please choose another date and time."
            )
            HISTORY.add(phone, "assistant", error_msg)
            await WA.send_text(phone, error_msg)
            return
        consultant_name = selected_consultant["name"]
        cal = _get_calendar_client(consultant_name)
        slot_available = True

    if consultant_slot_is_reserved(consultant_name, booking_date, booking_time):
        error_msg = (
            f"That time isn't available with {consultant_name}. "
            "Please choose another date and time."
        )
        HISTORY.add(phone, "assistant", error_msg)
        await WA.send_text(phone, error_msg)
        return

    slot = Slot(date=booking_date, start_time=booking_time, location=location["name"])

    if not slot_available and not cal.is_slot_available(
        booking_date,
        booking_time,
        service["duration_minutes"],
    ):
        sorry = (
            f"That time slot ({booking_date.strftime('%m/%d/%Y')} at {booking_time.strftime('%H:%M')}) "
            f"is already taken. Would you like another time that same day or a different day?"
        )
        HISTORY.add(phone, "assistant", sorry)
        await WA.send_text(phone, sorry)
        return

    payments_enabled = CONFIG.get("modules", {}).get("payments", False)

    # Fallback: if Haiku skipped modification_request, detect it from conversation history.
    if not pending_mod and not use_saved_modification:
        history = HISTORY.get(phone)
        if _conversation_suggests_modification(history):
            events = _find_upcoming_events_by_phone(phone)
            if events:
                # Use the first (soonest) event as the one being modified
                pending_mod = events[0]
                if consultants and not intent.get("consultant"):
                    pending_consultant = pending_mod.get("consultant")
                    if pending_consultant:
                        cal = _get_calendar_client(pending_consultant)
                logger.info('Appointment modification detected from conversation')

    if pending_mod and pending_mod.get("date", "").startswith("Saturday"):
        _delete_pending_modification(phone)
        await _send_whatsapp_handover(
            phone,
            "admin",
            _SATURDAY_RESCHEDULING_MESSAGE,
            append_handover_notice=True,
        )
        return

    if not pending_mod and _patient_has_upcoming_appointment(intent["child_name"]):
        logger.warning(
            "Routing WhatsApp booking to admin: matching upcoming patient appointment found"
        )
        await _send_whatsapp_handover(phone, "admin", BOOKING_HANDOVER_REPLY)
        return

    if payments_enabled:
        intent["consultant"] = consultant_name
        await _handle_payment_flow(
            phone,
            intent,
            visible_response,
            service,
            location,
            slot,
            cal,
            age_group,
            pending_mod,
        )
    else:
        cal.create_event(
            service_name=service["name"],
            user_name=intent["parent_name"],
            user_phone=phone,
            slot=slot,
            duration_minutes=service["duration_minutes"],
            price=service["price"],
            cancellation_policy=CONFIG["booking"].get("cancellation_policy", ""),
            child_name=intent["child_name"],
            parent_name=intent["parent_name"],
            referral_name=intent["referral_name"],
            patient_age_group=age_group,
            observations=intent.get("observations", ""),
            booking_phone=intent["booking_phone"],
        )
        await _save_confirmed_contact_label(
            phone, intent["child_name"], intent["parent_name"]
        )
        modification_note = ""
        if pending_mod:
            try:
                old_calendar = _calendar_client_for_event(pending_mod)
                if old_calendar is None:
                    raise RuntimeError("The previous appointment calendar is unavailable.")
                old_calendar.delete_event(pending_mod["id"])
                logger.info('Previous appointment removed after rescheduling')
            except Exception:
                logger.error('New WhatsApp appointment was created but the old appointment could not be removed')
                modification_note = (
                    " The new appointment is booked, but the previous appointment "
                    "could not be removed. Please contact the clinic to remove the duplicate."
                )
            _delete_pending_modification(phone)
        mod_note = " (previous appointment cancelled)" if pending_mod else ""
        consultant_text = f" with {consultant_name}" if consultant_name else ""
        confirmation = (
            f"{visible_response}\n\n"
            f"Appointment confirmed{mod_note}: {service['name']} for {intent['child_name']} "
            f"on {booking_date.strftime('%m/%d/%Y')} "
            f"at {booking_time.strftime('%H:%M')}{consultant_text} at {location['address']}.\n"
            f"Fee: SGD {service['price']:,}.\n\n"
            f"{booking_confirmation_guidance(CONFIG, KNOWLEDGE)}"
            f"{modification_note}"
        )
        HISTORY.add(phone, "assistant", confirmation)
        await WA.send_text(phone, confirmation)


async def _handle_payment_flow(
    phone,
    intent,
    visible_response,
    service,
    location,
    slot,
    cal,
    patient_age_group,
    pending_modification: dict | None = None,
):
    mp = _get_mp_client()
    if mp is None:
        return

    # Lock the slot for 30 minutes
    cal.lock_slot(slot.date, slot.start_time, ttl_seconds=1800)

    try:
        pref = mp.create_preference(
            title=service["name"],
            price=service["price"],
            external_reference=phone,
        )
    except Exception as e:
        logger.error('Payment link creation failed')
        cal.release_slot(slot.date, slot.start_time)
        await WA.send_text(phone, "There was an error generating the payment link. Please try again.")
        return

    # Store pending payment keyed by phone (= external_reference used in MP preference)
    _save_pending_payment(phone, {
        "phone": phone,
        "service": service["name"],
        "date": slot.date.isoformat(),
        "time": slot.start_time.strftime("%H:%M"),
        "location": location["name"],
        "user_name": intent["parent_name"],
        "child_name": intent["child_name"],
        "parent_name": intent["parent_name"],
        "booking_phone": intent.get("booking_phone", ""),
        "referral_name": intent["referral_name"],
        "patient_age_group": patient_age_group,
        "observations": intent.get("observations", ""),
        "price": service["price"],
        "duration_minutes": service["duration_minutes"],
        "location_address": location["address"],
        "consultant": intent.get("consultant", ""),
        "calendar_id": getattr(cal, "_calendar_id", ""),
        "pending_modification": pending_modification,
    })

    consultant_text = (
        f"\nAssigned consultant: {intent['consultant']}."
        if intent.get("consultant")
        else ""
    )
    msg = (
        f"{visible_response}\n\n"
        f"To confirm your appointment, complete the payment here:\n{pref['payment_url']}\n\n"
        f"Your appointment will be reserved once the payment is processed."
        f"{consultant_text}"
    )
    HISTORY.add(phone, "assistant", msg)
    await WA.send_text(phone, msg)


@app.post("/payments/webhook")
async def payment_webhook(request: Request):
    body = await request.body()
    x_signature = request.headers.get("X-Signature", "")

    # In sandbox mode, skip signature validation for easier testing
    sandbox = CONFIG.get("payments", {}).get("sandbox", True)
    if not sandbox and MP_WEBHOOK_SECRET:
        if not validate_mp_signature(body, x_signature, MP_WEBHOOK_SECRET):
            raise HTTPException(status_code=403, detail="Invalid MP signature")

    data = await request.json()

    if data.get("action") != "payment.updated":
        return Response(status_code=200)

    payment_id = str(data.get("data", {}).get("id", ""))
    if not payment_id:
        return Response(status_code=200)

    mp = _get_mp_client()
    if not mp:
        return Response(status_code=200)

    payment = mp.get_payment(payment_id)
    pending = _get_and_delete_pending_payment(payment)

    if not pending:
        return Response(status_code=200)

    phone = pending["phone"]

    if payment.get("status") == "approved":
        modification_note = ""
        cal = (
            _get_calendar_client(calendar_id=pending["calendar_id"])
            if pending.get("calendar_id")
            else _get_calendar_client()
        )
        if cal:
            booking_date = date.fromisoformat(pending["date"])
            booking_time = dt_time.fromisoformat(pending["time"])
            slot = Slot(date=booking_date, start_time=booking_time, location=pending["location"])
            cal.create_event(
                service_name=pending["service"],
                user_name=pending["user_name"],
                user_phone=phone,
                slot=slot,
                duration_minutes=pending["duration_minutes"],
                price=pending["price"],
                cancellation_policy=CONFIG["booking"].get("cancellation_policy", ""),
                child_name=pending["child_name"],
                parent_name=pending["parent_name"],
                referral_name=pending.get("referral_name", "None"),
                patient_age_group=pending.get("patient_age_group", ""),
                observations=pending.get("observations", ""),
                booking_phone=pending.get("booking_phone", ""),
            )
            await _save_confirmed_contact_label(
                phone, pending["child_name"], pending["parent_name"]
            )
            cal.release_slot(booking_date, booking_time)
            pending_modification = pending.get("pending_modification")
            if pending_modification:
                try:
                    old_calendar = _calendar_client_for_event(pending_modification)
                    if old_calendar is None:
                        raise RuntimeError("The previous appointment calendar is unavailable.")
                    old_calendar.delete_event(pending_modification["id"])
                except Exception:
                    logger.error('Paid replacement appointment was created but the old appointment could not be removed')
                    modification_note = (
                        " The new appointment is booked, but the previous appointment "
                        "could not be removed. Please contact the clinic to remove the duplicate."
                    )
                _delete_pending_modification(phone)
        consultant_text = (
            f" with {pending['consultant']}"
            if pending.get("consultant")
            else ""
        )
        confirmation = (
            f"Your payment has been confirmed. Appointment booked: {pending['service']} "
            f"for {pending['child_name']} "
            f"on {pending['date']} at {pending['time']}"
            f"{consultant_text} "
            f"at {pending['location_address']}. "
            f"See you there!{modification_note}\n\n"
            f"{booking_confirmation_guidance(CONFIG, KNOWLEDGE)}"
        )
        await WA.send_text(phone, confirmation)
    else:
        cal = (
            _get_calendar_client(calendar_id=pending["calendar_id"])
            if pending.get("calendar_id")
            else _get_calendar_client()
        )
        if cal:
            cal.release_slot(
                date.fromisoformat(pending["date"]),
                dt_time.fromisoformat(pending["time"])
            )
        await WA.send_text(phone, "The payment was not processed. If you'd like to try again, message us.")

    return Response(status_code=200)


async def _handle_appointment_lookup_intent(
    phone: str,
    intent: dict,
    user_text: str,
    default_direction: str,
):
    month_lookup = parse_month_appointment_lookup(user_text)
    if month_lookup:
        month = month_lookup["month"]
        year = month_lookup["year"]
        direction = (
            month_lookup["direction"]
            or intent.get("direction")
            or default_direction
        )
    elif intent.get("month") is not None:
        try:
            month = int(intent["month"])
            year = int(intent["year"]) if intent.get("year") is not None else None
        except (TypeError, ValueError):
            logger.warning("AI returned invalid month-specific appointment lookup values")
            response = "Please tell me the month and four-digit year you want me to check."
            HISTORY.add(phone, "assistant", response)
            await WA.send_text(phone, response)
            return
        direction = intent.get("direction") or default_direction
    elif default_direction == "past":
        await _handle_past_appointment_lookup(phone)
        return
    else:
        await _handle_appointment_lookup(phone)
        return

    if year is None:
        await _prompt_for_month_lookup_year(phone, month, direction)
        return
    await _handle_month_appointment_lookup(phone, month, year, direction)


async def _handle_appointment_lookup(phone: str):
    """Tell the patient their upcoming appointments, found by their WhatsApp number."""
    try:
        events = await asyncio.to_thread(_find_upcoming_events_by_phone, phone)
    except Exception:
        logger.error('WhatsApp appointment lookup failed')
        response = "I couldn't look up your appointment just now. Please try again shortly."
        HISTORY.add(phone, "assistant", response)
        await WA.send_text(phone, response)
        return
    if not events:
        await _send_whatsapp_handover(
            phone,
            "admin",
            "I couldn't find an upcoming appointment under this number.",
            append_handover_notice=True,
        )
        return
    lines = []
    for e in events:
        who = f" with {e['consultant']}" if e.get("consultant") else ""
        where = f" at {e['location']}" if e.get("location") else ""
        lines.append(f"{e['summary']}: {e['date']} at {e['time']}{who}{where}")
    if len(lines) == 1:
        response = f"Your next appointment is {lines[0]}."
    else:
        response = "Your upcoming appointments:\n" + "\n".join(f"{i}. {l}" for i, l in enumerate(lines, 1))
    HISTORY.add(phone, "assistant", response)
    await WA.send_text(phone, response)


def _appointment_month_name(month: int) -> str:
    return date(2000, month, 1).strftime("%B")


def _resolve_month_lookup_direction(
    month: int,
    year: int,
    direction: str | None,
) -> str:
    if direction in {"past", "future"}:
        return direction
    timezone = pytz.timezone(CONFIG.get("client", {}).get("timezone", "UTC"))
    now = datetime.now(timezone)
    requested_month = (year, month)
    current_month = (now.year, now.month)
    if requested_month < current_month:
        return "past"
    if requested_month > current_month:
        return "future"
    return "both"


def _find_month_lookup_events_by_phone(phone: str, direction: str) -> list[dict]:
    if direction == "past":
        return _find_past_events_by_phone(phone)
    if direction == "future":
        return _find_upcoming_events_by_phone(phone)
    return _find_past_events_by_phone(phone) + _find_upcoming_events_by_phone(phone)


async def _prompt_for_month_lookup_year(
    phone: str,
    month: int,
    direction: str | None,
):
    _save_pending_month_lookup(phone, month, direction)
    response = f"Which year do you mean for {_appointment_month_name(month)}?"
    HISTORY.add(phone, "assistant", response)
    await WA.send_text(phone, response)


async def _handle_month_appointment_lookup(
    phone: str,
    month: int,
    year: int,
    direction: str | None,
):
    try:
        date(year, month, 1)
    except ValueError:
        response = "Please provide a valid month and four-digit year."
        HISTORY.add(phone, "assistant", response)
        await WA.send_text(phone, response)
        return

    try:
        resolved_direction = _resolve_month_lookup_direction(month, year, direction)
        events = await asyncio.to_thread(
            _find_month_lookup_events_by_phone,
            phone,
            resolved_direction,
        )
    except Exception:
        logger.error("WhatsApp monthly appointment lookup failed")
        response = "I couldn't look up those appointments just now. Please try again shortly."
        HISTORY.add(phone, "assistant", response)
        await WA.send_text(phone, response)
        return

    month_key = f"{year:04d}-{month:02d}"
    matching = [
        event
        for event in events
        if event.get("start_datetime", "").startswith(month_key)
    ]
    matching.sort(key=lambda event: event.get("start_datetime", ""))
    month_name = _appointment_month_name(month)
    if resolved_direction == "past":
        category = "past appointment"
        window = "the previous six months"
    elif resolved_direction == "future":
        category = "upcoming appointment"
        window = "the next six months"
    else:
        category = "appointment"
        window = "the six-month search window"

    count = len(matching)
    if count == 0:
        response = (
            f"I found no {category}s in {month_name} {year} within {window}."
        )
    else:
        plural = "s" if count != 1 else ""
        lines = []
        for event in matching:
            who = f" with {event['consultant']}" if event.get("consultant") else ""
            where = f" at {event['location']}" if event.get("location") else ""
            lines.append(
                f"{event['summary']}: {event['date']} at {event['time']}{who}{where}"
            )
        response = (
            f"I found {count} {category}{plural} in {month_name} {year} "
            f"within {window}:\n"
            + "\n".join(f"{index}. {line}" for index, line in enumerate(lines, 1))
        )
    HISTORY.add(phone, "assistant", response)
    await WA.send_text(phone, response)


async def _handle_past_appointment_lookup(phone: str):
    """Tell the patient about past appointments found under their WhatsApp number."""
    try:
        events = await asyncio.to_thread(_find_past_events_by_phone, phone)
    except Exception:
        logger.error('WhatsApp past appointment lookup failed')
        response = "I couldn't look up past appointments just now. Please try again shortly."
        HISTORY.add(phone, "assistant", response)
        await WA.send_text(phone, response)
        return
    if not events:
        await _send_whatsapp_handover(
            phone,
            "admin",
            "I couldn't find any past appointments under this number in the last six months.",
            append_handover_notice=True,
        )
        return
    lines = []
    for event in events:
        who = f" with {event['consultant']}" if event.get("consultant") else ""
        where = f" at {event['location']}" if event.get("location") else ""
        lines.append(
            f"{event['summary']}: {event['date']} at {event['time']}{who}{where}"
        )
    if len(lines) == 1:
        response = f"Your most recent past appointment was {lines[0]}."
    else:
        response = (
            "Your past appointments in the last six months:\n"
            + "\n".join(f"{index}. {line}" for index, line in enumerate(lines, 1))
        )
    HISTORY.add(phone, "assistant", response)
    await WA.send_text(phone, response)


async def _handle_cancellation_request(
    phone: str,
    visible_response: str,
    *,
    rebook_from_scratch: bool = False,
):
    """User wants to cancel — find their upcoming events."""
    if not _get_calendar_clients():
        await WA.send_text(phone, "The booking module is not available.")
        return

    events = _find_upcoming_events_by_phone(phone)

    if not events:
        msg = "I couldn't find any appointments booked with your number. Is there anything else I can help with?"
        HISTORY.add(phone, "assistant", msg)
        await WA.send_text(phone, msg)
        return

    if rebook_from_scratch:
        events = [{**event, "rebook_from_scratch": True} for event in events]
    if len(events) > 1:
        events = [{**event, "cancel_list": True} for event in events]
    _save_pending_cancellation(phone, events)

    if len(events) == 1:
        e = events[0]
        msg = (
            f"{visible_response}\n\n"
            f"I found this appointment:\n"
            f"*{e['summary']}*\n"
            f"Date: {e['date']}\n"
            f"Time: {e['time']}\n"
            + (f"Location: {e['location']}\n" if e.get("location") else "")
            + "\nDo you confirm you want to cancel it?"
        )
    else:
        lines = [f"{visible_response}\n\nI found these appointments:\n"]
        for i, e in enumerate(events, 1):
            where = f" at {e['location']}" if e.get("location") else ""
            lines.append(f"{i}. *{e['summary']}* — {e['date']} at {e['time']}{where}")
        lines.append(
            "\nWhich one would you like to cancel? Reply with a number, several "
            "numbers such as 1 and 2, or \"all\"."
        )
        msg = "\n".join(lines)

    HISTORY.add(phone, "assistant", msg)
    await WA.send_text(phone, msg)


async def _handle_cancellation_confirmed(phone: str, intent: dict, visible_response: str):
    """User confirmed cancellation — delete the event."""
    if not _get_calendar_clients():
        await WA.send_text(phone, "The booking module is not available.")
        return

    events = _get_pending_cancellation(phone)
    if not events:
        msg = "I couldn't find an active cancellation request. Would you like to cancel an appointment? Let me know and I'll look up your bookings."
        HISTORY.add(phone, "assistant", msg)
        await WA.send_text(phone, msg)
        return

    if events[0].get("cancel_batch"):
        # Several appointments are waiting for one YES: never cancel just one of them.
        msg = cancel_batch.confirm_message(events, CONFIG.get("client", {}).get("timezone", "UTC"))
        HISTORY.add(phone, "assistant", msg)
        await WA.send_text(phone, msg)
        return

    try:
        event_index = int(intent.get("event_index", 1 if len(events) == 1 else 0))
    except (TypeError, ValueError):
        event_index = 0

    if event_index < 1 or event_index > len(events):
        msg = (
            f"Which appointment would you like to cancel? Reply with a number from 1 to "
            f"{len(events)}, several numbers such as 1 and 2, or \"all\"."
        )
        HISTORY.add(phone, "assistant", msg)
        await WA.send_text(phone, msg)
        return

    event = events[event_index - 1]

    try:
        cal = _calendar_client_for_event(event)
        if cal is None:
            raise RuntimeError("The booking module is not available.")
        cal.delete_event(event["id"])
        _delete_pending_cancellation(phone)
        msg = (
            f"Appointment cancelled: *{event['summary']}* on {event['date']} at {event['time']}.\n\n"
            "To rebook, start a new booking and provide all booking details again; "
            "I will show the complete details for you to confirm."
        )
        logger.info('Appointment cancelled')
    except Exception as e:
        logger.error('Appointment cancellation failed')
        msg = "There was a problem cancelling the appointment. Please contact us directly."

    HISTORY.add(phone, "assistant", msg)
    await WA.send_text(phone, msg)


async def _handle_cancel_batch_confirmed(phone: str) -> None:
    """The patient said YES to cancelling the saved batch: cancel each, report each."""
    events = _get_pending_cancellation(phone) or []
    cancelled, failed = [], []
    for event in events:
        try:
            cal = _calendar_client_for_event(event)
            if cal is None:
                raise RuntimeError("The booking module is not available.")
            cal.delete_event(event["id"])
            cancelled.append(event)
        except Exception:
            logger.error('Appointment cancellation failed')
            failed.append(event)
    _delete_pending_cancellation(phone)
    if cancelled:
        logger.info('Several appointments cancelled')
    msg = cancel_batch.results_message(cancelled, failed)
    HISTORY.add(phone, "assistant", msg)
    await WA.send_text(phone, msg)


def _modification_requires_mc(phone: str, event: dict) -> bool:
    if event.get("valid_mc_confirmed") is True:
        return False
    start_datetime = event.get("start_datetime")
    if not start_datetime:
        raise ValueError("The appointment start time is missing.")
    return is_within_rescheduling_window(
        start_datetime,
        CONFIG.get("client", {}).get("timezone", "UTC"),
    )


async def _start_modification_for_event(
    phone: str,
    event: dict,
    visible_response: str,
    *,
    valid_mc_confirmed: bool = False,
    requested_slot: dict | None = None,
) -> None:
    if requested_slot:
        event.update(requested_slot)
    if event["date"].startswith("Saturday"):
        await _send_whatsapp_handover(
            phone,
            "admin",
            f"{visible_response}\n\n{_SATURDAY_RESCHEDULING_MESSAGE}",
            append_handover_notice=True,
        )
        return

    try:
        needs_mc = not valid_mc_confirmed and _modification_requires_mc(phone, event)
    except (TypeError, ValueError):
        logger.error('Rescheduling window verification failed')
        await _send_whatsapp_handover(
            phone,
            "admin",
            "I couldn't verify the rescheduling window.",
            append_handover_notice=True,
        )
        return

    if needs_mc:
        event["awaiting_mc_confirmation"] = True
        _save_pending_modification(phone, event)
        msg = f"{visible_response}\n\n{_RESCHEDULING_MC_QUESTION}"
    else:
        event.pop("awaiting_mc_confirmation", None)
        if valid_mc_confirmed:
            event["valid_mc_confirmed"] = True
        event["appointment_shown"] = True
        msg = (
            f"{visible_response}\n\n"
            f"I found your appointment:\n"
            f"*{event['summary']}*\n"
            f"Date: {event['date']}\n"
            f"Time: {event['time']}\n\n"
            "Rescheduling is allowed only when requested more than 36 hours before "
            "the appointment. Within or exactly 36 hours, a valid medical certificate "
            "(MC) is required.\n\n"
            + (
                _requested_slot_text(event)
                or "What new date and time would you prefer? I will show the updated "
                "booking details for you to confirm."
            )
        )
        _save_pending_modification(phone, event)
    HISTORY.add(phone, "assistant", msg)
    await WA.send_text(phone, msg)


def _requested_slot(intent: dict) -> dict:
    """Validated new date/time the patient already gave with a modification request."""
    slot = {}
    raw_date = str(intent.get("requested_date") or "").strip()
    raw_time = str(intent.get("requested_time") or "").strip()
    try:
        slot["requested_date"] = datetime.strptime(raw_date, "%Y-%m-%d").date().isoformat()
    except ValueError:
        pass
    try:
        slot["requested_time"] = datetime.strptime(raw_time, "%H:%M").strftime("%H:%M")
    except ValueError:
        pass
    return slot


def _requested_slot_text(event: dict) -> str:
    """Sentence about a slot the patient already gave; empty if none."""
    requested_time = event.get("requested_time")
    requested_date = event.get("requested_date")
    if not (requested_date or requested_time):
        return ""
    if requested_time and not requested_time.endswith(":00"):
        event.pop("requested_time", None)
        return (
            f"You asked for {requested_time}, but appointments start only on the hour "
            "(for example 16:00). Which hour would you like instead?"
        )
    when = " at ".join(part for part in (requested_date, requested_time) if part)
    return f"You asked for {when}. Please confirm that works, or send a different date and time."


def _modification_already_shown(phone: str) -> bool:
    event = _get_pending_modification(phone)
    return bool(
        event
        and event.get("appointment_shown")
        and not event.get("awaiting_mc_confirmation")
    )


async def _handle_modification_request(
    phone: str,
    visible_response: str,
    *,
    valid_mc_confirmed: bool = False,
    requested_slot: dict | None = None,
):
    """User wants to modify — show their events and ask for new date.
    The old event is NOT deleted yet. It gets deleted when the new booking is confirmed."""
    if not _get_calendar_clients():
        await WA.send_text(phone, "The booking module is not available.")
        return

    events = _find_upcoming_events_by_phone(phone)

    if not events:
        msg = "I couldn't find any appointments booked with your number. Would you like to book a new one?"
        HISTORY.add(phone, "assistant", msg)
        await WA.send_text(phone, msg)
        return

    if len(events) == 1:
        await _start_modification_for_event(
            phone,
            events[0],
            visible_response,
            valid_mc_confirmed=valid_mc_confirmed,
            requested_slot=requested_slot,
        )
        return
    else:
        for event in events:
            if valid_mc_confirmed:
                event["valid_mc_confirmed"] = True
            if requested_slot:
                event.update(requested_slot)
        _save_pending_cancellation(phone, events)
        lines = [f"{visible_response}\n\nI found these appointments:\n"]
        for i, e in enumerate(events, 1):
            lines.append(
                f"{i}. *{e['summary']}* — {e['date']} at {e['time']}"
            )
        lines.append(
            "\nRescheduling is allowed only when requested more than 36 hours before "
            "the appointment. Within or exactly 36 hours, it is allowed only with a "
            "valid medical certificate (MC); without one, cancel and make a new "
            "booking from scratch with all details again, and the 100% cancellation "
            "charge applies. Saturday appointments "
            "are prepaid at SGD 300 for a single intervention and non-refundable. "
            "Saturday changes must be handled by the administrative team. Which "
            "appointment would you like to modify?"
        )
        msg = "\n".join(lines)

    HISTORY.add(phone, "assistant", msg)
    await WA.send_text(phone, msg)


async def _handle_modification_confirmed(phone: str, intent: dict, visible_response: str):
    """User chose which event to modify (multiple events case)."""
    if not _get_calendar_clients():
        await WA.send_text(phone, "The booking module is not available.")
        return

    events = _get_pending_cancellation(phone)
    if not events:
        msg = "I couldn't find an active modification request. Let me know which appointment you'd like to change."
        HISTORY.add(phone, "assistant", msg)
        await WA.send_text(phone, msg)
        return

    event_index = intent.get("event_index", 1)
    try:
        event_index = int(event_index)
    except (TypeError, ValueError):
        event_index = 1

    if event_index < 1 or event_index > len(events):
        msg = f"Invalid number. Please choose a number from 1 to {len(events)}."
        HISTORY.add(phone, "assistant", msg)
        await WA.send_text(phone, msg)
        return

    event = events[event_index - 1]
    _delete_pending_cancellation(phone)
    await _start_modification_for_event(
        phone,
        event,
        visible_response,
        valid_mc_confirmed=intent.get("valid_mc_confirmed") is True,
    )


async def _handle_rescheduling_mc_response(phone: str, intent: dict):
    event = _get_pending_modification(phone)
    if not event or not event.get("awaiting_mc_confirmation"):
        msg = "There is no active rescheduling request waiting for an MC response."
        HISTORY.add(phone, "assistant", msg)
        await WA.send_text(phone, msg)
        return

    has_valid_mc = intent.get("has_valid_mc")
    if not isinstance(has_valid_mc, bool):
        HISTORY.add(phone, "assistant", _RESCHEDULING_MC_QUESTION)
        await WA.send_text(phone, _RESCHEDULING_MC_QUESTION)
        return

    if has_valid_mc:
        event.pop("awaiting_mc_confirmation", None)
        event["valid_mc_confirmed"] = True
        _save_pending_modification(phone, event)
        msg = "Thank you for confirming. " + (
            _requested_slot_text(event)
            or "What new date and time would you prefer? "
            "I will show the updated booking details for you to confirm."
        )
        _save_pending_modification(phone, event)
        HISTORY.add(phone, "assistant", msg)
        await WA.send_text(phone, msg)
        return

    _delete_pending_modification(phone)
    await _handle_cancellation_request(
        phone,
        "Without a valid MC, you need to cancel this appointment and make a new "
        "booking from scratch, providing all booking details again. The 100% "
        "cancellation charge applies. Would you like to proceed with cancellation?",
        rebook_from_scratch=True,
    )


async def _handle_rescheduling_handoff(phone: str):
    """Clear pending reschedule state and direct policy disputes to clinic staff."""
    _delete_pending_modification(phone)
    _delete_pending_cancellation(phone)
    await _send_whatsapp_handover(
        phone,
        "admin",
        "I understand.",
        append_handover_notice=True,
    )


@app.post("/internal/send-reminders")
async def trigger_reminders(request: Request):
    secret = request.headers.get("X-Internal-Secret", "")
    if secret != INTERNAL_SECRET:
        raise HTTPException(status_code=403)
    return await _send_scheduled_reminders()
