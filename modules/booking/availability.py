import calendar
import re
from dataclasses import dataclass
from datetime import date, datetime, time
from typing import Callable

import pytz

from modules.booking.consultants import (
    configured_consultants,
    consultant_slot_is_reserved,
    resolve_consultant,
)
from modules.booking.calendar import CalendarClient, validate_booking_slot
from modules.booking.consultants import allocate_consultant

MAX_AVAILABILITY_RANGE_MONTHS = 3
MAX_AVAILABILITY_RESULTS = 10
_EXPLICIT_TIME = re.compile(
    r"\b(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*(?P<ampm>a\.?m\.?|p\.?m\.?)\b"
    r"|\b(?P<hour24>\d{1,2}):(?P<minute24>\d{2})\b",
    re.IGNORECASE,
)


_SHARED_MERIDIEM = re.compile(
    r"\b(\d{1,2}(?::\d{2})?(?:\s*/\s*\d{1,2}(?::\d{2})?)+)\s*(a\.?m\.?|p\.?m\.?)(?!\w)",
    re.IGNORECASE,
)
_NEGATION_BEFORE = (
    r"\b(?:not|except|avoid|no|don't want|cannot do|can't do|"
    r"no need(?: to be| for)?|not need(?: to be)?|need not be|"
    r"doesn't (?:have|need) to be|does not (?:have|need) to be|not necessarily)\s*$"
)


def _expand_shared_meridiem(text: str) -> str:
    """'1/2/3pm' means 1pm, 2pm and 3pm."""
    def expand(match: re.Match) -> str:
        parts = [part.strip() for part in match.group(1).split("/")]
        return " or ".join(f"{part}{match.group(2)}" for part in parts)
    return _SHARED_MERIDIEM.sub(expand, text)


def _mentioned_times(text: str) -> set[str]:
    times = set()
    text = _expand_shared_meridiem(text)
    for match in _EXPLICIT_TIME.finditer(text):
        before = text[max(0, match.start() - 20):match.start()]
        after = text[match.end():]
        if re.search(_NEGATION_BEFORE, before, re.IGNORECASE):
            continue
        if re.match(
            r"\s*(?:(?:is|was|are|'s)\s+)?(?:too early|too late|doesn't work|does not work)\b",
            after,
            re.IGNORECASE,
        ):
            continue
        hour = int(match.group("hour") or match.group("hour24"))
        minute = int(match.group("minute") or match.group("minute24") or "0")
        ampm = match.group("ampm")
        if ampm:
            if not 1 <= hour <= 12:
                raise ValueError("Please specify a valid appointment time.")
            hour = hour % 12 + (12 if ampm.lower().startswith("p") else 0)
        if hour > 23 or minute > 59:
            raise ValueError("Please specify a valid appointment time.")
        times.add(f"{hour:02d}:{minute:02d}")
    return times


def _mentioned_exact_time(text: str) -> str | None:
    times = _mentioned_times(text)
    if times and (
        re.search(r"\b(?:from|after|before|until|between)\s+\d", text, re.IGNORECASE)
        or re.search(r"\b(?:onwards?|or later|or earlier|and later)\b", text, re.IGNORECASE)
    ):
        raise ValueError("Please clarify the requested appointment time range.")
    if len(times) > 1:
        raise ValueError("Please clarify the requested appointment times.")
    return next(iter(times)) if times else None


def _mentioned_result_limit(text: str) -> int | None:
    words = (
        "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
        "seventeen", "eighteen", "nineteen", "twenty",
    )
    match = re.search(
        r"\b(?:next|first|show me|give me)\s+(\d+|" + "|".join(words) + r")"
        r"\s+(?:available\s+)?(?:\d{1,2}(?::\d{2})?\s*(?:am|pm)\s+)?"
        r"(?:appointments?|slots?|options?|times?)\b",
        text, re.IGNORECASE,
    )
    if not match:
        return None
    value = match.group(1).lower()
    return int(value) if value.isdigit() else words.index(value) + 1


def _mentioned_time_of_day(text: str) -> str | None:
    text = re.sub(r"^\s*good\s+morning\b[!,.\s]*", "", text, flags=re.IGNORECASE)
    periods = re.findall(r"\b(morning|afternoon)s?\b", text, re.IGNORECASE)
    if periods and re.search(
        r"\b(?:no|not|avoid|except|without)\s+(?:in\s+)?(?:the\s+)?"
        r"(?:morning|afternoon)s?\b",
        text,
        re.IGNORECASE,
    ):
        raise ValueError("Please clarify whether you would like morning or afternoon availability.")
    if len({period.casefold() for period in periods}) > 1:
        return "any"
    if periods:
        return periods[0].casefold()
    if re.search(r"\b(?:any\s*time|anytime|all day|no time preference)\b", text, re.IGNORECASE):
        return "any"
    return None


def _constraint_context(user_message: str, history: list[dict]) -> str:
    constraint_words = (
        r"\b(?:morning|afternoon|monday|tuesday|wednesday|thursday|friday|saturday|sunday)s?\b"
    )
    if _mentioned_times(user_message) or re.search(constraint_words, user_message, re.IGNORECASE):
        return user_message
    if history and history[-1].get("role") == "assistant":
        for message in reversed(history[-8:]):
            content = str(message.get("content", ""))
            if message.get("role") == "assistant" and "?" not in content:
                break
            if message.get("role") == "user" and (
                _mentioned_times(content) or re.search(constraint_words, content, re.IGNORECASE)
            ):
                return content
    return user_message


def availability_range_with_time_constraints(intent: dict, user_message: str, history: list[dict]) -> dict:
    result = dict(intent)
    limit = _mentioned_result_limit(user_message)
    if limit is None and history and history[-1].get("role") == "assistant":
        for message in reversed(history[-8:]):
            content = str(message.get("content", ""))
            if message.get("role") == "assistant" and "?" not in content:
                break
            if message.get("role") == "user":
                limit = _mentioned_result_limit(content)
                if limit is not None:
                    break
    if limit is not None:
        result["limit"] = limit
    constraint_text = _constraint_context(user_message, history)
    if "alternatives" in result:
        alternatives = result["alternatives"]
        if not isinstance(alternatives, list):
            raise ValueError("Please clarify the requested appointment filters.")
        represented_times = {
            alternative[key]
            for alternative in alternatives if isinstance(alternative, dict)
            for key in ("exact_time", "earliest_time", "latest_time")
            if isinstance(alternative.get(key), str)
        }
        if not _mentioned_times(constraint_text).issubset(represented_times):
            raise ValueError("Please clarify the requested appointment times.")
        requested_days = {
            day.lower() for day in re.findall(
                r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)s\b",
                constraint_text, re.IGNORECASE,
            )
        }
        represented_days = {
            day.lower()
            for alternative in alternatives if isinstance(alternative, dict)
            for day in (alternative.get("weekdays") if isinstance(alternative.get("weekdays"), list) else [])
            if isinstance(day, str)
        }
        if not requested_days.issubset(represented_days):
            raise ValueError("Please clarify the requested appointment weekdays.")
        period = _mentioned_time_of_day(constraint_text)
        if period in ("morning", "afternoon") and not any(
            isinstance(item, dict) and item.get("time_of_day") == period
            for item in alternatives
        ):
            raise ValueError("Please clarify the requested time of day.")
        boundary_pattern = re.compile(
            r"\b(from|after|before|until)\s+(" + _EXPLICIT_TIME.pattern + r")",
            re.IGNORECASE,
        )
        for match in boundary_pattern.finditer(constraint_text):
            value = next(iter(_mentioned_times(match.group(2))))
            operator = match.group(1).lower()
            key = "earliest" if operator in ("from", "after") else "latest"
            inclusive = operator in ("from", "until")
            if not any(
                isinstance(item, dict) and item.get(f"{key}_time") == value
                and item.get(f"{key}_inclusive", True) is inclusive
                for item in alternatives
            ):
                raise ValueError("Please clarify the requested appointment time range.")
        time_matches = list(_EXPLICIT_TIME.finditer(constraint_text))
        if len(time_matches) == 2 and re.fullmatch(
            r"\s+(?:is\s+available\s+)?or\s+",
            constraint_text[time_matches[0].end():time_matches[1].start()], re.IGNORECASE,
        ):
            day_match = re.match(
                r"\s+on\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)s?\b",
                constraint_text[time_matches[1].end():], re.IGNORECASE,
            )
            if day_match:
                day = day_match.group(1).lower()
                first_time = next(iter(_mentioned_times(time_matches[0].group())))
                second_time = next(iter(_mentioned_times(time_matches[1].group())))
                if not any(
                    isinstance(item, dict) and item.get("exact_time") == second_time
                    and isinstance(item.get("weekdays"), list)
                    and any(isinstance(value, str) and value.lower() == day for value in item["weekdays"])
                    for item in alternatives
                ):
                    raise ValueError("Please clarify which time applies to which weekday.")
                if not re.search(
                    r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)s?\b",
                    constraint_text[:time_matches[0].start()], re.IGNORECASE,
                ) and not any(
                    isinstance(item, dict) and item.get("exact_time") == first_time
                    and "weekdays" not in item
                    for item in alternatives
                ):
                    raise ValueError("Please clarify which time applies to which weekday.")
        for index, match in enumerate(time_matches):
            before = constraint_text[:match.start()]
            after = constraint_text[match.end():]
            value = next(iter(_mentioned_times(match.group())))
            if re.match(r"\s+(?:onwards?|or later|and later)\b", after, re.IGNORECASE):
                if not any(
                    isinstance(item, dict) and item.get("earliest_time") == value
                    and item.get("earliest_inclusive", True) is True
                    for item in alternatives
                ):
                    raise ValueError("Please clarify the requested appointment time range.")
            if re.search(r"\bbetween\s*$", before, re.IGNORECASE):
                if index + 1 >= len(time_matches):
                    raise ValueError("Please clarify the requested appointment time range.")
                next_match = time_matches[index + 1]
                if not re.fullmatch(r"\s+and\s+", constraint_text[match.end():next_match.start()], re.IGNORECASE):
                    raise ValueError("Please clarify the requested appointment time range.")
                end_value = next(iter(_mentioned_times(next_match.group())))
                if not any(
                    isinstance(item, dict)
                    and item.get("earliest_time") == value and item.get("latest_time") == end_value
                    for item in alternatives
                ):
                    raise ValueError("Please clarify the requested appointment time range.")
        if re.search(r"\b(?:not|except|avoid)\s+\d", constraint_text, re.IGNORECASE):
            raise ValueError("Please clarify the times that would work for you.")
        return result

    if re.search(
        r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)s\b",
        constraint_text, re.IGNORECASE,
    ):
        raise ValueError("Please clarify the requested appointment weekdays.")
    period = _mentioned_time_of_day(user_message)
    several = sorted(_mentioned_times(user_message))
    if (
        len(several) > 1
        and not re.search(
            r"\b(?:from|after|before|until|between|onwards?|or later|or earlier|and later)\b",
            user_message, re.IGNORECASE,
        )
    ):
        # Several specific times ("9am or 1/2/3pm") are alternatives, not an unclear request.
        result.pop("exact_time", None)
        result.pop("time_of_day", None)
        result["alternatives"] = [{"exact_time": value} for value in several]
        return result
    exact_time = _mentioned_exact_time(user_message)
    if period is None and history and history[-1].get("role") == "assistant":
        last_reply = str(history[-1].get("content", ""))
        if re.search(r"\b(?:morning|afternoon|time of day)s?\b", last_reply, re.IGNORECASE) and re.search(
            r"\beither(?:\s+one)?\s+(?:(?:is|would be)\s+)?(?:fine|okay|ok|works)\b",
            user_message,
            re.IGNORECASE,
        ):
            period = "any"
    if (
        period is None and exact_time is None and intent.get("exact_time") is None
        and history and history[-1].get("role") == "assistant"
    ):
        for message in reversed(history[-8:]):
            content = str(message.get("content", ""))
            if message.get("role") == "assistant" and "?" not in content:
                break
            if message.get("role") == "user":
                previous_period = _mentioned_time_of_day(content)
                exact_time = _mentioned_exact_time(content)
                if intent.get("time_of_day") is None:
                    period = previous_period
                if period is not None or exact_time is not None:
                    break
    if period is not None:
        result["time_of_day"] = period
        if exact_time is None:
            result.pop("exact_time", None)
    if exact_time is not None:
        result["exact_time"] = exact_time
        if period is None:
            result.pop("time_of_day", None)
    return result


def format_unavailable_slot(slot_text: str, location: str, consultant: str | None) -> str:
    if consultant:
        message = f"{consultant} is unavailable for {slot_text} at {location}."
    else:
        message = f"The requested {slot_text} is unavailable at {location}."
    return f"{message} What other date and time would work? I'll check that option too."


def _add_months(value: date, months: int) -> date:
    month_index = value.month - 1 + months
    year = value.year + month_index // 12
    month = month_index % 12 + 1
    day = min(value.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)


def _configured_item(items: list[dict], requested_name: str, kind: str) -> dict:
    requested = requested_name.strip().casefold()
    exact_matches = [
        item for item in items
        if str(item.get("name", "")).strip().casefold() == requested
    ]
    matches = exact_matches or [
        item for item in items
        if requested in str(item.get("name", "")).casefold()
        or str(item.get("name", "")).casefold() in requested
    ]
    if not matches:
        options = ", ".join(str(item.get("name", "")) for item in items)
        raise ValueError(f"Unknown {kind} '{requested_name}'. Choose from: {options}.")
    if len(matches) > 1:
        raise ValueError(f"More than one {kind} matches '{requested_name}'. Use its exact name.")
    return matches[0]


@dataclass(frozen=True)
class _AvailabilityAlternative:
    weekdays: frozenset[int] | None
    start_date: date
    end_date: date
    period: str | None
    exact_time: time | None
    earliest_time: time | None
    latest_time: time | None
    earliest_inclusive: bool
    latest_inclusive: bool

    def matches(self, slot_date: date, slot_time: time) -> bool:
        if not self.start_date <= slot_date <= self.end_date:
            return False
        if self.weekdays is not None and slot_date.weekday() not in self.weekdays:
            return False
        if self.period == "morning" and slot_time >= time(12):
            return False
        if self.period == "afternoon" and slot_time < time(12):
            return False
        if self.exact_time is not None and slot_time != self.exact_time:
            return False
        if self.earliest_time is not None and (
            slot_time < self.earliest_time
            or (slot_time == self.earliest_time and not self.earliest_inclusive)
        ):
            return False
        if self.latest_time is not None and (
            slot_time > self.latest_time
            or (slot_time == self.latest_time and not self.latest_inclusive)
        ):
            return False
        return True


def _parse_time(value: object) -> time:
    if not isinstance(value, str) or not re.fullmatch(r"\d{2}:\d{2}", value):
        raise ValueError("Please specify a valid appointment time.")
    try:
        return datetime.strptime(value, "%H:%M").time()
    except ValueError as exc:
        raise ValueError("Please specify a valid appointment time.") from exc


def _parse_alternatives(intent: dict, start_date: date, end_date: date) -> list[_AvailabilityAlternative]:
    specified = "alternatives" in intent
    raw = intent.get("alternatives") if specified else [{
        key: intent[key] for key in ("time_of_day", "exact_time") if intent.get(key) is not None
    }]
    if specified and any(intent.get(key) is not None for key in ("time_of_day", "exact_time")):
        raise ValueError("Please clarify how the appointment filters should be combined.")
    if not isinstance(raw, list) or not raw or any(not isinstance(item, dict) for item in raw):
        raise ValueError("Please clarify the requested appointment filters.")
    allowed = {
        "weekdays", "start_date", "end_date", "time_of_day", "exact_time",
        "earliest_time", "latest_time", "earliest_inclusive", "latest_inclusive",
    }
    weekday_names = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
    alternatives = []
    for item in raw:
        if (specified and not item) or set(item) - allowed:
            raise ValueError("Please clarify the requested appointment filters.")
        days = item.get("weekdays")
        if days is not None:
            if (
                not isinstance(days, list) or not days
                or any(not isinstance(day, str) or day.lower() not in weekday_names for day in days)
            ):
                raise ValueError("Please specify valid weekdays for the appointment search.")
            weekdays = frozenset(weekday_names.index(day.lower()) for day in days)
        else:
            weekdays = None
        try:
            branch_start = date.fromisoformat(item["start_date"]) if "start_date" in item else start_date
            branch_end = date.fromisoformat(item["end_date"]) if "end_date" in item else end_date
        except (ValueError, TypeError) as exc:
            raise ValueError("Please specify valid dates for each appointment option.") from exc
        if not start_date <= branch_start <= branch_end <= end_date:
            raise ValueError("Please clarify the dates for each appointment option.")
        period = item.get("time_of_day")
        if period not in (None, "morning", "afternoon", "any"):
            raise ValueError("Please specify morning or afternoon availability, or any time.")
        period = None if period == "any" else period
        exact = _parse_time(item["exact_time"]) if "exact_time" in item else None
        earliest = _parse_time(item["earliest_time"]) if "earliest_time" in item else None
        latest = _parse_time(item["latest_time"]) if "latest_time" in item else None
        if exact is not None and (earliest is not None or latest is not None):
            raise ValueError("Please clarify the requested appointment time range.")
        if earliest is not None and latest is not None and earliest > latest:
            raise ValueError("Please clarify the requested appointment time range.")
        for boundary, value in (("earliest", earliest), ("latest", latest)):
            inclusive = item.get(f"{boundary}_inclusive", True)
            if not isinstance(inclusive, bool) or (f"{boundary}_inclusive" in item and value is None):
                raise ValueError("Please clarify the requested appointment time range.")
        if exact is not None and (
            (period == "morning" and exact >= time(12))
            or (period == "afternoon" and exact < time(12))
        ):
            raise ValueError("Please clarify the requested appointment time and time of day.")
        alternatives.append(_AvailabilityAlternative(
            weekdays, branch_start, branch_end, period, exact, earliest, latest,
            item.get("earliest_inclusive", True), item.get("latest_inclusive", True),
        ))
    return alternatives


def _describe_alternative(alternative: _AvailabilityAlternative, start_date: date, end_date: date) -> str:
    parts = []
    if alternative.weekdays is not None:
        parts.append(", ".join(calendar.day_name[day] for day in sorted(alternative.weekdays)))
    if alternative.start_date != start_date or alternative.end_date != end_date:
        parts.append(
            f"{alternative.start_date.strftime('%d %B %Y')} to "
            f"{alternative.end_date.strftime('%d %B %Y')}"
        )
    if alternative.period:
        parts.append(alternative.period)
    if alternative.exact_time is not None:
        parts.append(f"at {alternative.exact_time:%H:%M}")
    if alternative.earliest_time is not None:
        operator = "from" if alternative.earliest_inclusive else "after"
        parts.append(f"{operator} {alternative.earliest_time:%H:%M}")
    if alternative.latest_time is not None:
        operator = "until" if alternative.latest_inclusive else "before"
        parts.append(f"{operator} {alternative.latest_time:%H:%M}")
    return " ".join(parts) or "any time"


def check_availability_range(
    config: dict,
    intent: dict,
    calendar_factory: Callable[[str | None], CalendarClient],
) -> str:
    """Search configured calendars for real appointment openings in a date range."""
    booking = config.get("booking", {})
    if not config.get("modules", {}).get("booking"):
        raise ValueError("Calendar booking is disabled.")

    allowed_fields = {
        "intent", "service", "location", "consultant", "start_date", "end_date",
        "next_available", "limit", "alternatives", "time_of_day", "exact_time",
    }
    if set(intent) - allowed_fields:
        raise ValueError("Please clarify the requested appointment filters.")
    default_range = intent.get("next_available", False)
    if not isinstance(default_range, bool):
        raise ValueError("Please clarify the dates you'd like me to check.")
    if default_range:
        if intent.get("start_date") or intent.get("end_date"):
            raise ValueError("Please clarify the dates you'd like me to check.")
        timezone = pytz.timezone(config.get("client", {}).get("timezone", "UTC"))
        start_date = datetime.now(timezone).date()
        end_date = _add_months(start_date, MAX_AVAILABILITY_RANGE_MONTHS)
    else:
        try:
            start_date = date.fromisoformat(str(intent.get("start_date", "")).strip())
            end_date = date.fromisoformat(str(intent.get("end_date", "")).strip())
        except ValueError as exc:
            raise ValueError("Please tell me the start and end dates you'd like me to check.") from exc
    if end_date < start_date:
        raise ValueError("The end date must be on or after the start date.")
    if end_date > _add_months(start_date, MAX_AVAILABILITY_RANGE_MONTHS):
        raise ValueError(
            f"I can check up to {MAX_AVAILABILITY_RANGE_MONTHS} calendar months at a time. "
            "Please choose a shorter date range."
        )

    alternatives = _parse_alternatives(intent, start_date, end_date)
    limit = intent.get("limit", MAX_AVAILABILITY_RESULTS)
    if type(limit) is not int or not 1 <= limit <= MAX_AVAILABILITY_RESULTS:
        raise ValueError(f"Please request between 1 and {MAX_AVAILABILITY_RESULTS} appointment options.")
    period = alternatives[0].period if "alternatives" not in intent else None
    requested_time = alternatives[0].exact_time if "alternatives" not in intent else None
    filter_text = ""
    if "alternatives" in intent:
        descriptions = [_describe_alternative(item, start_date, end_date) for item in alternatives]
        filter_text = "\nMatching: " + " OR ".join(descriptions) + "."

    service_name = str(intent.get("service", "")).strip()
    if not service_name:
        raise ValueError("Please tell me which service you'd like me to check.")
    service = _configured_item(booking.get("services", []), service_name, "service")

    locations = booking.get("locations", [])
    location_name = str(intent.get("location", "")).strip()
    if not location_name and len(locations) == 1:
        location_name = str(locations[0].get("name", ""))
    if not location_name:
        raise ValueError("Please tell me which clinic location you'd like me to check.")
    location = _configured_item(locations, location_name, "location")

    timezone = pytz.timezone(config.get("client", {}).get("timezone", "UTC"))
    consultants = configured_consultants(booking)
    requested_consultant = str(intent.get("consultant", "")).strip() or None
    if requested_consultant:
        consultant = resolve_consultant(booking, requested_consultant)
        if consultant is None:
            raise ValueError("No consultants are configured for appointment bookings.")
        calendars = [(consultant["name"], calendar_factory(consultant["name"]))]
    elif consultants:
        calendars = [
            (consultant["name"], calendar_factory(consultant["name"]))
            for consultant in consultants
        ]
    else:
        calendars = [("", calendar_factory(None))]

    openings = []
    for consultant_name, calendar in calendars:
        slots = calendar.find_available_slots(
            start_date=start_date,
            end_date=end_date,
            duration_minutes=service["duration_minutes"],
            business_hours=booking["business_hours"],
            booking_days=location.get("days", []),
            location=location.get("name", ""),
        )
        for slot in slots:
            if not any(item.matches(slot.date, slot.start_time) for item in alternatives):
                continue
            if consultant_name and consultant_slot_is_reserved(
                consultant_name,
                slot.date,
                slot.start_time,
            ):
                continue
            start = timezone.localize(datetime.combine(slot.date, slot.start_time))
            openings.append((start, consultant_name, slot))

    openings.sort(key=lambda result: result[0])
    start_text = start_date.strftime("%A, %d %B %Y")
    end_text = end_date.strftime("%A, %d %B %Y")
    if not openings:
        period_text = f" {period}" if period else ""
        time_text = f" at {requested_time.strftime('%H:%M')}" if requested_time else ""
        return (
            f"I couldn't find an available{period_text} {service['name']} appointment{time_text} from "
            f"{start_text} to {end_text}.{filter_text} Would another date range work?"
        )

    lines = []
    for start, consultant_name, _slot in openings[:limit]:
        consultant_text = f" with {consultant_name}" if consultant_name else ""
        lines.append(
            f"- {start.strftime('%A, %d %B')} at {start.strftime('%H:%M')}"
            f"{consultant_text}"
        )
    time_text = f" at {requested_time.strftime('%H:%M')}" if requested_time else ""
    response = (
        f"These {service['name']} {period + ' ' if period else ''}times{time_text} are currently available from {start_text} "
        f"to {end_text}:{filter_text}\n" + "\n".join(lines)
    )
    if len(openings) > limit:
        response += "\nThere are more available times in this range if you'd like additional options."
    response += "\nThese times are not booked or reserved yet."
    return response


def check_slot_availability(
    config: dict,
    intent: dict,
    calendar_factory: Callable[[str | None], CalendarClient],
    remember_consultant: Callable[[dict, str], None] | None = None,
) -> str:
    """Check one service, date and time across the configured calendars.

    Same procedure as the Telegram availability check. When no consultant was
    requested and several are configured, one is assigned from those that are free
    and passed to remember_consultant so the later booking keeps that consultant.
    """
    booking = config.get("booking", {})
    locations = booking.get("locations", [])
    service_name = str(intent.get("service", "")).strip()
    location_name = str(intent.get("location", "")).strip()
    if not service_name or not intent.get("date") or not intent.get("time"):
        raise ValueError("Please tell me the service, date, and time you'd like me to check.")
    if not location_name and len(locations) == 1:
        location_name = locations[0]["name"]
    if not location_name:
        raise ValueError("Please tell me which clinic location you'd like me to check.")

    service = _configured_item(booking.get("services", []), service_name, "service")
    location = _configured_item(locations, location_name, "location")
    try:
        booking_date = date.fromisoformat(str(intent["date"]).strip())
        start_time = datetime.strptime(str(intent["time"]).strip(), "%H:%M").time()
    except (ValueError, KeyError) as exc:
        raise ValueError("I couldn't identify that date and time. Please clarify them.") from exc

    timezone = pytz.timezone(config.get("client", {}).get("timezone", "UTC"))
    try:
        validate_booking_slot(
            booking_date,
            start_time,
            service["duration_minutes"],
            booking["business_hours"],
            location.get("days", []),
            str(timezone),
        )
    except ValueError as exc:
        raise ValueError("Could you share another preferred date and time?") from exc

    consultant_name = str(intent.get("consultant", "")).strip() or None
    consultants = configured_consultants(booking)
    consultant = (
        resolve_consultant(booking, consultant_name)
        if consultant_name or len(consultants) <= 1
        else None
    )
    if consultant and consultant_slot_is_reserved(consultant["name"], booking_date, start_time):
        return (
            f"That time isn't available with {consultant['name']}. "
            "What other date and time would work?"
        )
    slot_text = (
        f"{service['name']} on {booking_date.strftime('%A, %B')} "
        f"{booking_date.day}, {booking_date.year} "
        f"at {start_time.strftime('%H:%M')}"
    )
    if consultants and consultant is None:
        free = [
            candidate for candidate in consultants
            if not consultant_slot_is_reserved(candidate["name"], booking_date, start_time)
            and calendar_factory(candidate["name"]).is_slot_available(
                booking_date, start_time, service["duration_minutes"]
            )
        ]
        consultant = allocate_consultant(free)
        if consultant is None:
            return (
                f"{slot_text} isn't available with either consultant. "
                "What other date and time would work?"
            )
        available = True
        if remember_consultant is not None:
            remember_consultant(
                {
                    **intent,
                    "service": service["name"],
                    "date": booking_date.isoformat(),
                    "time": start_time.strftime("%H:%M"),
                    "location": location["name"],
                },
                consultant["name"],
            )
    else:
        available = calendar_factory(consultant_name).is_slot_available(
            booking_date, start_time, service["duration_minutes"]
        )
    consultant_text = f" with {consultant['name']}" if consultant else ""
    if available:
        return (
            f"{slot_text} is available at {location['name']}{consultant_text}. "
            "It isn't reserved yet. Would you like me to book it?"
        )
    return format_unavailable_slot(
        slot_text, location["name"], consultant["name"] if consultant else None,
    )
