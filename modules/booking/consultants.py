import os
import random
from datetime import date, time


def configured_consultants(booking: dict) -> list[dict]:
    configured = booking.get("consultants", [])
    if not isinstance(configured, list):
        raise ValueError("booking.consultants must be a list of consultant names and calendar IDs.")

    consultants = []
    for configured_consultant in configured:
        consultant = dict(configured_consultant)
        name = str(consultant.get("name", "")).strip()
        if not name:
            raise ValueError("Each configured consultant needs a name.")

        calendar_id_env = consultant.get("calendar_id_env")
        if calendar_id_env:
            consultant["calendar_id"] = os.environ.get(calendar_id_env, "").strip()
            if not consultant["calendar_id"]:
                raise ValueError(f"Set {calendar_id_env} in your .env file.")
        if not consultant.get("calendar_id"):
            raise ValueError(f"Set a calendar ID for {name} in booking.consultants.")
        consultant["name"] = name
        consultants.append(consultant)

    return consultants


def resolve_consultant(booking: dict, consultant_name: str | None) -> dict | None:
    consultants = configured_consultants(booking)
    if not consultants:
        return None
    if not consultant_name:
        if len(consultants) == 1:
            return consultants[0]
        names = ", ".join(consultant["name"] for consultant in consultants)
        raise ValueError(f"Please tell me which consultant you prefer: {names}.")

    requested = consultant_name.strip().casefold()
    exact_matches = [
        consultant for consultant in consultants
        if consultant["name"].casefold() == requested
    ]
    matches = exact_matches or [
        consultant for consultant in consultants
        if requested in consultant["name"].casefold()
        or consultant["name"].casefold() in requested
    ]
    if not matches:
        names = ", ".join(consultant["name"] for consultant in consultants)
        raise ValueError(f"Unknown consultant '{consultant_name}'. Choose from: {names}.")
    if len(matches) > 1:
        raise ValueError(
            f"More than one consultant matches '{consultant_name}'. Use the exact name."
        )
    return matches[0]


def allocate_consultant(available_consultants: list[dict]) -> dict | None:
    """Choose the consultant for a patient with no preference.

    Serena first. Sarah only when Serena is not available. Any other configured
    consultant after those, in configured order.
    """
    for preferred in ("serena", "sarah"):
        for consultant in available_consultants:
            if preferred in consultant["name"].casefold():
                return consultant
    return available_consultants[0] if available_consultants else None


def consultant_slot_is_reserved(
    consultant_name: str | None,
    appointment_date: date,
    start_time: time,
) -> bool:
    """Return whether a Singapore-local slot is internally reserved."""
    if not consultant_name:
        return False

    name = consultant_name.casefold()
    if "sarah" in name:
        return (
            start_time in {time(16), time(17)}
            or (
                appointment_date.weekday() == 3
                and start_time <= time(12)
            )
            or appointment_date.weekday() == 4
        )
    if "serena" in name:
        return appointment_date.weekday() == 2
    return False


def free_consultants(booking: dict, details: dict, calendar_factory) -> list[dict] | None:
    """Consultants who could see a patient at the booking's date and time.

    None means it cannot be worked out (details incomplete, calendar unreachable).
    """
    try:
        service = next(
            item for item in booking.get("services", [])
            if item["name"].casefold() == str(details.get("service", "")).strip().casefold()
        )
        appointment_date = date.fromisoformat(details["date"])
        start_time = time.fromisoformat(details["time"])
        free = []
        for consultant in configured_consultants(booking):
            if consultant_slot_is_reserved(consultant["name"], appointment_date, start_time):
                continue
            if calendar_factory(consultant["name"]).is_slot_available(
                appointment_date, start_time, service["duration_minutes"]
            ):
                free.append(consultant)
        return free
    except Exception:
        return None


def free_consultant_names(booking: dict, details: dict, calendar_factory) -> list[str]:
    """Names from free_consultants; empty when unknown."""
    return [item["name"] for item in free_consultants(booking, details, calendar_factory) or []]


def apply_default_consultant(booking: dict, details: dict, calendar_factory) -> None:
    """Fill in the consultant for a patient with no preference (changes ``details``).

    The patient is marked as not having chosen (consultant_auto) so the pick is made
    again if the date or time changes. Does nothing when no consultants are configured
    or the slot cannot be checked yet. Raises ValueError when nobody is free.
    """
    details.pop("consultant_auto", None)
    if details.get("consultant"):
        return
    details.pop("consultant", None)
    try:
        if not configured_consultants(booking):
            return
    except ValueError:
        return  # misconfigured calendars: leave it to the booking step, as before
    free = free_consultants(booking, details, calendar_factory)
    if free is None:
        return
    chosen = allocate_consultant(free)
    if chosen is None:
        raise ValueError("That time isn't available with any consultant. Please choose another date and time.")
    details["consultant"] = chosen["name"]
    details["consultant_auto"] = "yes"
