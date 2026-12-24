"""Cancelling several appointments at once: pick them, confirm once, report each."""

from __future__ import annotations

import re

from core.rescheduling import is_within_rescheduling_window

_ALL = re.compile(r"\b(?:all|both|every|everything|each)\b", re.IGNORECASE)
_ORDINALS = {
    "first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3,
    "fourth": 4, "4th": 4, "fifth": 5, "5th": 5,
}
_ORDINAL = re.compile(r"\b(" + "|".join(_ORDINALS) + r")\b", re.IGNORECASE)
_NUMBER = re.compile(r"(?<![\d:/-])\d{1,2}(?![\d:/-])(?!\s*(?:am|pm|st|nd|rd|th)\b)", re.IGNORECASE)


def parse_selection(text: str, count: int) -> list[int] | None:
    """Which appointments (1-based) the patient picked, or None when it is not clear.

    "all" and "both" pick every appointment. Otherwise the numbers or ordinals in the
    message are used: "1 and 3", "the first and second". A number outside the list makes
    the choice unclear, so the caller asks again instead of guessing.
    """
    if count < 2 or len(text) > 80:
        return None
    if _ALL.search(text):
        return list(range(1, count + 1))
    picks = [int(n) for n in _NUMBER.findall(text)]
    picks += [_ORDINALS[w.casefold()] for w in _ORDINAL.findall(text)]
    if not picks or any(n < 1 or n > count for n in picks):
        return None
    return sorted(set(picks))


def is_late(event: dict, timezone: str) -> bool:
    """True when cancelling now falls inside the 36 hour window (a 100% charge applies)."""
    start = event.get("start_datetime")
    if not start:
        return False
    try:
        return is_within_rescheduling_window(start, timezone)
    except (TypeError, ValueError):
        return False


def describe(event: dict) -> str:
    where = f" at {event['location']}" if event.get("location") else ""
    return f"*{event['summary']}* - {event['date']} at {event['time']}{where}"


def confirm_message(events: list[dict], timezone: str) -> str:
    lines = [f"You are about to cancel these {len(events)} appointments:", ""]
    late = False
    for number, event in enumerate(events, 1):
        flag = is_late(event, timezone)
        late = late or flag
        lines.append(f"{number}. {describe(event)}" + (" (within 36 hours)" if flag else ""))
    if late:
        lines += [
            "",
            "Appointments within 36 hours carry a 100% cancellation charge unless you "
            "have a valid medical certificate (MC).",
        ]
    lines += ["", f"Reply YES to cancel all {len(events)}, or NO to keep them."]
    return "\n".join(lines)


def results_message(cancelled: list[dict], failed: list[dict]) -> str:
    lines = []
    if cancelled:
        lines.append("Cancelled:")
        lines += [f"- {describe(event)}" for event in cancelled]
    if failed:
        if lines:
            lines.append("")
        lines.append("I could not cancel these, so they are still booked:")
        lines += [f"- {describe(event)}" for event in failed]
        lines.append("Please try again or contact the clinic.")
    if cancelled:
        lines += [
            "",
            "To rebook, start a new booking and provide all booking details again; "
            "I will show the complete details for you to confirm.",
        ]
    return "\n".join(lines)


_YES_WORDS = re.compile(
    r"\s*(?:yes|yeah|yep|yup|confirm|confirmed|ok|okay|sure|please)"
    r"(?:[\s,.!]+(?:yes|yeah|confirm|confirmed|please|proceed|go ahead|do it|cancel(?: them| both| all)?))*[.!]*\s*",
    re.IGNORECASE,
)
_NO_WORDS = re.compile(r"\s*(?:no|nope|nah|don'?t|do not|never ?mind|keep them|stop)[.!]*\s*", re.IGNORECASE)


def is_cancel_yes(text: str) -> bool:
    """A plain "yes", "yes confirm" or "yes please" to the app's own cancel question."""
    return bool(_YES_WORDS.fullmatch(text))


def is_cancel_no(text: str) -> bool:
    return bool(_NO_WORDS.fullmatch(text))


_CLAIM = re.compile(
    r"\bcancel\w*\b.{0,120}\b(?:processing|in progress|being processed|updated|done|complete[d]?|"
    r"i['\u2019]?ll confirm|i will confirm|has been|have been|now)\b"
    r"|\b(?:processing|cancelling|canceling)\b.{0,60}\bcancel\w*\b"
    r"|\b(?:has|have|is|are|been|now)\s+(?:been\s+|now\s+)?cancel(?:led|ed)\b"
    r"|\bplease confirm that you want to cancel\b",
    re.IGNORECASE | re.DOTALL,
)


def claims_cancellation(reply: str) -> bool:
    """The AI wrote about cancelling as if it were doing it, without asking the app to."""
    return bool(_CLAIM.search(reply))
