"""Hand a chat over to staff when part of a patient's message needs a human."""

import asyncio
import logging
import re

logger = logging.getLogger(__name__)

_HANDOVER_NOTICE = (
    "Thanks for your message. I've flagged this for our team to review. "
    "If there's anything else you'd like us to know, please feel free to send it here."
)
_HANDOVER_CLOSING = "Thank you for your patience."
HANDOVER_PLACEHOLDER = f"{_HANDOVER_NOTICE} {_HANDOVER_CLOSING}"
_EXISTING_HANDOVER_NOTICE = re.compile(
    r"\s+".join(re.escape(word) for word in _HANDOVER_NOTICE.split())
    + r"(?:\s+"
    + r"\s+".join(re.escape(word) for word in _HANDOVER_CLOSING.split())
    + r")?",
    re.IGNORECASE,
)
UNSUPPORTED_FILE_HANDOVER_REASON = "Unsupported file received"
HANDOVER_PAUSE_FAILURE_REPLY = (
    "I couldn't route this to our team just now. Please contact the clinic directly."
)
BOOKING_HANDOVER_REPLY = (
    "This booking needs review by our administrative team. "
    "Please leave any additional details here."
)

HANDOVER_REASONS = {"clinical", "admin"}

_ADMIN_HANDOVER_PROMISE = re.compile(
    r"\b(?:administrative|admin) team\b[^.!?\n]{0,120}"
    r"\b(?:will|can|could|may|would|must|should|needs? to|has to|"
    r"is available to)\b[^.!?\n]{0,60}"
    r"\b(?:assist|help|review|check|handle|follow up|contact|confirm|arrange)\b",
    re.IGNORECASE,
)

# Boilerplate the model adds while collecting booking details; not a handover.
_ROUTINE_BOOKING_ASSIST = re.compile(
    r"[^.!?\n]*\b(?:administrative|admin) team\b[^.!?\n]{0,40}\b(?:can|could)\s+assist\b"
    r"[^.!?\n]{0,40}\b(?:appointment request|booking)\b[^.!?\n]*[.!?]?",
    re.IGNORECASE,
)


class StaffHandoverRequired(ValueError):
    """A valid request needs staff rather than an automated booking attempt."""


def has_admin_handover_promise(text: str) -> bool:
    """Return whether a reply promises that staff will act on the request."""
    text = _ROUTINE_BOOKING_ASSIST.sub("", text or "")
    return bool(_ADMIN_HANDOVER_PROMISE.search(text))


_CONSULTATION_REQUEST = re.compile(
    r"\b(?:would like|want|need|hope|request)\b.{0,40}"
    r"\bto\s+consult\s+(?:with\s+)?(?:consultant\s+)?[A-Z][\w'-]*\b",
    re.IGNORECASE,
)


def handover_reason(intent: dict) -> str:
    reason = str(intent.get("reason", "")).strip().lower()
    return reason if reason in HANDOVER_REASONS else "admin"


def is_consultation_booking_request(text: str) -> bool:
    """Distinguish a request to book a consultation from asking to speak to staff."""
    return bool(_CONSULTATION_REQUEST.search(text))


def compose_handover_reply(visible_text: str) -> str:
    """Answerable parts first, then the placeholder for the part Sally cannot answer."""
    visible_text = (visible_text or "").strip()
    visible_text, removed = _EXISTING_HANDOVER_NOTICE.subn("", visible_text)
    if removed:
        visible_text = re.sub(r"[ \t]+\n", "\n", visible_text)
        visible_text = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", visible_text)
    visible_text = re.sub(
        r"(?i)(?:^|(?<=[.!?])\s+)[^.!?\n]*(?:administrative|admin) team"
        r"[^.!?\n]*(?:assist|help|review|check|handle|contact|follow up)"
        r"[^.!?\n]*[.!?]?",
        "",
        visible_text,
    ).strip()
    if not visible_text:
        return HANDOVER_PLACEHOLDER
    return f"{visible_text}\n\n{HANDOVER_PLACEHOLDER}"


async def pause_dashboard_for_handover(
    dashboard_store,
    channel: str,
    contact_id: str,
    reason: str,
) -> bool:
    """Persist the staff handover before telling the patient it is queued."""
    if dashboard_store is None:
        logger.error("Cannot hand over chat to staff: dashboard database is unavailable")
        return False
    try:
        await asyncio.to_thread(
            dashboard_store.pause_for_handover,
            channel,
            contact_id,
            reason,
        )
    except Exception:
        logger.error("Could not save dashboard handover")
        return False
    return True
