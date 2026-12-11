"""Rules for a single follow-up to an unanswered general enquiry."""

import asyncio
import logging
import re
import time

from core.privacy import PrivacyError

logger = logging.getLogger(__name__)

FOLLOWUP_DELAY_SECONDS = 8 * 60 * 60
REPLY_WINDOW_SECONDS = 24 * 60 * 60
WINDOW_MARGIN_SECONDS = 5 * 60
FOLLOWUP_TEXT = (
    "Hello! I'm following up on your enquiry. Do you have any other questions "
    "about our services, or would you like help arranging an appointment?"
)

_GENERAL_INFORMATION = re.compile(
    r"\b(?:services?|clinics?|program(?:me)?s?|physio(?:therapy)?|"
    r"therap(?:y|ies)|treatments?|evaluations?|assessments?|"
    r"consultations?|fees?|prices?|pric(?:e|ing)|costs?|rates?|charges?|"
    r"available|availability|hours?|locations?|address|directions?|"
    r"referrals?|therapists?|physiotherapists?|consultants?|insurance|"
    r"do you (?:treat|see)|what do you offer)\b",
    re.IGNORECASE,
)
_QUESTION = re.compile(
    r"\?|^\s*(?:what|which|who|where|when|how|can|could|would|do|does|"
    r"is|are|may|please|tell me|i(?:'d| would) like|more (?:info|information))\b",
    re.IGNORECASE,
)
_EXCLUDED = re.compile(
    r"\b(?:cancel(?:lation|led)?|reschedul\w*|modif\w*|"
    r"confirm(?:ed|ation)?\s+(?:(?:my|our|the)\s+)?(?:attendance|appointment|booking)|"
    r"reminders?|my appointment|our appointment|"
    r"existing appointment|booked appointment|stop messaging|unsubscribe|"
    r"(?:book|schedule)\s+(?:an?\s+|the\s+|my\s+)?(?:appointment|session|consultation))\b",
    re.IGNORECASE,
)


def is_general_enquiry(text: str) -> bool:
    stripped = text.strip()
    return bool(
        stripped
        and not _EXCLUDED.search(stripped)
        and _GENERAL_INFORMATION.search(stripped)
        and (_QUESTION.search(stripped) or len(stripped.split()) <= 3)
    )


def patient_message_timestamp(value: object, *, now: float | None = None) -> int | None:
    current = time.time() if now is None else now
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{1,10}", value):
        return None
    timestamp = int(value)
    if timestamp <= 0 or timestamp > current:
        return None
    return timestamp


async def send_due_followups(store, whatsapp, history, calendar_clients, find_events) -> None:
    """Claim each due follow-up once and send only while its conditions still hold."""
    window = REPLY_WINDOW_SECONDS - WINDOW_MARGIN_SECONDS
    while True:
        claimed = await asyncio.to_thread(store.claim_conversation_followup, int(time.time()), window)
        if claimed is None:
            return
        phone, message_id = claimed
        status = "failed"
        try:
            calendars = await asyncio.to_thread(calendar_clients)
            if not calendars:
                logger.error("Conversation follow-up skipped: calendars unavailable")
            elif await asyncio.to_thread(find_events, phone):
                status = "skipped"
            elif not await asyncio.to_thread(
                store.conversation_followup_is_sendable, phone, message_id, int(time.time()), window
            ):
                status = "skipped"
            else:
                await whatsapp.send_text(phone, FOLLOWUP_TEXT)
                status = "sent"
                try:
                    await asyncio.to_thread(
                        history.add, phone, "assistant", FOLLOWUP_TEXT,
                        message_id=f"followup:{message_id}",
                    )
                except PrivacyError:
                    logger.error("Sent conversation follow-up not retained in history")
        except Exception:
            logger.error("Conversation follow-up failed")
        await asyncio.to_thread(store.finish_conversation_followup, phone, message_id, status)
