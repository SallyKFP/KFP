"""PostgreSQL storage for the staff dashboard on/off switches.

Switch state and processed human-message identifiers are stored.
No message content is kept.
"""

import logging
import re
from collections.abc import Callable

import psycopg
from psycopg.rows import dict_row

CHANNELS = ("whatsapp", "telegram")
logger = logging.getLogger(__name__)
DEFAULT_COUNTRY_CODE = "65"
INDONESIA_COUNTRY_CODE = "62"


class ContextGapError(ValueError):
    """The conversation has unresolved context gaps."""


def normalize_phone(raw: str, default_country_code: str = DEFAULT_COUNTRY_CODE) -> str | None:
    """Return the WhatsApp-style number (digits, international, no '+') or None if unusable.

    A leading 0 is read as an Indonesian local number; 8-digit numbers are read as
    local numbers of the default country (Singapore).
    """
    text = str(raw).strip()
    digits = re.sub(r"\D", "", text)
    if not digits:
        return None
    if text.startswith("+"):
        pass
    elif digits.startswith("00"):
        digits = digits[2:]
    elif digits.startswith("0"):
        digits = INDONESIA_COUNTRY_CODE + digits[1:]
    elif len(digits) == 8:
        digits = default_country_code + digits
    return digits if 10 <= len(digits) <= 15 and not digits.startswith("0") else None


def _validate(channel: str, contact_id: str) -> str:
    if channel not in CHANNELS:
        raise ValueError("Unsupported channel.")
    contact_id = str(contact_id).strip()
    if channel == "whatsapp":
        contact_id = re.sub(r"\D", "", contact_id)
    if not contact_id:
        raise ValueError("A contact ID is required.")
    return contact_id


class DashboardStore:
    def __init__(self, database_url: str):
        if not database_url.strip():
            raise ValueError("A PostgreSQL database URL is required.")
        self._database_url = database_url

    def initialize(self) -> None:
        with psycopg.connect(self._database_url) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dashboard_settings (
                    id BOOLEAN PRIMARY KEY DEFAULT TRUE CHECK (id),
                    bot_enabled BOOLEAN NOT NULL DEFAULT TRUE
                )
                """
            )
            conn.execute(
                "ALTER TABLE dashboard_settings "
                "ADD COLUMN IF NOT EXISTS new_contacts_enabled BOOLEAN NOT NULL DEFAULT TRUE"
            )
            conn.execute(
                "INSERT INTO dashboard_settings (id) VALUES (TRUE) ON CONFLICT DO NOTHING"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dashboard_contacts (
                    channel TEXT NOT NULL CHECK (channel IN ('whatsapp', 'telegram')),
                    contact_id TEXT NOT NULL,
                    contact_label TEXT,
                    bot_enabled BOOLEAN NOT NULL DEFAULT TRUE,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (channel, contact_id)
                )
                """
            )
            conn.execute(
                "ALTER TABLE dashboard_contacts ADD COLUMN IF NOT EXISTS handover_reason TEXT"
            )
            conn.execute(
                "ALTER TABLE dashboard_contacts ADD COLUMN IF NOT EXISTS canonical_label TEXT"
            )
            conn.execute(
                "ALTER TABLE dashboard_contacts ADD COLUMN IF NOT EXISTS whatsapp_profile_name TEXT"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dashboard_processed_echoes (
                    message_id TEXT PRIMARY KEY
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dashboard_handover_events (
                    message_id TEXT PRIMARY KEY,
                    contact_id TEXT NOT NULL,
                    sender TEXT NOT NULL CHECK (sender IN ('patient', 'staff')),
                    message_type TEXT NOT NULL,
                    sent_at BIGINT,
                    status TEXT NOT NULL CHECK (status IN ('pending', 'saved', 'gap', 'acknowledged'))
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS dashboard_handover_events_contact_status "
                "ON dashboard_handover_events (contact_id, status)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dashboard_conversation_followups (
                    contact_id TEXT PRIMARY KEY,
                    message_id TEXT NOT NULL,
                    patient_at BIGINT,
                    due_at BIGINT,
                    claimed_at BIGINT,
                    status TEXT NOT NULL CHECK (
                        status IN ('waiting', 'pending', 'claimed', 'sent', 'skipped', 'failed', 'cancelled')
                    )
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS dashboard_conversation_followups_due "
                "ON dashboard_conversation_followups (status, due_at)"
            )

    def register_contact(
        self, channel: str, contact_id: str, contact_label: str | None = None
    ) -> bool:
        """Record the contact and return True if Sally should reply to it."""
        contact_id = _validate(channel, contact_id)
        label = (contact_label or "").strip() or None
        with psycopg.connect(self._database_url) as conn:
            row = conn.execute(
                """
                WITH upserted AS (
                    INSERT INTO dashboard_contacts (
                        channel, contact_id, contact_label, whatsapp_profile_name, bot_enabled
                    )
                    VALUES (
                        %s, %s,
                        CASE WHEN %s = 'telegram' THEN %s ELSE NULL END,
                        CASE WHEN %s = 'whatsapp' THEN %s ELSE NULL END,
                        COALESCE((SELECT new_contacts_enabled FROM dashboard_settings), TRUE)
                    )
                    ON CONFLICT (channel, contact_id) DO UPDATE
                    SET contact_label = CASE
                            WHEN EXCLUDED.channel = 'telegram'
                            THEN COALESCE(EXCLUDED.contact_label, dashboard_contacts.contact_label)
                            ELSE dashboard_contacts.contact_label
                        END,
                        whatsapp_profile_name = CASE
                            WHEN EXCLUDED.channel = 'whatsapp'
                            THEN COALESCE(
                                EXCLUDED.whatsapp_profile_name,
                                dashboard_contacts.whatsapp_profile_name
                            )
                            ELSE dashboard_contacts.whatsapp_profile_name
                        END
                    RETURNING bot_enabled
                )
                SELECT upserted.bot_enabled AND settings.bot_enabled
                FROM upserted, dashboard_settings settings
                """,
                (channel, contact_id, channel, label, channel, label),
            ).fetchone()
            if row is None:
                raise RuntimeError("Dashboard settings are missing.")
            enabled = bool(row[0])
            if enabled and channel == "whatsapp":
                gap = conn.execute(
                    "SELECT 1 FROM dashboard_handover_events WHERE contact_id = %s "
                    "AND status IN ('pending', 'gap') LIMIT 1", (contact_id,),
                ).fetchone()
                enabled = not bool(gap)
        return enabled

    def is_contact_enabled(self, channel: str, contact_id: str) -> bool:
        """Read-only check: False if the global switch or this contact's switch is off."""
        contact_id = _validate(channel, contact_id)
        with psycopg.connect(self._database_url) as conn:
            global_row = conn.execute("SELECT bot_enabled FROM dashboard_settings").fetchone()
            contact_row = conn.execute(
                "SELECT bot_enabled FROM dashboard_contacts WHERE channel = %s AND contact_id = %s",
                (channel, contact_id),
            ).fetchone()
        if global_row and not global_row[0]:
            return False
        return bool(contact_row[0]) if contact_row else True

    def get_global_enabled(self) -> bool:
        with psycopg.connect(self._database_url) as conn:
            row = conn.execute("SELECT bot_enabled FROM dashboard_settings").fetchone()
        return bool(row[0]) if row else True

    def set_global_enabled(self, enabled: bool) -> None:
        with psycopg.connect(self._database_url) as conn:
            conn.execute(
                "INSERT INTO dashboard_settings (id, bot_enabled) VALUES (TRUE, %s) "
                "ON CONFLICT (id) DO UPDATE SET bot_enabled = EXCLUDED.bot_enabled",
                (bool(enabled),),
            )
            if not enabled:
                conn.execute(
                    "UPDATE dashboard_conversation_followups SET status = 'cancelled' "
                    "WHERE status IN ('waiting', 'pending', 'claimed')"
                )

    def get_new_contacts_enabled(self) -> bool:
        with psycopg.connect(self._database_url) as conn:
            row = conn.execute("SELECT new_contacts_enabled FROM dashboard_settings").fetchone()
        return bool(row[0]) if row else True

    def set_new_contacts_enabled(self, enabled: bool) -> None:
        with psycopg.connect(self._database_url) as conn:
            conn.execute(
                "INSERT INTO dashboard_settings (id, new_contacts_enabled) VALUES (TRUE, %s) "
                "ON CONFLICT (id) DO UPDATE SET new_contacts_enabled = EXCLUDED.new_contacts_enabled",
                (bool(enabled),),
            )

    def import_whatsapp_contacts(
        self, contacts: list[tuple[str, str | None]], enabled: bool
    ) -> tuple[int, int]:
        """Import canonical labels and switch states; return (added, already_existing).

        Existing numbers keep their switch; a supplied label replaces their canonical label.
        """
        added = 0
        with psycopg.connect(self._database_url) as conn:
            for number, label in contacts:
                number = _validate("whatsapp", number)
                cursor = conn.execute(
                    "INSERT INTO dashboard_contacts (channel, contact_id, canonical_label, bot_enabled) "
                    "VALUES ('whatsapp', %s, %s, %s) ON CONFLICT (channel, contact_id) DO NOTHING",
                    (number, _clean_label(label), bool(enabled)),
                )
                if cursor.rowcount:
                    added += 1
                else:
                    cleaned_label = _clean_label(label)
                    if cleaned_label:
                        conn.execute(
                            "UPDATE dashboard_contacts SET canonical_label = %s "
                            "WHERE channel = 'whatsapp' AND contact_id = %s",
                            (cleaned_label, number),
                        )
        return added, len(contacts) - added

    def set_canonical_contact_label(
        self, channel: str, contact_id: str, label: str
    ) -> bool:
        contact_id = _validate(channel, contact_id)
        cleaned_label = _clean_label(label)
        if not cleaned_label:
            raise ValueError("A canonical contact label is required.")
        with psycopg.connect(self._database_url) as conn:
            cursor = conn.execute(
                "UPDATE dashboard_contacts SET canonical_label = %s, "
                "updated_at = CURRENT_TIMESTAMP "
                "WHERE channel = %s AND contact_id = %s",
                (cleaned_label, channel, contact_id),
            )
            return cursor.rowcount > 0

    def set_contact_enabled(self, channel: str, contact_id: str, enabled: bool) -> bool:
        contact_id = _validate(channel, contact_id)
        with psycopg.connect(self._database_url) as conn:
            if channel == "whatsapp" and enabled:
                conn.execute(
                    "SELECT 1 FROM dashboard_contacts WHERE channel = %s "
                    "AND contact_id = %s FOR UPDATE", (channel, contact_id),
                )
                gap = conn.execute(
                    "SELECT 1 FROM dashboard_handover_events WHERE contact_id = %s "
                    "AND status IN ('pending', 'gap') LIMIT 1", (contact_id,),
                ).fetchone()
                if gap:
                    raise ContextGapError("Acknowledge the missing conversation context first.")
            cursor = conn.execute(
                "UPDATE dashboard_contacts SET bot_enabled = %s, updated_at = CURRENT_TIMESTAMP, "
                "handover_reason = CASE WHEN %s THEN NULL ELSE handover_reason END "
                "WHERE channel = %s AND contact_id = %s",
                (bool(enabled), bool(enabled), channel, contact_id),
            )
            if channel == "whatsapp" and not enabled:
                self._cancel_conversation_followup(conn, contact_id)
            return cursor.rowcount > 0

    def pause_for_handover(self, channel: str, contact_id: str, reason: str) -> None:
        """Switch Sally off for this chat because a human needs to answer part of it."""
        contact_id = _validate(channel, contact_id)
        with psycopg.connect(self._database_url) as conn:
            conn.execute(
                "INSERT INTO dashboard_contacts (channel, contact_id, bot_enabled, handover_reason) "
                "VALUES (%s, %s, FALSE, %s) "
                "ON CONFLICT (channel, contact_id) DO UPDATE SET bot_enabled = FALSE, "
                "handover_reason = EXCLUDED.handover_reason, updated_at = CURRENT_TIMESTAMP",
                (channel, contact_id, reason),
            )
            if channel == "whatsapp":
                self._cancel_conversation_followup(conn, contact_id)

    def pause_for_whatsapp_echo(self, contact_id: str, message_id: str) -> bool:
        """Pause the recipient once per human message, even if its webhook is retried."""
        contact_id = _validate("whatsapp", contact_id)
        if not isinstance(message_id, str) or not message_id.strip():
            raise ValueError("A message ID is required.")
        with psycopg.connect(self._database_url) as conn:
            inserted = conn.execute(
                "INSERT INTO dashboard_processed_echoes (message_id) VALUES (%s) "
                "ON CONFLICT DO NOTHING",
                (message_id,),
            )
            if not inserted.rowcount:
                return False
            conn.execute(
                """
                INSERT INTO dashboard_contacts (channel, contact_id, bot_enabled)
                VALUES ('whatsapp', %s, FALSE)
                ON CONFLICT (channel, contact_id) DO UPDATE
                SET bot_enabled = FALSE, updated_at = CURRENT_TIMESTAMP
                """,
                (contact_id,),
            )
        return True

    def begin_handover_capture(
        self, contact_id: str, message_id: str, sender: str, message_type: str,
        sent_at: int | None,
    ) -> bool:
        """Record a pending capture, pausing a new staff echo in the same transaction.

        Return False for an echo handled before capture tracking existed.
        """
        contact_id = _validate("whatsapp", contact_id)
        if (sender not in {"patient", "staff"} or not isinstance(message_id, str)
                or not message_id.strip() or not isinstance(message_type, str)
                or not re.fullmatch(r"[a-z_]{1,32}", message_type)
                or (sent_at is not None and
                    (type(sent_at) is not int or not 0 <= sent_at <= 4102444800))):
            raise ValueError("Invalid handover message.")
        with psycopg.connect(self._database_url) as conn:
            old_echo = False
            if sender == "staff":
                inserted = conn.execute(
                    "INSERT INTO dashboard_processed_echoes (message_id) VALUES (%s) "
                    "ON CONFLICT DO NOTHING", (message_id,),
                )
                old_echo = not inserted.rowcount
                if inserted.rowcount:
                    conn.execute(
                        "INSERT INTO dashboard_contacts (channel, contact_id, bot_enabled) "
                        "VALUES ('whatsapp', %s, FALSE) ON CONFLICT (channel, contact_id) "
                        "DO UPDATE SET bot_enabled = FALSE, updated_at = CURRENT_TIMESTAMP",
                        (contact_id,),
                    )
                    self._cancel_conversation_followup(conn, contact_id)
            contact = conn.execute(
                "SELECT 1 FROM dashboard_contacts WHERE channel = 'whatsapp' "
                "AND contact_id = %s FOR UPDATE", (contact_id,),
            ).fetchone()
            if not contact:
                raise ValueError("Handover contact is missing.")
            if not old_echo:
                conn.execute(
                    "INSERT INTO dashboard_handover_events "
                    "(message_id, contact_id, sender, message_type, sent_at, status) "
                    "VALUES (%s, %s, %s, %s, %s, 'pending') ON CONFLICT DO NOTHING",
                    (message_id, contact_id, sender, message_type, sent_at),
                )
            event = conn.execute(
                "SELECT contact_id, sender FROM dashboard_handover_events WHERE message_id = %s",
                (message_id,),
            ).fetchone()
            if not event:
                return False
            if event != (contact_id, sender):
                raise ValueError("Handover message ID belongs to another event.")
            return True

    def finish_handover_capture(
        self, contact_id: str, message_id: str, save: Callable[[], bool]
    ) -> None:
        """Save under the contact lock; the callback must tolerate transaction retries."""
        contact_id = _validate("whatsapp", contact_id)
        with psycopg.connect(self._database_url) as conn:
            conn.execute(
                "SELECT 1 FROM dashboard_contacts WHERE channel = 'whatsapp' "
                "AND contact_id = %s FOR UPDATE", (contact_id,),
            )
            row = conn.execute(
                "SELECT status, message_type FROM dashboard_handover_events "
                "WHERE message_id = %s AND contact_id = %s FOR UPDATE",
                (message_id, contact_id),
            ).fetchone()
            if not row:
                raise ValueError("Handover message is missing.")
            if row[0] != "pending":
                return
            status = "saved" if save() else "gap"
            conn.execute(
                "UPDATE dashboard_handover_events SET status = %s WHERE message_id = %s",
                (status, message_id),
            )

    def acknowledge_handover_gaps(
        self, contact_id: str, expected_ids: list[str], mark_gap: Callable[[], None]
    ) -> None:
        """Acknowledge the exact set shown after retaining an idempotent context marker."""
        contact_id = _validate("whatsapp", contact_id)
        with psycopg.connect(self._database_url) as conn:
            conn.execute(
                "SELECT 1 FROM dashboard_contacts WHERE channel = 'whatsapp' "
                "AND contact_id = %s FOR UPDATE", (contact_id,),
            )
            rows = conn.execute(
                "SELECT message_id FROM dashboard_handover_events WHERE contact_id = %s "
                "AND status IN ('pending', 'gap') ORDER BY message_id FOR UPDATE",
                (contact_id,),
            ).fetchall()
            # Compare sorted in Python: the database's ORDER BY follows its locale
            # collation, which orders mixed-case message ids differently.
            ids = sorted(row[0] for row in rows)
            if ids != sorted(expected_ids):
                raise ContextGapError("Conversation warnings changed. Refresh the dashboard.")
            if ids:
                mark_gap()
                conn.execute(
                    "UPDATE dashboard_handover_events SET status = 'acknowledged' "
                    "WHERE contact_id = %s AND status IN ('pending', 'gap')",
                    (contact_id,),
                )

    def list_handover_gaps(self, contact_id: str) -> list[dict]:
        contact_id = _validate("whatsapp", contact_id)
        with psycopg.connect(self._database_url, row_factory=dict_row) as conn:
            return conn.execute(
                "SELECT message_id, sender, message_type, sent_at, status "
                "FROM dashboard_handover_events WHERE contact_id = %s "
                "AND status IN ('pending', 'gap') ORDER BY message_id", (contact_id,),
            ).fetchall()

    def list_all_handover_gaps(self) -> list[dict]:
        with psycopg.connect(self._database_url, row_factory=dict_row) as conn:
            return conn.execute(
                "SELECT contact_id, message_id, sender, message_type, sent_at, status "
                "FROM dashboard_handover_events WHERE status IN ('pending', 'gap') "
                "ORDER BY contact_id, message_id"
            ).fetchall()

    def handover_event_exists(self, contact_id: str, message_id: str) -> bool:
        contact_id = _validate("whatsapp", contact_id)
        with psycopg.connect(self._database_url) as conn:
            return bool(conn.execute(
                "SELECT 1 FROM dashboard_handover_events "
                "WHERE contact_id = %s AND message_id = %s",
                (contact_id, message_id),
            ).fetchone())

    def discard_deleted_handover_event(self, contact_id: str, message_id: str) -> None:
        contact_id = _validate("whatsapp", contact_id)
        with psycopg.connect(self._database_url) as conn:
            conn.execute(
                "SELECT 1 FROM dashboard_contacts WHERE channel = 'whatsapp' "
                "AND contact_id = %s FOR UPDATE", (contact_id,),
            )
            conn.execute(
                "UPDATE dashboard_handover_events SET status = 'saved' "
                "WHERE contact_id = %s AND message_id = %s "
                "AND status IN ('pending', 'gap')", (contact_id, message_id),
            )

    def list_contacts(self) -> list[dict]:
        with psycopg.connect(self._database_url, row_factory=dict_row) as conn:
            return conn.execute(
                "SELECT channel, contact_id, contact_label, canonical_label, "
                "whatsapp_profile_name, bot_enabled, handover_reason "
                "FROM dashboard_contacts ORDER BY bot_enabled, updated_at DESC, contact_id"
            ).fetchall()

    @staticmethod
    def _cancel_conversation_followup(conn, contact_id: str) -> None:
        conn.execute(
            "UPDATE dashboard_conversation_followups SET status = 'cancelled' "
            "WHERE contact_id = %s AND status IN ('waiting', 'pending', 'claimed')",
            (contact_id,),
        )

    def record_followup_patient_message(
        self, contact_id: str, message_id: str, patient_at: int | None
    ) -> None:
        contact_id = _validate("whatsapp", contact_id)
        if not message_id:
            raise ValueError("A message ID is required.")
        with psycopg.connect(self._database_url) as conn:
            conn.execute(
                "INSERT INTO dashboard_conversation_followups "
                "(contact_id, message_id, patient_at, status) VALUES (%s, %s, %s, 'waiting') "
                "ON CONFLICT (contact_id) DO UPDATE SET message_id = EXCLUDED.message_id, "
                "patient_at = EXCLUDED.patient_at, due_at = NULL, claimed_at = NULL, "
                "status = 'waiting' "
                "WHERE dashboard_conversation_followups.message_id <> EXCLUDED.message_id",
                (contact_id, message_id, patient_at),
            )

    def schedule_conversation_followup(self, contact_id: str, message_id: str, due_at: int) -> bool:
        contact_id = _validate("whatsapp", contact_id)
        with psycopg.connect(self._database_url) as conn:
            cursor = conn.execute(
                "UPDATE dashboard_conversation_followups f SET status = 'pending', due_at = %s "
                "WHERE f.contact_id = %s AND f.message_id = %s AND f.status = 'waiting' "
                "AND f.patient_at IS NOT NULL AND EXISTS ("
                "SELECT 1 FROM dashboard_contacts c CROSS JOIN dashboard_settings s "
                "WHERE c.channel = 'whatsapp' AND c.contact_id = f.contact_id "
                "AND c.bot_enabled AND s.bot_enabled) "
                "AND NOT EXISTS (SELECT 1 FROM dashboard_handover_events h "
                "WHERE h.contact_id = f.contact_id AND h.status IN ('pending', 'gap'))",
                (due_at, contact_id, message_id),
            )
            return cursor.rowcount > 0

    def claim_conversation_followup(self, now: int, window_seconds: int) -> tuple[str, str] | None:
        with psycopg.connect(self._database_url) as conn:
            conn.execute(
                "UPDATE dashboard_conversation_followups SET status = 'skipped' "
                "WHERE status = 'pending' AND patient_at <= %s", (now - window_seconds,),
            )
            stale = conn.execute(
                "UPDATE dashboard_conversation_followups SET status = 'failed' "
                "WHERE status = 'claimed' AND claimed_at < %s", (now - 300,),
            )
            if stale.rowcount:
                logger.error("Conversation follow-up abandoned after process interruption")
            row = conn.execute(
                "WITH next_followup AS ("
                "SELECT f.contact_id FROM dashboard_conversation_followups f "
                "JOIN dashboard_contacts c ON c.channel = 'whatsapp' AND c.contact_id = f.contact_id "
                "CROSS JOIN dashboard_settings s "
                "WHERE f.status = 'pending' AND f.due_at <= %s AND f.patient_at > %s "
                "AND f.patient_at <= %s AND c.bot_enabled AND s.bot_enabled "
                "AND NOT EXISTS (SELECT 1 FROM dashboard_handover_events h "
                "WHERE h.contact_id = f.contact_id AND h.status IN ('pending', 'gap')) "
                "ORDER BY f.due_at LIMIT 1 FOR UPDATE OF f SKIP LOCKED"
                ") UPDATE dashboard_conversation_followups f "
                "SET status = 'claimed', claimed_at = %s FROM next_followup n "
                "WHERE f.contact_id = n.contact_id RETURNING f.contact_id, f.message_id",
                (now, now - window_seconds, now, now),
            ).fetchone()
            return (row[0], row[1]) if row else None

    def conversation_followup_is_sendable(
        self, contact_id: str, message_id: str, now: int, window_seconds: int
    ) -> bool:
        contact_id = _validate("whatsapp", contact_id)
        with psycopg.connect(self._database_url) as conn:
            row = conn.execute(
                "SELECT 1 FROM dashboard_conversation_followups f "
                "JOIN dashboard_contacts c ON c.channel = 'whatsapp' AND c.contact_id = f.contact_id "
                "CROSS JOIN dashboard_settings s "
                "WHERE f.contact_id = %s AND f.message_id = %s AND f.status = 'claimed' "
                "AND f.patient_at > %s AND f.patient_at <= %s AND c.bot_enabled AND s.bot_enabled "
                "AND NOT EXISTS (SELECT 1 FROM dashboard_handover_events h "
                "WHERE h.contact_id = f.contact_id AND h.status IN ('pending', 'gap'))",
                (contact_id, message_id, now - window_seconds, now),
            ).fetchone()
            return bool(row)

    def finish_conversation_followup(self, contact_id: str, message_id: str, status: str) -> None:
        contact_id = _validate("whatsapp", contact_id)
        if status not in {"sent", "skipped", "failed"}:
            raise ValueError("Invalid follow-up status.")
        with psycopg.connect(self._database_url) as conn:
            conn.execute(
                "UPDATE dashboard_conversation_followups SET status = %s "
                "WHERE contact_id = %s AND message_id = %s AND status = 'claimed'",
                (status, contact_id, message_id),
            )


def _clean_label(label: str | None) -> str | None:
    cleaned = " ".join((label or "").split())
    if len(cleaned) > 200:
        raise ValueError("A canonical contact label cannot exceed 200 characters.")
    return cleaned or None
