import os
import uuid
from unittest.mock import AsyncMock, MagicMock

import psycopg
import pytest

from core.dashboard_store import DashboardStore
from core.followups import (
    FOLLOWUP_DELAY_SECONDS,
    FOLLOWUP_TEXT,
    REPLY_WINDOW_SECONDS,
    WINDOW_MARGIN_SECONDS,
    is_general_enquiry,
    patient_message_timestamp,
    send_due_followups,
)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("What services do you provide?", True),
        ("How much does physiotherapy cost?", True),
        ("Can you confirm your prices?", True),
        ("Fees", True),
        ("Please tell me more about your clinic", True),
        ("I want to book an appointment", False),
        ("Please reschedule my appointment", False),
        ("YES", False),
        ("Confirm attendance for my appointment", False),
        ("Thanks for the information about your services", False),
        ("Stop messaging me about your services", False),
    ],
)
def test_general_enquiry_rules(text, expected):
    assert is_general_enquiry(text) is expected


def test_provider_timestamp_must_be_present_and_not_in_future():
    assert patient_message_timestamp("1000", now=1000) == 1000
    assert patient_message_timestamp("1001", now=1000) is None
    assert patient_message_timestamp(None, now=1000) is None
    assert patient_message_timestamp("invalid", now=1000) is None


@pytest.mark.asyncio
async def test_due_followup_sends_once_and_saves_outgoing_message(mocker, monkeypatch):
    monkeypatch.setattr("core.followups.time.time", lambda: 100000)
    store = MagicMock()
    store.claim_conversation_followup.side_effect = [("6591234567", "inbound-1"), None]
    store.conversation_followup_is_sendable.return_value = True
    whatsapp = MagicMock()
    whatsapp.send_text = AsyncMock()
    history = MagicMock()

    await send_due_followups(store, whatsapp, history, lambda: [object()], lambda phone: [])

    whatsapp.send_text.assert_awaited_once_with("6591234567", FOLLOWUP_TEXT)
    history.add.assert_called_once_with(
        "6591234567", "assistant", FOLLOWUP_TEXT, message_id="followup:inbound-1"
    )
    store.conversation_followup_is_sendable.assert_called_once_with(
        "6591234567", "inbound-1", 100000, REPLY_WINDOW_SECONDS - WINDOW_MARGIN_SECONDS
    )
    store.finish_conversation_followup.assert_called_once_with(
        "6591234567", "inbound-1", "sent"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["appointment", "cancelled", "calendar_unavailable"])
async def test_due_followup_is_not_sent_when_conditions_change(reason):
    store = MagicMock()
    store.claim_conversation_followup.side_effect = [("6591234567", "inbound-1"), None]
    store.conversation_followup_is_sendable.return_value = reason != "cancelled"
    whatsapp = MagicMock()
    whatsapp.send_text = AsyncMock()
    calendars = [] if reason == "calendar_unavailable" else [object()]
    events = [{"id": "appointment"}] if reason == "appointment" else []

    await send_due_followups(store, whatsapp, MagicMock(), lambda: calendars, lambda phone: events)

    whatsapp.send_text.assert_not_awaited()
    status = "failed" if reason == "calendar_unavailable" else "skipped"
    store.finish_conversation_followup.assert_called_once_with("6591234567", "inbound-1", status)


@pytest.mark.asyncio
async def test_failed_followup_send_is_not_retried_automatically():
    store = MagicMock()
    store.claim_conversation_followup.side_effect = [("6591234567", "inbound-1"), None]
    store.conversation_followup_is_sendable.return_value = True
    whatsapp = MagicMock()
    whatsapp.send_text = AsyncMock(side_effect=RuntimeError("unavailable"))
    history = MagicMock()

    await send_due_followups(store, whatsapp, history, lambda: [object()], lambda phone: [])

    store.finish_conversation_followup.assert_called_once_with("6591234567", "inbound-1", "failed")
    history.add.assert_not_called()


@pytest.mark.asyncio
async def test_general_enquiry_schedule_is_eight_hours_after_reply(mocker, monkeypatch):
    from core import main

    store = MagicMock()
    monkeypatch.setattr(main, "_dashboard_store", store)
    monkeypatch.setattr(main, "CONFIG", {"modules": {"conversation_followups": True}})
    monkeypatch.setattr(main, "HISTORY", MagicMock(get=MagicMock(return_value=[
        {"role": "assistant", "content": "We offer physiotherapy."},
    ])))
    monkeypatch.setattr(main, "_get_calendar_clients", lambda: [object()])
    monkeypatch.setattr(main, "_find_upcoming_events_by_phone", lambda phone: [])
    monkeypatch.setattr("core.main.time.time", lambda: 100000)

    await main._schedule_general_enquiry_followup(
        "6591234567", "inbound-1", "What services do you offer?", 99999
    )

    store.schedule_conversation_followup.assert_called_once_with(
        "6591234567", "inbound-1", 100000 + FOLLOWUP_DELAY_SECONDS
    )


@pytest.mark.asyncio
async def test_existing_appointment_or_no_calendar_prevents_schedule(mocker, monkeypatch):
    from core import main

    store = MagicMock()
    monkeypatch.setattr(main, "_dashboard_store", store)
    monkeypatch.setattr(main, "CONFIG", {"modules": {"conversation_followups": True}})
    monkeypatch.setattr(main, "HISTORY", MagicMock(get=MagicMock(return_value=[
        {"role": "assistant", "content": "We offer physiotherapy."},
    ])))
    monkeypatch.setattr(main, "_get_calendar_clients", lambda: [object()])
    monkeypatch.setattr(main, "_find_upcoming_events_by_phone", lambda phone: [{"id": "booked"}])
    await main._schedule_general_enquiry_followup(
        "6591234567", "inbound-1", "What services do you offer?", 99999
    )
    monkeypatch.setattr(main, "_get_calendar_clients", lambda: [])
    await main._schedule_general_enquiry_followup(
        "6591234567", "inbound-1", "What services do you offer?", 99999
    )
    await main._schedule_general_enquiry_followup(
        "6591234567", "inbound-1", "What services do you offer?", None
    )
    store.schedule_conversation_followup.assert_not_called()


def test_followup_record_and_schedule_keep_only_metadata(mocker):
    conn = mocker.patch("core.dashboard_store.psycopg.connect").return_value.__enter__.return_value
    conn.execute.return_value.rowcount = 1
    store = DashboardStore("postgresql://unused")

    store.record_followup_patient_message("6591234567", "message-id", 1000)
    assert store.schedule_conversation_followup("6591234567", "message-id", 29800)
    insert_sql, insert_params = conn.execute.call_args_list[0].args
    schedule_sql = conn.execute.call_args_list[1].args[0]
    assert insert_params == ("6591234567", "message-id", 1000)
    assert "patient_at IS NOT NULL" in schedule_sql
    assert "message_id <> EXCLUDED.message_id" in insert_sql


def test_switching_off_or_staff_handover_cancels_pending_followups(mocker):
    conn = mocker.patch("core.dashboard_store.psycopg.connect").return_value.__enter__.return_value
    conn.execute.return_value.rowcount = 1
    store = DashboardStore("postgresql://unused")

    store.set_global_enabled(False)
    assert "dashboard_conversation_followups" in conn.execute.call_args_list[1].args[0]
    conn.reset_mock()
    store.set_contact_enabled("whatsapp", "6591234567", False)
    assert "dashboard_conversation_followups" in conn.execute.call_args_list[1].args[0]
    conn.reset_mock()
    store.pause_for_handover("whatsapp", "6591234567", "admin")
    assert "dashboard_conversation_followups" in conn.execute.call_args_list[1].args[0]


def test_claim_uses_patient_time_for_window_and_locks_each_due_item(mocker):
    conn = mocker.patch("core.dashboard_store.psycopg.connect").return_value.__enter__.return_value
    conn.execute.side_effect = [
        mocker.Mock(),
        mocker.Mock(rowcount=0),
        mocker.Mock(fetchone=mocker.Mock(return_value=("6591234567", "message-id"))),
    ]
    now = 100000
    window = REPLY_WINDOW_SECONDS - WINDOW_MARGIN_SECONDS
    assert DashboardStore("postgresql://unused").claim_conversation_followup(now, window) == (
        "6591234567", "message-id"
    )
    statement, params = conn.execute.call_args_list[2].args
    assert "f.patient_at > %s" in statement
    assert "FOR UPDATE OF f SKIP LOCKED" in statement
    assert params == (now, now - window, now, now)


class FakeFollowupStore:
    def __init__(self):
        self.message_id = None
        self.patient_at = None
        self.due_at = None
        self.status = None
        self.enabled = True

    def handover_event_exists(self, phone, message_id):
        return False

    def register_contact(self, channel, phone, label):
        return self.enabled

    def record_followup_patient_message(self, phone, message_id, patient_at):
        if self.message_id != message_id:
            self.message_id, self.patient_at = message_id, patient_at
            self.status = "waiting"

    def schedule_conversation_followup(self, phone, message_id, due_at):
        if self.message_id == message_id and self.patient_at is not None and self.enabled:
            self.due_at, self.status = due_at, "pending"
            return True
        return False

    def claim_conversation_followup(self, now, window):
        if self.status == "pending" and self.patient_at <= now - window:
            self.status = "skipped"
        if self.status == "pending" and self.due_at <= now and self.enabled:
            self.status = "claimed"
            return "6591234567", self.message_id
        return None

    def conversation_followup_is_sendable(self, phone, message_id, now, window):
        return (
            self.status == "claimed" and self.message_id == message_id and self.enabled
            and now - window < self.patient_at <= now
        )

    def finish_conversation_followup(self, phone, message_id, status):
        if self.message_id == message_id and self.status == "claimed":
            self.status = status


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["sent", "patient_replied", "expired"])
async def test_whatsapp_followup_lifecycle(outcome, mocker, monkeypatch):
    from core import main

    now = [1800000000]
    monkeypatch.setattr("core.main.time.time", lambda: now[0])
    store = FakeFollowupStore()
    monkeypatch.setattr(main, "_dashboard_store", store)
    monkeypatch.setattr(main, "CONFIG", {"modules": {"conversation_followups": True}})
    monkeypatch.setattr(main, "_get_calendar_clients", lambda: [object()])
    monkeypatch.setattr(main, "_find_upcoming_events_by_phone", lambda phone: [])
    history = MagicMock()
    history.get.return_value = [{"role": "assistant", "content": "We offer physiotherapy."}]
    monkeypatch.setattr(main, "HISTORY", history)
    monkeypatch.setattr(main, "_process_message", AsyncMock())
    whatsapp = MagicMock()
    whatsapp.send_text = AsyncMock()
    monkeypatch.setattr(main, "WA", whatsapp)
    message = {
        "id": "enquiry-1", "from": "6591234567", "type": "text",
        "timestamp": str(now[0]), "text": {"body": "What services do you offer?"},
    }

    await main._receive_whatsapp_message({}, message)
    assert store.status == "pending"
    assert store.due_at == now[0] + FOLLOWUP_DELAY_SECONDS
    now[0] += FOLLOWUP_DELAY_SECONDS - 1
    await send_due_followups(store, whatsapp, history, lambda: [object()], lambda phone: [])
    whatsapp.send_text.assert_not_awaited()
    if outcome == "patient_replied":
        await main._receive_whatsapp_message({}, {
            **message, "id": "reply-2", "timestamp": str(now[0]),
            "text": {"body": "Thank you."},
        })
    if outcome == "expired":
        now[0] = 1800000000 + REPLY_WINDOW_SECONDS
    else:
        now[0] += 1
    await send_due_followups(store, whatsapp, history, lambda: [object()], lambda phone: [])
    await send_due_followups(store, whatsapp, history, lambda: [object()], lambda phone: [])
    assert whatsapp.send_text.await_count == (1 if outcome == "sent" else 0)


@pytest.mark.skipif(
    not os.environ.get("DASHBOARD_TEST_DATABASE_URL"),
    reason="Set DASHBOARD_TEST_DATABASE_URL to a dedicated test database.",
)
def test_postgresql_followup_claim_and_patient_cancellation():
    url = os.environ["DASHBOARD_TEST_DATABASE_URL"]
    store = DashboardStore(url)
    phone = "65" + str(uuid.uuid4().int % 10**13).zfill(13)
    message_id = "test-" + uuid.uuid4().hex
    store.initialize()
    old_global = store.get_global_enabled()
    try:
        store.set_global_enabled(True)
        store.register_contact("whatsapp", phone)
        store.set_contact_enabled("whatsapp", phone, True)
        store.record_followup_patient_message(phone, message_id, 100000)
        assert store.schedule_conversation_followup(phone, message_id, 128800)
        assert store.claim_conversation_followup(128799, 86100) is None
        assert store.claim_conversation_followup(128800, 86100) == (phone, message_id)
        assert store.conversation_followup_is_sendable(phone, message_id, 128800, 86100)
        store.record_followup_patient_message(phone, message_id + "-reply", 128801)
        assert not store.conversation_followup_is_sendable(phone, message_id, 128801, 86100)
    finally:
        store.set_global_enabled(old_global)
        with psycopg.connect(url) as conn:
            conn.execute("DELETE FROM dashboard_conversation_followups WHERE contact_id = %s", (phone,))
            conn.execute("DELETE FROM dashboard_contacts WHERE channel = 'whatsapp' AND contact_id = %s", (phone,))
