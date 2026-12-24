import json
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytz

from core import cancel_batch

PHONE = "6591234567"
TZ = "Asia/Singapore"


@pytest.mark.parametrize("text,count,expected", [
    ("both appointments.", 2, [1, 2]),
    ("Both please", 2, [1, 2]),
    ("all", 3, [1, 2, 3]),
    ("1 and 3", 3, [1, 3]),
    ("the first and second", 3, [1, 2]),
    ("2", 3, [2]),
    ("5", 2, None),
    ("cancel the 19 January one", 2, None),
    ("the one at 3pm", 2, None),
    ("hello", 2, None),
])
def test_parse_selection(text, count, expected):
    assert cancel_batch.parse_selection(text, count) == expected


def _event(index, hours_away):
    start = datetime.now(pytz.timezone(TZ)) + timedelta(hours=hours_away)
    return {
        "id": f"event-{index}", "summary": "Follow-up intervention - YK Wong (TY Wong)",
        "date": start.strftime("%A %B %d, %Y"), "time": start.strftime("%H:%M"),
        "location": "", "start_datetime": start.isoformat(), "calendar_id": f"cal-{index}",
    }


@pytest.fixture
def chat(monkeypatch, mocker):
    from core import main
    from core.history import InMemoryHistory

    config = json.loads(json.dumps(main.CONFIG))
    config.setdefault("client", {})["timezone"] = TZ
    monkeypatch.setattr(main, "CONFIG", config)
    monkeypatch.setattr(main, "KNOWLEDGE", "")
    monkeypatch.setattr(main, "HISTORY", InMemoryHistory())
    monkeypatch.setattr(main, "_get_pending_payment_redis", lambda: None)
    monkeypatch.setattr(main, "_pending_cancellations", {})
    monkeypatch.setattr(main, "_pending_modifications", {})
    monkeypatch.setattr(main, "_dashboard_store", None)
    monkeypatch.setattr(main, "_find_past_events_by_phone", lambda phone: [])
    monkeypatch.setattr(main, "_get_calendar_clients", lambda: [object()])
    calendar = MagicMock()
    monkeypatch.setattr(main, "_get_calendar_client", lambda *a, **k: calendar)
    send = mocker.patch.object(main.WA, "send_text", new_callable=AsyncMock)
    ai = mocker.patch.object(main, "get_ai_response")
    return type("Chat", (), {"main": main, "send": send, "ai": ai, "calendar": calendar,
                              "set_events": staticmethod(lambda events: monkeypatch.setattr(
                                  main, "_find_upcoming_events_by_phone", lambda phone: events))})


def texts(chat):
    return [call.args[1] for call in chat.send.await_args_list]


@pytest.mark.asyncio
async def test_cancelling_both_asks_once_then_cancels_both(chat):
    chat.set_events([_event(1, 100), _event(2, 200)])
    # The AI picks appointment 1 for "both": the app must not act on that.
    chat.ai.side_effect = [
        'Sure. {"intent": "cancellation_request"}',
        '{"intent": "cancellation_confirmed", "event_index": 1}',
    ]
    await chat.main._process_message(PHONE, "can i cancel both?")
    assert "Reply with a number, several numbers such as 1 and 2, or \"all\"" in texts(chat)[-1]
    assert " at \n" not in texts(chat)[-1] and "at  " not in texts(chat)[-1]

    await chat.main._process_message(PHONE, "both appointments.")
    asked = texts(chat)[-1]
    assert "cancel these 2 appointments" in asked and "Reply YES to cancel all 2" in asked
    assert "100% cancellation charge" not in asked
    chat.calendar.delete_event.assert_not_called()
    assert chat.ai.call_count == 1

    await chat.main._process_message(PHONE, "YES")
    assert [c.args[0] for c in chat.calendar.delete_event.call_args_list] == ["event-1", "event-2"]
    assert texts(chat)[-1].startswith("Cancelled:")
    assert chat.main._get_pending_cancellation(PHONE) is None


@pytest.mark.asyncio
async def test_late_appointment_gets_the_fee_warning(chat):
    chat.set_events([_event(1, 10), _event(2, 200)])
    chat.ai.side_effect = ['{"intent": "cancellation_request"}']
    await chat.main._process_message(PHONE, "cancel everything")
    await chat.main._process_message(PHONE, "all")
    asked = texts(chat)[-1]
    assert "(within 36 hours)" in asked and asked.count("(within 36 hours)") == 1
    assert "100% cancellation charge unless you have a valid medical certificate" in asked


@pytest.mark.asyncio
async def test_no_keeps_everything(chat):
    chat.set_events([_event(1, 100), _event(2, 200)])
    chat.ai.side_effect = ['{"intent": "cancellation_request"}']
    await chat.main._process_message(PHONE, "cancel both")
    await chat.main._process_message(PHONE, "both")
    await chat.main._process_message(PHONE, "NO")
    chat.calendar.delete_event.assert_not_called()
    assert "Nothing has been cancelled" in texts(chat)[-1]


@pytest.mark.asyncio
async def test_failures_are_reported_and_the_rest_still_cancelled(chat):
    chat.set_events([_event(1, 100), _event(2, 200)])
    chat.calendar.delete_event.side_effect = [RuntimeError("boom"), None]
    chat.ai.side_effect = ['{"intent": "cancellation_request"}']
    await chat.main._process_message(PHONE, "cancel both")
    await chat.main._process_message(PHONE, "both")
    await chat.main._process_message(PHONE, "YES")
    done = texts(chat)[-1]
    assert chat.calendar.delete_event.call_count == 2
    assert "Cancelled:" in done and "still booked" in done


@pytest.mark.asyncio
async def test_a_subset_of_three(chat):
    chat.set_events([_event(1, 100), _event(2, 200), _event(3, 300)])
    chat.ai.side_effect = ['{"intent": "cancellation_request"}']
    await chat.main._process_message(PHONE, "cancel some")
    await chat.main._process_message(PHONE, "1 and 3")
    await chat.main._process_message(PHONE, "YES")
    assert [c.args[0] for c in chat.calendar.delete_event.call_args_list] == ["event-1", "event-3"]


@pytest.mark.asyncio
async def test_unclear_choice_asks_again_instead_of_cancelling_the_first(chat):
    chat.set_events([_event(1, 100), _event(2, 200)])
    chat.ai.side_effect = [
        '{"intent": "cancellation_request"}',
        '{"intent": "cancellation_confirmed"}',
    ]
    await chat.main._process_message(PHONE, "cancel one")
    await chat.main._process_message(PHONE, "the later one")
    chat.calendar.delete_event.assert_not_called()
    assert "Which appointment would you like to cancel?" in texts(chat)[-1]


@pytest.mark.asyncio
async def test_single_choice_still_cancels_just_that_one(chat):
    chat.set_events([_event(1, 100), _event(2, 200)])
    chat.ai.side_effect = [
        '{"intent": "cancellation_request"}',
        '{"intent": "cancellation_confirmed", "event_index": 2}',
    ]
    await chat.main._process_message(PHONE, "cancel one")
    await chat.main._process_message(PHONE, "2")
    chat.calendar.delete_event.assert_called_once_with("event-2")


@pytest.mark.asyncio
async def test_telegram_cancelling_both_asks_once_then_cancels_both(monkeypatch):
    from core import telegram
    from core.history import InMemoryHistory

    events = [_event(1, 10), _event(2, 200)]
    monkeypatch.setattr(telegram, "_pending_cancellations", {})
    monkeypatch.setattr(telegram, "_find_telegram_events", lambda config, chat_id: events)
    calendar = MagicMock()
    monkeypatch.setattr(telegram, "_calendar_client_for_event", lambda config, event: calendar)
    ai = MagicMock(side_effect=[
        'Sure. {"intent": "cancellation_request"}',
        '{"intent": "cancellation_confirmed", "event_index": 1}',
    ])
    monkeypatch.setattr(telegram, "get_ai_response", ai)
    reply = AsyncMock()
    monkeypatch.setattr(telegram, "_reply_to_message", reply)
    history = InMemoryHistory()
    update = {"message": {"from": {"id": 123}, "chat": {"id": 123, "type": "private"}}}
    config = {"modules": {"booking": True}, "client": {"timezone": TZ}}

    async def send(text):
        update["message"]["text"] = text
        await telegram._handle_update(
            update, client=None, token="", allowed_user_ids={123}, history=history,
            config=config, knowledge="",
        )

    await send("can i cancel both?")
    assert "or \"all\"" in reply.await_args.args[3]
    await send("both appointments.")
    asked = reply.await_args.args[3]
    assert "cancel these 2 appointments" in asked and "(within 36 hours)" in asked
    calendar.delete_event.assert_not_called()
    assert ai.call_count == 1
    await send("YES")
    assert [c.args[0] for c in calendar.delete_event.call_args_list] == ["event-1", "event-2"]
    assert reply.await_args.args[3].startswith("Cancelled:")


@pytest.mark.parametrize("reply,expected", [
    ("Please confirm that you want to cancel both appointments:\n1. Initial evaluation", True),
    ("Thank you. I'm processing the cancellation of both appointments now. I'll confirm once the system has updated them.", True),
    ("Your appointments have been cancelled.", True),
    ("You can cancel up to 36 hours before at no charge.", False),
    ("Our cancellation policy: cancel more than 36 hours ahead.", False),
])
def test_claims_cancellation(reply, expected):
    assert cancel_batch.claims_cancellation(reply) is expected


@pytest.mark.parametrize("text,yes,no", [
    ("YES", True, False), ("yes confirm", True, False), ("Yes, please", True, False),
    ("confirm", True, False), ("no", False, True), ("yes cancel them", True, False),
    ("yes but only the first", False, False), ("what about the fee", False, False),
])
def test_cancel_yes_no(text, yes, no):
    assert cancel_batch.is_cancel_yes(text) is yes
    assert cancel_batch.is_cancel_no(text) is no


@pytest.mark.asyncio
async def test_ai_describing_a_cancellation_never_replaces_the_real_flow(chat):
    # The screenshot: the AI wrote the confirmation itself and then promised to process it.
    chat.set_events([_event(1, 100), _event(2, 200)])
    chat.ai.side_effect = [
        "Please confirm that you want to cancel both appointments:\n1. Initial evaluation\n2. Follow-up",
        "Thank you. I'm processing the cancellation of both appointments now. I'll confirm once the system has updated them.",
    ]
    await chat.main._process_message(PHONE, "cancel both")
    listed = texts(chat)[-1]
    assert "I found these appointments" in listed and "or \"all\"" in listed
    await chat.main._process_message(PHONE, "both")
    assert "cancel these 2 appointments" in texts(chat)[-1]
    chat.calendar.delete_event.assert_not_called()
    await chat.main._process_message(PHONE, "yes confirm")
    assert [c.args[0] for c in chat.calendar.delete_event.call_args_list] == ["event-1", "event-2"]
    assert texts(chat)[-1].startswith("Cancelled:")
    assert chat.ai.call_count == 1


@pytest.mark.asyncio
async def test_a_false_promise_is_replaced_even_with_nothing_pending(chat):
    chat.set_events([_event(1, 100), _event(2, 200)])
    chat.ai.side_effect = ["Thank you. I'm processing the cancellation now."]
    await chat.main._process_message(PHONE, "yes confirm")
    assert "processing" not in texts(chat)[-1]
    assert "I found these appointments" in texts(chat)[-1]
