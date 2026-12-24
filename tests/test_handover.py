from core.ai import extract_booking_intent
from core.handover import (
    HANDOVER_PAUSE_FAILURE_REPLY,
    HANDOVER_PLACEHOLDER,
    compose_handover_reply,
    handover_reason,
    is_consultation_booking_request,
)


def test_reply_keeps_answerable_part_then_placeholder():
    reply = compose_handover_reply("We are open Monday to Friday, 8 am to 6 pm.")
    assert reply.startswith("We are open Monday to Friday")
    assert reply.endswith(HANDOVER_PLACEHOLDER)


def test_reply_is_only_placeholder_when_nothing_answerable():
    assert compose_handover_reply("  ") == HANDOVER_PLACEHOLDER


def test_handover_reply_removes_separate_staff_promises():
    reply = compose_handover_reply(
        "The fee is SGD 300. Our administrative team will assist you with this booking."
    )
    assert reply == f"The fee is SGD 300.\n\n{HANDOVER_PLACEHOLDER}"


def test_handover_reply_deduplicates_an_existing_partial_notice():
    reply = compose_handover_reply(
        "Please share your feedback here.\n\n"
        "Thanks for your message. I've flagged this for our team to review. "
        "If there's anything else you'd like us to know, please feel free to send it here."
    )
    assert reply == f"Please share your feedback here.\n\n{HANDOVER_PLACEHOLDER}"


def test_handover_reply_deduplicates_full_notices_without_losing_other_answers():
    reply = compose_handover_reply(
        f"The fee is SGD 300. {HANDOVER_PLACEHOLDER}\n\n"
        f"The clinic is open on weekdays.\n\n{HANDOVER_PLACEHOLDER}"
    )
    assert reply == (
        "The fee is SGD 300.\n\nThe clinic is open on weekdays."
        f"\n\n{HANDOVER_PLACEHOLDER}"
    )


def test_handover_intent_is_split_from_visible_text():
    raw = 'We open at 8 am.\n{"intent": "handover", "reason": "clinical"}'
    intent, visible = extract_booking_intent(raw)
    assert intent == {"intent": "handover", "reason": "clinical"}
    assert visible == "We open at 8 am."
    assert handover_reason(intent) == "clinical"


def test_staff_assistance_promise_without_json_becomes_admin_handover():
    raw = "Our administrative team will assist you with this booking."
    intent, visible = extract_booking_intent(raw)

    assert intent == {"intent": "handover", "reason": "admin"}
    assert visible == raw


def test_unknown_reason_falls_back_to_admin():
    assert handover_reason({"intent": "handover", "reason": "other"}) == "admin"
    assert handover_reason({"intent": "handover"}) == "admin"


def test_named_consultation_request_is_not_a_request_to_speak_to_staff():
    assert is_consultation_booking_request(
        "We would like to consult Sarah and were wondering if you do house visits."
    )
    assert not is_consultation_booking_request("Can I speak to Sarah?")


import pytest


@pytest.mark.asyncio
async def test_lookup_lists_appointments_found_by_number(mocker):
    from core.main import _handle_appointment_lookup
    mocker.patch("core.main.HISTORY", mocker.MagicMock())
    mocker.patch("core.main._find_upcoming_events_by_phone", return_value=[
        {"summary": "Physio", "date": "Monday March 1, 2027", "time": "10:00",
         "location": "Clinic", "consultant": "Sarah"}])
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    await _handle_appointment_lookup("6591234567")
    assert send.call_args.args[1] == (
        "Your next appointment is Physio: Monday March 1, 2027 at 10:00 with Sarah at Clinic.")


@pytest.mark.asyncio
async def test_lookup_with_no_match_hands_over_to_staff(mocker):
    from core.main import _handle_appointment_lookup
    mocker.patch("core.main.HISTORY", mocker.MagicMock())
    mocker.patch("core.main._find_upcoming_events_by_phone", return_value=[])
    pause = mocker.patch("core.main._pause_for_handover", new_callable=mocker.AsyncMock)
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    await _handle_appointment_lookup("6591234567")
    assert HANDOVER_PLACEHOLDER in send.call_args.args[1]
    pause.assert_awaited_once_with("whatsapp", "6591234567", "admin")


@pytest.mark.asyncio
async def test_past_lookup_with_no_match_hands_over_to_staff(mocker):
    from core.main import _handle_past_appointment_lookup

    mocker.patch("core.main.HISTORY", mocker.MagicMock())
    mocker.patch("core.main._find_past_events_by_phone", return_value=[])
    pause = mocker.patch("core.main._pause_for_handover", new_callable=mocker.AsyncMock)
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)

    await _handle_past_appointment_lookup("6591234567")

    assert "last six months" in send.call_args.args[1]
    assert HANDOVER_PLACEHOLDER in send.call_args.args[1]
    pause.assert_awaited_once_with("whatsapp", "6591234567", "admin")


@pytest.mark.asyncio
async def test_month_lookup_reports_zero_matches_without_handover(mocker):
    from core.main import _handle_month_appointment_lookup

    mocker.patch("core.main.CONFIG", {"client": {"timezone": "Asia/Singapore"}})
    mocker.patch("core.main.HISTORY", mocker.MagicMock())
    mocker.patch("core.main._find_month_lookup_events_by_phone", return_value=[])
    pause = mocker.patch("core.main._pause_for_handover", new_callable=mocker.AsyncMock)
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)

    await _handle_month_appointment_lookup("6591234567", 11, 2026, "past")

    assert send.call_args.args[1] == (
        "I found no past appointments in November 2026 within the previous six months."
    )
    pause.assert_not_awaited()


@pytest.mark.asyncio
async def test_handover_pause_failure_does_not_claim_staff_follow_up(mocker):
    from core.main import _send_whatsapp_handover

    mocker.patch("core.main._pause_for_handover", new_callable=mocker.AsyncMock, return_value=False)
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    mocker.patch("core.main.HISTORY.add")

    await _send_whatsapp_handover(
        "6591234567",
        "admin",
        "Our administrative team will assist you with this booking.",
        append_handover_notice=True,
    )

    assert send.call_args.args[1] == HANDOVER_PAUSE_FAILURE_REPLY


@pytest.mark.asyncio
async def test_whatsapp_handover_sends_only_one_existing_notice(mocker):
    from core.main import _process_message

    history = mocker.MagicMock()
    history.get.return_value = []
    mocker.patch("core.main.HISTORY", history)
    mocker.patch("core.main.CONFIG", {"modules": {"booking": False}})
    mocker.patch(
        "core.main._handle_whatsapp_attendance_confirmation",
        new_callable=mocker.AsyncMock,
        return_value=False,
    )
    mocker.patch(
        "core.main.get_ai_response",
        return_value=(
            "Please share your feedback here.\n\n"
            "Thanks for your message. I've flagged this for our team to review. "
            "If there's anything else you'd like us to know, please feel free to send it here.\n"
            '{"intent": "handover", "reason": "admin"}'
        ),
    )
    pause = mocker.patch(
        "core.main._pause_for_handover", new_callable=mocker.AsyncMock, return_value=True
    )
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)

    await _process_message("6591234567", "I have feedback about the system")

    pause.assert_awaited_once_with("whatsapp", "6591234567", "admin")
    send.assert_awaited_once_with(
        "6591234567", f"Please share your feedback here.\n\n{HANDOVER_PLACEHOLDER}"
    )


def test_routine_booking_assist_sentence_is_not_a_handover():
    from core.handover import has_admin_handover_promise

    text = ("Please share your details. Our administrative team can assist you "
            "with your appointment request. Once I have these details, I'll show a summary.")
    assert not has_admin_handover_promise(text)
    assert has_admin_handover_promise("Our administrative team will review your request.")
