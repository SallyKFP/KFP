import pytest
from datetime import datetime, time, timedelta
from unittest.mock import AsyncMock, MagicMock
import pytz
from config.loader import load_config
from reminders.scheduler import (
    extract_patient_name,
    extract_telegram_chat_id_from_description,
    extract_phone_from_description,
    format_cancellation_deadline,
    format_reminder_message,
    format_reminder_template_parameters,
    reminder_confirmation_deadline_passed,
    send_reminders,
    send_telegram_reminders,
)


def make_mock_event(summary, description, start_datetime, location="456 Oak Avenue, Springfield"):
    return {
        "id": "event-1",
        "summary": summary,
        "description": description,
        "location": location,
        "start": {"dateTime": start_datetime},
    }


def appointment_two_days_ahead(timezone_name):
    timezone = pytz.timezone(timezone_name)
    date = datetime.now(timezone).date() + timedelta(days=2)
    return timezone.localize(datetime.combine(date, time(17))).isoformat()


def test_configured_reminder_includes_rescheduling_policy():
    template = load_config()["reminders"]["message_template"]
    assert "more than 36 hours before the appointment" in template
    assert "valid medical certificate (MC)" in template
    assert "cancel and make a new booking from scratch" in template
    assert "all booking details again" in template


@pytest.mark.asyncio
async def test_failed_whatsapp_send_does_not_mark_reminder_sent():
    config = {
        "client": {"timezone": "Asia/Singapore"},
        "booking": {"calendar_id": "test@calendar"},
        "reminders": {
            "message_template": "Reminder for {patient}",
            "whatsapp_template": {"name": "appointment_reminder", "language_code": "en"},
        },
    }
    start = appointment_two_days_ahead("Asia/Singapore")
    service = MagicMock()
    service.events().list().execute.return_value = {"items": [
        make_mock_event("Consultation - Jane", "Phone: 6591234567", start)
    ]}
    wa = MagicMock()
    wa.send_template = AsyncMock(side_effect=RuntimeError("send failed"))
    with pytest.raises(RuntimeError, match="send failed"):
        await send_reminders(config, service, wa)
    service.events().patch.assert_not_called()


@pytest.mark.asyncio
async def test_daily_scheduler_logs_failure_and_runs_again(monkeypatch, caplog):
    import asyncio
    import reminders.scheduler as scheduler

    sleep = AsyncMock(side_effect=[None, None, asyncio.CancelledError()])
    monkeypatch.setattr(scheduler.asyncio, "sleep", sleep)
    send = AsyncMock(side_effect=[RuntimeError("test failure"), 1])
    with pytest.raises(asyncio.CancelledError):
        await scheduler.run_daily_reminders("Asia/Singapore", "Telegram", send)
    assert send.await_count == 2
    assert "Scheduled reminder run failed" in caplog.text


def test_extract_phone_from_description():
    desc = "Service: Dental Cleaning\nPrice: $150\nPhone: 5491112345678\nPolicy: 24 hours"
    assert extract_phone_from_description(desc) == "5491112345678"
    assert extract_phone_from_description("WhatsApp: +6591234567") == "+6591234567"


def test_extract_phone_missing():
    assert extract_phone_from_description("No phone here") is None


def test_extract_telegram_chat_id_from_description():
    assert extract_telegram_chat_id_from_description(
        "Service: Consultation\nTelegram Chat ID: 12345"
    ) == 12345
    assert extract_telegram_chat_id_from_description("No Telegram chat") is None


def test_extract_patient_name_from_calendar_description():
    event = make_mock_event(
        "Initial evaluation - Patient: Yew Mei Green | Parent: Vanda Tan",
        "Service: Initial evaluation\nPatient: Yew Mei Green\nParent/guardian: Vanda Tan",
        "2026-11-10T09:00:00+08:00",
    )

    assert extract_patient_name(event) == "Yew Mei Green"


def test_format_reminder_message():
    template = (
        "Good day,\n\n{patient} has an appointment with {consultant} on:\n\n"
        "{date}, {time}\n\nPlease reply YES."
    )
    event = make_mock_event(
        "Initial evaluation - Patient: Yew Mei Green | Parent: Vanda Tan",
        "Phone: 5491112345678\nPatient: Yew Mei Green",
        "2026-11-10T09:00:00+08:00",
    )
    msg = format_reminder_message(template, event, "Consultant Sarah")
    assert msg == (
        "Good day,\n\nYew Mei Green has an appointment with Consultant Sarah on:\n\n"
        "Tuesday, 10 November 2026, 09:00\n\nPlease reply YES.\n\n"
        "To confirm attendance, reply YES only, without punctuation or other words. "
        "Other replies will not confirm attendance."
    )


def test_second_reminder_message_keeps_yes_instruction_and_adds_cutoff():
    template = "Reminder for {patient} on {date} at {time}."
    event = make_mock_event(
        "Consultation - Jane",
        "Patient: Jane",
        "2026-11-10T09:00:00+08:00",
    )
    deadline = pytz.timezone("Asia/Singapore").localize(
        datetime(2026, 11, 8, 21, 0)
    )

    message = format_reminder_message(
        template,
        event,
        additional_message=(
            f"If we don't receive your YES by {format_cancellation_deadline(deadline)}, "
            "this appointment will be treated as cancelled. No cancellation fee will be charged."
        ),
    )

    assert "reply YES only" in message
    assert "Sunday, 08 November 2026 at 21:00" in message
    assert "treated as cancelled" in message


def test_confirmation_deadline_uses_exact_36_hour_cutoff():
    start = pytz.timezone("Asia/Singapore").localize(
        datetime(2026, 11, 10, 9, 0)
    )
    event = {
        "start_datetime": start.isoformat(),
        "reminder_sent_for": start.date().isoformat(),
        "reminder_sent_at": (start - timedelta(days=2)).isoformat(),
    }

    assert not reminder_confirmation_deadline_passed(
        event,
        "Asia/Singapore",
        now=start - timedelta(hours=36, seconds=1),
    )
    assert reminder_confirmation_deadline_passed(
        event,
        "Asia/Singapore",
        now=start - timedelta(hours=36),
    )


def test_reminder_confirmation_uses_clinic_date_for_utc_event():
    from reminders.scheduler import reminder_awaiting_confirmation

    event = {
        "start_datetime": "2027-01-02T18:00:00+00:00",
        "reminder_sent_for": "2027-01-03",
        "attendance_confirmed_for": None,
    }

    assert reminder_awaiting_confirmation(event, "Asia/Singapore")
    assert not reminder_awaiting_confirmation(
        {**event, "attendance_confirmed_for": "2027-01-03"}, "Asia/Singapore"
    )
    assert not reminder_awaiting_confirmation(
        {**event, "reminder_sent_for": "2027-01-02"}, "Asia/Singapore"
    )


def test_initial_reminder_is_skipped_when_second_would_miss_cutoff():
    import reminders.scheduler as scheduler

    soon = datetime.now(pytz.UTC) + timedelta(hours=38)
    event = make_mock_event(
        "Consultation - Jane",
        "Patient: Jane",
        soon.isoformat(),
    )
    later = make_mock_event(
        "Consultation - Jane",
        "Patient: Jane",
        (datetime.now(pytz.UTC) + timedelta(hours=40)).isoformat(),
    )

    assert not scheduler._initial_reminder_is_timely(event, "UTC")
    assert scheduler._initial_reminder_is_timely(later, "UTC")


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["whatsapp", "telegram"])
@pytest.mark.parametrize("hours_until_start", [50, 55])
async def test_followup_is_39_hours_before_appointment_and_cancellation_is_at_36(
    monkeypatch, channel, hours_until_start
):
    import reminders.scheduler as scheduler

    current = [datetime(2027, 3, 10, 0, 0, tzinfo=pytz.UTC)]
    start = (current[0] + timedelta(hours=hours_until_start)).astimezone(
        pytz.timezone("Asia/Singapore")
    )

    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return current[0].astimezone(tz) if tz else current[0].replace(tzinfo=None)

    async def advance(seconds):
        current[0] += timedelta(seconds=seconds)

    monkeypatch.setattr(scheduler, "datetime", FrozenDateTime)
    monkeypatch.setattr(scheduler.asyncio, "sleep", advance)
    event = make_mock_event(
        "Consultation - Jane",
        "Patient: Jane\nPhone: 6591234567\nTelegram Chat ID: 12345",
        start.isoformat(),
    )
    event["extendedProperties"] = {"private": {
        f"{channel}_reminder_sent_for": start.date().isoformat(),
        f"{channel}_reminder_sent_at": (current[0] - timedelta(hours=10)).isoformat(),
        f"{channel}_reminder_start_at": start.isoformat(),
    }}
    service = MagicMock()
    service.events().get().execute.return_value = event
    sent = []

    async def second(_event, _consultant, deadline):
        sent.append(("followup", current[0], deadline))

    async def cancellation(_event, _consultant, deadline):
        sent.append(("cancellation", current[0], deadline))

    await scheduler._run_reminder_lifecycle(
        {"client": {"timezone": "Asia/Singapore"}}, service, "test@calendar", event,
        channel, "", second, cancellation, None,
    )

    assert sent == [
        ("followup", start - timedelta(hours=39), start - timedelta(hours=36)),
        ("cancellation", start - timedelta(hours=36), start - timedelta(hours=36)),
    ]


@pytest.mark.asyncio
async def test_legacy_reminder_without_timestamp_gets_39_hour_followup(monkeypatch):
    import reminders.scheduler as scheduler

    now = datetime.now(pytz.UTC)
    start = now + timedelta(hours=38)
    event = make_mock_event(
        "Consultation - Jane", "Patient: Jane\nPhone: 6591234567", start.isoformat()
    )
    event["extendedProperties"] = {"private": {
        "whatsapp_reminder_sent_for": start.date().isoformat(),
    }}
    service = MagicMock()
    service.events().get().execute.return_value = event
    monkeypatch.setattr(scheduler.asyncio, "sleep", AsyncMock())
    second = AsyncMock()

    await scheduler._run_reminder_lifecycle(
        {"client": {"timezone": "UTC"}}, service, "test@calendar", event,
        "whatsapp", "", second, AsyncMock(), None,
    )

    second.assert_awaited_once()


@pytest.mark.asyncio
async def test_reminder_lifecycle_sends_followup_and_auto_cancels_unconfirmed_event(
    monkeypatch,
):
    import copy
    import reminders.scheduler as scheduler

    now = datetime(2026, 11, 8, 0, 0, tzinfo=pytz.UTC)

    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz) if tz else now.replace(tzinfo=None)

    monkeypatch.setattr(scheduler, "datetime", FrozenDateTime)
    monkeypatch.setattr(scheduler.asyncio, "sleep", AsyncMock(return_value=None))
    appointment_start = now + timedelta(hours=40)
    appointment_date = appointment_start.astimezone(
        pytz.timezone("Asia/Singapore")
    ).date().isoformat()
    event = make_mock_event(
        "Consultation - Jane",
        "Phone: 6591234567\nPatient: Jane",
        appointment_start.isoformat(),
    )
    event["extendedProperties"] = {
        "private": {
            "whatsapp_reminder_sent_for": appointment_date,
            "whatsapp_reminder_sent_at": (now - timedelta(hours=3)).isoformat(),
            "whatsapp_reminder_start_at": appointment_start.isoformat(),
        }
    }
    service = MagicMock()
    service.events().get().execute.side_effect = [
        copy.deepcopy(event),
        copy.deepcopy(event),
        copy.deepcopy(event),
    ]
    send_second = AsyncMock()
    send_cancellation = AsyncMock()

    await scheduler._run_reminder_lifecycle(
        {"client": {"timezone": "Asia/Singapore"}},
        service,
        "test@calendar",
        event,
        "whatsapp",
        "Consultant Sarah",
        send_second,
        send_cancellation,
        None,
    )

    send_second.assert_awaited_once()
    send_cancellation.assert_awaited_once()
    service.events().delete.assert_called_once_with(
        calendarId="test@calendar",
        eventId="event-1",
    )


@pytest.mark.asyncio
async def test_manual_confirmation_prevents_followup_and_cancellation(monkeypatch):
    import reminders.scheduler as scheduler

    now = datetime.now(pytz.UTC)
    start = now + timedelta(hours=40)
    event = make_mock_event(
        "Consultation - Jane", "Patient: Jane\nPhone: 6591234567", start.isoformat()
    )
    event["extendedProperties"] = {"private": {
        "whatsapp_reminder_sent_for": start.date().isoformat(),
        "whatsapp_reminder_sent_at": (now - timedelta(hours=3)).isoformat(),
        "whatsapp_reminder_start_at": start.isoformat(),
    }}
    confirmed = {**event, "description": event["description"] + "\nAttendance: Confirmed"}
    service = MagicMock()
    service.events().get().execute.return_value = confirmed
    monkeypatch.setattr(scheduler.asyncio, "sleep", AsyncMock())
    second, cancellation = AsyncMock(), AsyncMock()

    await scheduler._run_reminder_lifecycle(
        {"client": {"timezone": "UTC"}}, service, "test@calendar", event,
        "whatsapp", "", second, cancellation, None,
    )

    second.assert_not_awaited()
    cancellation.assert_not_awaited()
    service.events().delete.assert_not_called()


@pytest.mark.asyncio
async def test_manual_confirmation_during_cancellation_prevents_delete():
    from googleapiclient.errors import HttpError
    from httplib2 import Response
    import reminders.scheduler as scheduler

    start = datetime.now(pytz.UTC) + timedelta(hours=30)
    event = make_mock_event(
        "Consultation - Jane", "Patient: Jane\nPhone: 6591234567", start.isoformat()
    )
    event["etag"] = '"old"'
    event["extendedProperties"] = {"private": {
        "whatsapp_reminder_sent_for": start.date().isoformat(),
        "whatsapp_reminder_start_at": start.isoformat(),
    }}
    confirmed = {**event, "description": event["description"] + "\nAttendance: Confirmed"}
    service = MagicMock()
    service.events().get().execute.side_effect = [event, confirmed]
    request = service.events().delete()
    request.headers = {}
    request.execute.side_effect = HttpError(Response({"status": 412}), b"")
    cancellation = AsyncMock()

    await scheduler._run_reminder_lifecycle(
        {"client": {"timezone": "UTC"}}, service, "test@calendar", event,
        "whatsapp", "", AsyncMock(), cancellation, None,
    )

    assert request.headers["If-Match"] == '"old"'
    assert request.execute.call_count == 1
    cancellation.assert_not_awaited()


@pytest.mark.asyncio
async def test_send_reminders_sends_message_for_each_event():
    config = {
        "client": {"timezone": "America/Argentina/Buenos_Aires"},
        "booking": {"calendar_id": "test@calendar"},
        "reminders": {
            "message_template": "Reminder for {patient} with {consultant} on {date} at {time}.",
            "whatsapp_template": {"name": "appointment_reminder", "language_code": "en"},
        },
    }

    mock_service = MagicMock()
    start_raw = appointment_two_days_ahead("America/Argentina/Buenos_Aires")
    mock_service.events().list().execute.return_value = {
        "items": [
            make_mock_event(
                "Dental Cleaning - Jane",
                "Phone: 5491112345678\nPatient: Jane",
                start_raw,
            )
        ]
    }

    mock_wa = MagicMock()
    mock_wa.send_template = AsyncMock()

    count = await send_reminders(config, mock_service, mock_wa)
    assert count == 1
    query = mock_service.events().list.call_args.kwargs
    assert datetime.fromisoformat(query["timeMin"]).date() == (
        datetime.now(pytz.timezone("America/Argentina/Buenos_Aires")).date() + timedelta(days=2)
    )
    mock_wa.send_template.assert_called_once()
    call_args = mock_wa.send_template.call_args.args
    call_phone = call_args[0]
    assert call_phone == "5491112345678"
    start = datetime.fromisoformat(start_raw)
    assert call_args[1:] == (
        "appointment_reminder",
        "en",
        [
            "Jane",
            "",
            f"{start.strftime('%A, %d %B %Y')}, {start.strftime('%H:%M')}",
        ],
    )
    mock_service.events().patch.assert_called_once()



@pytest.mark.asyncio
async def test_send_reminders_only_phone_skips_other_numbers():
    config = {
        "client": {"timezone": "America/Argentina/Buenos_Aires"},
        "booking": {"calendar_id": "test@calendar"},
        "reminders": {
            "whatsapp_template": {"name": "appointment_reminder", "language_code": "en"},
        },
    }
    mock_service = MagicMock()
    start_raw = appointment_two_days_ahead("America/Argentina/Buenos_Aires")
    mock_service.events().list().execute.return_value = {
        "items": [
            make_mock_event("A - Jane", "Phone: 5491112345678\nPatient: Jane", start_raw),
            make_mock_event("B - Joe", "WhatsApp: +6591234567\nPatient: Joe", start_raw),
        ]
    }
    mock_wa = MagicMock()
    mock_wa.send_template = AsyncMock()

    count = await send_reminders(config, mock_service, mock_wa, only_phone="+6591234567")

    assert count == 1
    mock_wa.send_template.assert_called_once()
    assert mock_wa.send_template.call_args.args[0] == "+6591234567"
    mock_service.events().patch.assert_called_once()

@pytest.mark.asyncio
async def test_send_reminders_skips_event_without_phone():
    config = {
        "client": {"timezone": "America/Argentina/Buenos_Aires"},
        "booking": {"calendar_id": "test@calendar"},
        "reminders": {
            "message_template": "Reminder for {patient} with {consultant} at {time}.",
            "whatsapp_template": {"name": "appointment_reminder", "language_code": "en"},
        },
    }

    mock_service = MagicMock()
    mock_service.events().list().execute.return_value = {
        "items": [
            make_mock_event("Dental Cleaning - Jane", "No phone here", "2026-03-19T10:00:00-03:00")
        ]
    }

    mock_wa = MagicMock()
    mock_wa.send_template = AsyncMock()

    count = await send_reminders(config, mock_service, mock_wa)
    assert count == 0
    mock_wa.send_template.assert_not_called()


@pytest.mark.asyncio
async def test_send_reminders_skips_event_already_reminded_for_appointment_date():
    config = {
        "client": {"timezone": "America/Argentina/Buenos_Aires"},
        "booking": {"calendar_id": "test@calendar"},
        "reminders": {
            "message_template": "Reminder for {patient} with {consultant}.",
            "whatsapp_template": {"name": "appointment_reminder", "language_code": "en"},
        },
    }
    event = make_mock_event(
        "Initial evaluation - Patient: Jane",
        "Phone: 5491112345678\nPatient: Jane",
        "2026-03-19T10:00:00-03:00",
    )
    event["extendedProperties"] = {
        "private": {"whatsapp_reminder_sent_for": "2026-03-19"}
    }
    mock_service = MagicMock()
    mock_service.events().list().execute.return_value = {"items": [event]}
    mock_wa = MagicMock()
    mock_wa.send_template = AsyncMock()

    count = await send_reminders(config, mock_service, mock_wa)

    assert count == 0
    mock_wa.send_template.assert_not_awaited()


@pytest.mark.asyncio
async def test_send_telegram_reminders_sends_and_marks_event():
    config = {
        "client": {"timezone": "Asia/Singapore"},
        "booking": {"calendar_id": "test@calendar"},
        "reminders": {"message_template": "Reminder for {patient} with {consultant} at {time}."},
    }
    event = make_mock_event(
        "Consultation - Jane",
        "Telegram Chat ID: 12345",
        (
            datetime.now(pytz.timezone("Asia/Singapore")) + timedelta(days=2)
        ).isoformat(),
    )
    event["id"] = "event-1"
    mock_service = MagicMock()
    mock_service.events().list().execute.return_value = {"items": [event]}
    send_message = AsyncMock()

    count = await send_telegram_reminders(config, mock_service, send_message)

    assert count == 1
    query = mock_service.events().list.call_args.kwargs
    assert datetime.fromisoformat(query["timeMin"]).date() == (
        datetime.now(pytz.timezone("Asia/Singapore")).date() + timedelta(days=2)
    )
    send_message.assert_awaited_once()
    assert send_message.call_args.args[0] == 12345
    mock_service.events().patch.assert_called_once()


@pytest.mark.asyncio
async def test_failed_telegram_send_does_not_mark_reminder_sent():
    config = {
        "client": {"timezone": "Asia/Singapore"},
        "booking": {"calendar_id": "test@calendar"},
        "reminders": {"message_template": "Reminder for {patient}"},
    }
    start = appointment_two_days_ahead("Asia/Singapore")
    service = MagicMock()
    service.events().list().execute.return_value = {"items": [
        make_mock_event("Consultation - Jane", "Telegram Chat ID: 12345", start)
    ]}
    send = AsyncMock(side_effect=RuntimeError("telegram failed"))
    with pytest.raises(RuntimeError, match="telegram failed"):
        await send_telegram_reminders(config, service, send)
    service.events().patch.assert_not_called()


@pytest.mark.asyncio
async def test_channel_markers_are_independent():
    config = {
        "client": {"timezone": "Asia/Singapore"},
        "booking": {"calendar_id": "test@calendar"},
        "reminders": {"message_template": "Reminder for {patient}"},
    }
    start = appointment_two_days_ahead("Asia/Singapore")
    event = make_mock_event(
        "Consultation - Jane", "Telegram Chat ID: 12345\nPhone: 6591234567",
        start,
    )
    event["extendedProperties"] = {
        "private": {
            "whatsapp_reminder_sent_for": datetime.fromisoformat(start).date().isoformat()
        }
    }
    appointment_date = datetime.fromisoformat(start).date().isoformat()
    service = MagicMock()
    service.events().list().execute.return_value = {"items": [event]}
    send = AsyncMock()
    assert await send_telegram_reminders(config, service, send) == 1
    patch = service.events().patch.call_args.kwargs["body"]["extendedProperties"]["private"]
    assert patch["whatsapp_reminder_sent_for"] == appointment_date
    assert patch["telegram_reminder_sent_for"] == appointment_date


@pytest.mark.asyncio
async def test_send_telegram_reminders_skips_already_reminded_event():
    config = {
        "client": {"timezone": "Asia/Singapore"},
        "booking": {"calendar_id": "test@calendar"},
        "reminders": {"message_template": "Reminder for {patient} with {consultant} at {time}."},
    }
    reminder_day = datetime.now(pytz.timezone("Asia/Singapore")) + timedelta(days=2)
    event = make_mock_event(
        "Consultation - Jane",
        "Telegram Chat ID: 12345",
        reminder_day.isoformat(),
    )
    event["id"] = "event-1"
    event["extendedProperties"] = {
        "private": {"telegram_reminder_sent_for": reminder_day.date().isoformat()}
    }
    mock_service = MagicMock()
    mock_service.events().list().execute.return_value = {"items": [event]}
    send_message = AsyncMock()

    count = await send_telegram_reminders(config, mock_service, send_message)

    assert count == 0
    send_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_send_telegram_reminders_searches_each_consultant_calendar():
    config = {
        "client": {"timezone": "Asia/Singapore"},
        "booking": {
            "consultants": [
                {"name": "Consultant One", "calendar_id": "one@calendar"},
                {"name": "Consultant Two", "calendar_id": "two@calendar"},
            ],
        },
        "reminders": {"message_template": "Reminder for {patient} with {consultant} at {time}."},
    }
    event = make_mock_event(
        "Consultation - Jane",
        "Telegram Chat ID: 12345",
        (datetime.now(pytz.timezone("Asia/Singapore")) + timedelta(days=2)).isoformat(),
    )
    event["id"] = "event-1"
    mock_service = MagicMock()
    list_operation = mock_service.events.return_value.list
    list_operation.return_value.execute.side_effect = [
        {"items": [event]},
        {"items": []},
    ]
    send_message = AsyncMock()

    count = await send_telegram_reminders(config, mock_service, send_message)

    assert count == 1
    queries = list_operation.call_args_list
    assert [query.kwargs["calendarId"] for query in queries] == [
        "one@calendar",
        "two@calendar",
    ]
    assert mock_service.events().patch.call_args.kwargs["calendarId"] == "one@calendar"
    send_message.assert_awaited_once()
    assert "Jane" in send_message.call_args.args[1]
    assert "Consultant One" in send_message.call_args.args[1]


def _switch_off_setup():
    config = {
        "client": {"timezone": "America/Argentina/Buenos_Aires"},
        "booking": {"calendar_id": "test@calendar"},
        "reminders": {
            "message_template": "Reminder for {patient} with {consultant} on {date} at {time}.",
            "whatsapp_template": {"name": "appointment_reminder", "language_code": "en"},
        },
    }
    service = MagicMock()
    start = appointment_two_days_ahead("America/Argentina/Buenos_Aires")
    service.events().list().execute.return_value = {
        "items": [
            make_mock_event(
                "Dental Cleaning - Jane",
                "Phone: 5491112345678\nPatient: Jane",
                start,
            )
        ]
    }
    wa = MagicMock()
    wa.send_template = AsyncMock()
    return config, service, wa


@pytest.mark.asyncio
async def test_send_reminders_skips_contact_switched_off():
    config, service, wa = _switch_off_setup()
    should_send = AsyncMock(return_value=False)

    count = await send_reminders(config, service, wa, should_send=should_send)

    assert count == 0
    should_send.assert_awaited_once_with("whatsapp", "5491112345678")
    wa.send_template.assert_not_called()
    service.events().patch.assert_not_called()


@pytest.mark.asyncio
async def test_send_reminders_sends_when_switch_on():
    config, service, wa = _switch_off_setup()

    count = await send_reminders(config, service, wa, should_send=AsyncMock(return_value=True))

    assert count == 1
    wa.send_template.assert_called_once()


def test_template_parameter_counts_follow_template_variables():
    event = {
        "summary": "Physio - Patient: Jane Tan",
        "start": {"dateTime": "2026-12-12T10:00:00+08:00"},
    }
    deadline = datetime(2026, 12, 11, 10, 0)
    assert len(format_reminder_template_parameters(event, "Dr Lee")) == 3
    assert len(format_reminder_template_parameters(event, "Dr Lee", deadline)) == 4


def test_template_note_is_not_a_booking_question():
    from core.confirmation import awaiting_booking_information
    from core.main import CANCELLATION_HISTORY_NOTE, REMINDER_HISTORY_NOTE

    for note in (REMINDER_HISTORY_NOTE, CANCELLATION_HISTORY_NOTE):
        history = [
            {"role": "assistant", "content": "Which patient is the booking for?"},
            {"role": "assistant", "content": note},
        ]
        assert not awaiting_booking_information(history)
