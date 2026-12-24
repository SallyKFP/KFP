# tests/test_calendar.py
import pytest
import pytz
from datetime import date, datetime, time, timedelta
from unittest.mock import MagicMock, patch
from modules.booking.calendar import (
    CalendarClient,
    Slot,
    patient_age_group,
    validate_booking_slot,
)


def make_client():
    # Patch both _get_credentials (avoids needing GOOGLE_SERVICE_ACCOUNT_JSON env var)
    # and build (avoids real HTTP calls to Google API).
    with patch("modules.booking.calendar._get_credentials") as mock_creds, \
         patch("modules.booking.calendar.build") as mock_build:
        mock_creds.return_value = MagicMock()
        mock_service = MagicMock()
        mock_build.return_value = mock_service
        client = CalendarClient(
            calendar_id="test@calendar",
            calendar_owner_email="owner@gmail.com",
            business_hours={"start": "09:00", "end": "18:00"},
        )
        client._service = mock_service
        return client, mock_service


def test_slot_dataclass():
    s = Slot(date=date(2026, 3, 16), start_time=time(10, 0), location="Downtown Office")
    assert s.date == date(2026, 3, 16)


def test_find_next_telegram_appointment_matches_chat_and_both_names():
    client, service = make_client()
    start = datetime.now(pytz.timezone("Asia/Singapore")) + timedelta(days=2)
    matching_event = {
        "id": "match",
        "summary": "Initial evaluation - Child Example (Parent Example)",
        "description": (
            "Patient: Child Example\n"
            "Parent/guardian: Parent Example\n"
            "Telegram Chat ID: 12345"
        ),
        "location": "Main clinic",
        "start": {"dateTime": start.isoformat()},
    }
    service.events.return_value.list.return_value.execute.return_value = {
        "items": [
            {
                **matching_event,
                "id": "wrong-parent",
                "description": matching_event["description"].replace(
                    "Parent Example", "Someone Else"
                ),
            },
            {
                **matching_event,
                "id": "wrong-chat",
                "description": matching_event["description"].replace(
                    "12345", "123456"
                ),
            },
            matching_event,
        ],
    }

    result = client.find_next_event_by_telegram_chat_and_names(
        12345,
        " child   example ",
        "PARENT EXAMPLE",
    )
    local_start = start.astimezone(client._tz)

    assert result == {
        "service": "Initial evaluation",
        "date": (
            local_start.strftime("%A, %B ")
            + str(local_start.day)
            + local_start.strftime(", %Y")
        ),
        "time": local_start.strftime("%H:%M"),
        "location": "Main clinic",
        "start_datetime": local_start.isoformat(),
    }


def test_find_upcoming_telegram_events_include_booking_contact_phone():
    client, service = make_client()
    start = datetime.now(pytz.timezone("Asia/Singapore")) + timedelta(days=2)
    service.events.return_value.list.return_value.execute.return_value = {
        "items": [{
            "id": "telegram-event",
            "start": {"dateTime": start.isoformat()},
            "description": (
                "Telegram Chat ID: 12345\n"
                "Booking contact phone: +6281234567890"
            ),
        }],
    }

    events = client.find_upcoming_events_by_telegram_chat_id(12345)

    assert events[0]["booking_phone"] == "+6281234567890"


def test_find_next_telegram_appointment_paginates():
    client, service = make_client()
    event = {
        "id": "match",
        "summary": "Follow-up intervention - Child Example (Parent Example)",
        "description": (
            "Patient: Child Example\n"
            "Parent/guardian: Parent Example\n"
            "Telegram Chat ID: 12345"
        ),
        "start": {
            "dateTime": (
                datetime.now(pytz.timezone("Asia/Singapore")) + timedelta(days=2)
            ).isoformat()
        },
    }
    service.events.return_value.list.return_value.execute.side_effect = [
        {"items": [], "nextPageToken": "next-page"},
        {"items": [event]},
    ]

    result = client.find_next_event_by_telegram_chat_and_names(
        12345,
        "Child Example",
        "Parent Example",
    )

    assert result is not None
    queries = service.events.return_value.list.call_args_list
    assert queries[0].kwargs["maxResults"] == 2500
    assert queries[1].kwargs["pageToken"] == "next-page"


def test_validate_booking_slot_accepts_open_weekday():
    booking_date = datetime.now().date() + timedelta(days=1)
    while booking_date.weekday() > 4:
        booking_date += timedelta(days=1)
    validate_booking_slot(
        booking_date,
        time(10, 0),
        60,
        {"start": "08:00", "end": "18:00"},
        ["monday", "tuesday", "wednesday", "thursday", "friday"],
        "Asia/Singapore",
    )


def test_validate_booking_slot_rejects_weekend():
    booking_date = datetime.now().date() + timedelta(days=1)
    while booking_date.weekday() != 5:
        booking_date += timedelta(days=1)
    with pytest.raises(ValueError, match="not open"):
        validate_booking_slot(
            booking_date,
            time(10, 0),
            60,
            {"start": "08:00", "end": "18:00"},
            ["monday", "tuesday", "wednesday", "thursday", "friday"],
            "Asia/Singapore",
        )


def test_validate_booking_slot_rejects_starting_after_closing_time():
    booking_date = datetime.now().date() + timedelta(days=1)
    while booking_date.weekday() > 4:
        booking_date += timedelta(days=1)
    with pytest.raises(ValueError, match="outside"):
        validate_booking_slot(
            booking_date,
            time(18, 0),
            60,
            {"start": "08:00", "end": "18:00"},
            ["monday", "tuesday", "wednesday", "thursday", "friday"],
            "Asia/Singapore",
        )


@pytest.mark.parametrize("start_time", [time(10, 15), time(10, 30), time(10, 45)])
def test_validate_booking_slot_rejects_non_hour_start(start_time):
    booking_date = datetime.now().date() + timedelta(days=1)
    while booking_date.weekday() > 4:
        booking_date += timedelta(days=1)

    with pytest.raises(ValueError, match="start on the hour"):
        validate_booking_slot(
            booking_date,
            start_time,
            60,
            {"start": "08:00", "end": "18:00"},
            ["monday", "tuesday", "wednesday", "thursday", "friday"],
            "Asia/Singapore",
        )


def test_validate_booking_slot_rejects_non_hour_duration():
    booking_date = datetime.now().date() + timedelta(days=1)
    while booking_date.weekday() > 4:
        booking_date += timedelta(days=1)

    with pytest.raises(ValueError, match="60 minutes"):
        validate_booking_slot(
            booking_date,
            time(10, 0),
            45,
            {"start": "08:00", "end": "18:00"},
            ["monday", "tuesday", "wednesday", "thursday", "friday"],
            "Asia/Singapore",
        )


@pytest.mark.parametrize(
    ("dob", "appointment_date", "expected"),
    [
        (date(2013, 11, 5), date(2026, 11, 4), "Child (0-12)"),
        (date(2013, 11, 5), date(2026, 11, 5), "Teen (13-17)"),
        (date(2008, 11, 5), date(2026, 11, 4), "Teen (13-17)"),
        (date(2008, 11, 4), date(2026, 11, 4), "Adult (18+)"),
        (date(2020, 5, 3), date(2026, 5, 2), "Child (0-12)"),
        (date(2020, 5, 3), date(2033, 5, 3), "Teen (13-17)"),
    ],
)
def test_patient_age_group_is_calculated_on_appointment_date(dob, appointment_date, expected):
    assert patient_age_group(dob, appointment_date) == expected


def test_is_slot_available_free(monkeypatch):
    client, mock_service = make_client()
    mock_service.freebusy().query().execute.return_value = {
        "calendars": {"test@calendar": {"busy": []}}
    }
    monkeypatch.setattr("modules.booking.calendar._get_redis", lambda: None)
    result = client.is_slot_available(date(2026, 3, 16), time(10, 0), 60)
    assert result is True


def test_is_slot_available_rejects_non_hour_slot_before_calendar_query(monkeypatch):
    client, mock_service = make_client()
    monkeypatch.setattr("modules.booking.calendar._get_redis", lambda: None)

    with pytest.raises(ValueError, match="start on the hour"):
        client.is_slot_available(date(2026, 3, 16), time(10, 30), 60)

    mock_service.freebusy().query.assert_not_called()


def test_has_upcoming_appointment_for_patient_checks_patient_description():
    client, mock_service = make_client()
    mock_service.events().list.return_value.execute.return_value = {
        "items": [{
            "id": "appointment-1",
            "start": {"dateTime": "2027-03-16T10:00:00+08:00"},
            "description": "WhatsApp: +6591234567\nPatient: Jane Example",
        }]
    }

    assert client.has_upcoming_appointment_for_patient(" jane example ")


def test_has_upcoming_appointment_for_patient_matches_legacy_booking_title():
    client, mock_service = make_client()
    mock_service.events().list.return_value.execute.return_value = {
        "items": [{
            "id": "appointment-1",
            "start": {"dateTime": "2027-03-16T10:00:00+08:00"},
            "summary": "Initial evaluation - Patient: Jane Example | Parent: Alex Example",
        }]
    }

    assert client.has_upcoming_appointment_for_patient("Jane Example")


def test_has_upcoming_appointment_for_patient_ignores_unrelated_title():
    client, mock_service = make_client()
    mock_service.events().list.return_value.execute.return_value = {
        "items": [{
            "id": "event-1",
            "start": {"dateTime": "2027-03-16T10:00:00+08:00"},
            "summary": "Jane Example",
        }]
    }

    assert not client.has_upcoming_appointment_for_patient("Jane Example")


def test_has_upcoming_appointment_for_patient_ignores_cancelled_event():
    client, mock_service = make_client()
    mock_service.events().list.return_value.execute.return_value = {
        "items": [{
            "id": "cancelled-appointment",
            "status": "cancelled",
            "start": {"dateTime": "2027-03-16T10:00:00+08:00"},
            "description": "Patient: Jane Example",
        }]
    }

    assert not client.has_upcoming_appointment_for_patient("Jane Example")


def test_has_upcoming_appointment_for_patient_checks_next_page():
    client, mock_service = make_client()
    mock_service.events().list.return_value.execute.side_effect = [
        {"items": [], "nextPageToken": "next"},
        {"items": [{
            "start": {"dateTime": "2027-03-16T10:00:00+08:00"},
            "description": "Patient: Jane Example",
        }]},
    ]

    assert client.has_upcoming_appointment_for_patient("Jane Example")
    assert mock_service.events().list.call_count == 2


def test_is_slot_available_busy(monkeypatch):
    client, mock_service = make_client()
    mock_service.freebusy().query().execute.return_value = {
        "calendars": {"test@calendar": {"busy": [
            {"start": "2026-03-16T10:00:00-03:00", "end": "2026-03-16T11:00:00-03:00"}
        ]}}
    }
    monkeypatch.setattr("modules.booking.calendar._get_redis", lambda: None)
    result = client.is_slot_available(date(2026, 3, 16), time(10, 0), 60)
    assert result is False


def test_mark_event_attendance_confirmed_updates_summary_and_preserves_properties():
    client, mock_service = make_client()
    client._tz = pytz.timezone("Asia/Singapore")
    mock_service.events().get.return_value.execute.return_value = {
        "id": "appointment-1",
        "summary": "Initial evaluation - Jane Example (Alex Example)",
        "description": "Patient: Jane Example",
        "start": {"dateTime": "2027-03-16T10:00:00+08:00"},
        "extendedProperties": {"private": {"whatsapp_reminder_sent_for": "2027-03-16"}},
    }

    client.mark_event_attendance_confirmed("appointment-1")

    mock_service.events().patch.assert_called_once_with(
        calendarId="test@calendar",
        eventId="appointment-1",
        body={
            "summary": "Initial evaluation - Jane Example (Alex Example) (CONFIRMED)",
            "description": "Patient: Jane Example\nAttendance: Confirmed",
            "extendedProperties": {
                "private": {
                    "whatsapp_reminder_sent_for": "2027-03-16",
                    "attendance_confirmed_for": "2027-03-16",
                },
            },
        },
    )


def test_create_event(monkeypatch):
    client, mock_service = make_client()
    mock_service.events().insert().execute.return_value = {"id": "event123"}
    event_id = client.create_event(
        service_name="Dental Cleaning",
        user_name="Jane Smith",
        user_phone="5491112345678",
        slot=Slot(date=date(2026, 3, 16), start_time=time(10, 0), location="Downtown Office"),
        duration_minutes=60,
        price=150,
        cancellation_policy="24 hours in advance",
        telegram_chat_id=12345,
        child_name="Jane Child",
        parent_name="Alex Parent",
        referral_name="Dr. Example",
        patient_age_group="Child (0-12)",
        observations="Enjoys playing\nPatient: not a separate field",
        booking_phone="+6281234567890",
    )
    assert event_id == "event123"
    call_args = mock_service.events().insert.call_args
    event_body = call_args[1]["body"]
    assert event_body["summary"] == "Dental Cleaning - Jane Child (Alex Parent)"
    assert "Price: SGD 150" in event_body["description"]
    assert "Attendance: Unconfirmed" in event_body["description"]
    assert "WhatsApp: 5491112345678" in event_body["description"]
    assert "Booking contact phone: +6281234567890" in event_body["description"]
    assert "Patient age group: Child (0-12)" in event_body["description"]
    assert "Referring doctor: Dr. Example" in event_body["description"]
    assert "Telegram Chat ID: 12345" in event_body["description"]
    assert "Parent's observations for consultant: Enjoys playing Patient: not a separate field" in event_body["description"]
    assert "\nPatient: not a separate field" not in event_body["description"]
    assert "DOB" not in event_body["description"]
    assert "location" not in event_body
    assert "T11:00:00" in event_body["end"]["dateTime"]


def test_sync_attendance_preserves_existing_confirmation_and_skips_non_patient_events():
    from modules.booking.calendar import sync_appointment_attendance

    client, service = make_client()
    start = (datetime.now(pytz.UTC) + timedelta(days=2)).isoformat()
    service.events().list().execute.return_value = {"items": [
        {"id": "manual", "summary": "Consultation - Jane", "description": "Patient: Jane\nAttendance: Confirmed",
         "start": {"dateTime": start}},
        {"id": "legacy", "summary": "Consultation - Alex (CONFIRMED)", "description": "Patient: Alex",
         "start": {"dateTime": start}},
        {"id": "new", "summary": "Consultation - Sam", "description": "Patient: Sam",
         "start": {"dateTime": start}},
        {"id": "other", "summary": "Staff meeting", "description": "Planning",
         "start": {"dateTime": start}},
    ]}

    sync_appointment_attendance(service, "test@calendar", client._tz)

    calls = service.events().patch.call_args_list
    assert len(calls) == 3
    assert calls[0].kwargs["body"]["summary"] == "Consultation - Jane (CONFIRMED)"
    assert calls[1].kwargs["body"]["description"].endswith("Attendance: Confirmed")
    assert calls[2].kwargs["body"]["description"].endswith("Attendance: Unconfirmed")


def test_explicit_unconfirmed_overrides_old_confirmation():
    from modules.booking.calendar import event_attendance_confirmed

    event = {
        "summary": "Consultation - Jane (CONFIRMED)",
        "description": "Patient: Jane\nAttendance: Unconfirmed",
        "start": {"dateTime": "2027-03-16T10:00:00+08:00"},
        "extendedProperties": {"private": {"attendance_confirmed_for": "2027-03-16"}},
    }

    assert not event_attendance_confirmed(event, pytz.timezone("Asia/Singapore"))


def test_invalid_or_conflicting_attendance_is_not_treated_as_unconfirmed():
    from modules.booking.calendar import event_attendance_confirmed

    for description in ("Attendance: Maybe", "Attendance: Confirmed\nAttendance: Unconfirmed"):
        with pytest.raises(ValueError, match="Invalid attendance status"):
            event_attendance_confirmed({"description": description}, pytz.UTC)


def test_sync_paginates_and_removes_confirmed_title_when_status_is_unconfirmed():
    from modules.booking.calendar import sync_appointment_attendance

    client, service = make_client()
    start = (datetime.now(pytz.UTC) + timedelta(days=2)).isoformat()
    service.events().patch().headers = {}
    service.events().list().execute.side_effect = [
        {"items": [], "nextPageToken": "next"},
        {"items": [{
            "id": "appointment", "etag": '"version-1"',
            "summary": "Consultation - Jane (CONFIRMED)",
            "description": "Patient: Jane\nAttendance: Unconfirmed",
            "start": {"dateTime": start},
        }]},
    ]

    sync_appointment_attendance(service, "test@calendar", client._tz)

    assert service.events().list.call_args.kwargs["pageToken"] == "next"
    assert service.events().patch.call_args.kwargs["body"] == {
        "summary": "Consultation - Jane",
    }
    assert service.events().patch().headers["If-Match"] == '"version-1"'


def test_find_events_by_phone_looks_six_months_ahead_and_reads_every_page():
    client, service = make_client()
    start = "2027-02-01T10:00:00+08:00"
    page1 = {"items": [{"id": "a", "start": {"dateTime": start}, "description": "WhatsApp: 111"}],
             "nextPageToken": "next"}
    page2 = {"items": [{
        "id": "b",
        "start": {"dateTime": start},
        "description": "WhatsApp: 6591234567\nBooking contact phone: +6281234567890",
    }]}
    service.events.return_value.list.return_value.execute.side_effect = [page1, page2]

    found = client.find_upcoming_events_by_phone("6591234567")

    assert [e["id"] for e in found] == ["b"]
    assert found[0]["booking_phone"] == "+6281234567890"
    calls = service.events.return_value.list.call_args_list
    assert len(calls) == 2
    assert calls[0].kwargs["maxResults"] == 250
    assert "timeMax" in calls[0].kwargs
    assert calls[1].kwargs["pageToken"] == "next"


def test_find_past_events_by_phone_searches_six_months_and_returns_newest_first():
    client, service = make_client()
    now = datetime.now(client._tz)
    older_start = (now - timedelta(days=120)).isoformat()
    recent_start = (now - timedelta(days=30)).isoformat()
    service.events.return_value.list.return_value.execute.return_value = {
        "items": [
            {
                "id": "older",
                "summary": "Follow-up - Child (Parent)",
                "description": "WhatsApp: 6591234567\nPatient: Child",
                "start": {"dateTime": older_start},
            },
            {
                "id": "recent",
                "summary": "Initial evaluation - Child (Parent)",
                "description": (
                    "WhatsApp: 6591234567\nPatient: Child\n"
                    "Patient age group: Child (0-12)"
                ),
                "start": {"dateTime": recent_start},
            },
            {
                "id": "cancelled",
                "status": "cancelled",
                "summary": "Follow-up - Child (Parent)",
                "description": "WhatsApp: 6591234567\nPatient: Child",
                "start": {"dateTime": recent_start},
            },
        ]
    }

    events = client.find_past_events_by_phone("6591234567")

    assert [event["id"] for event in events] == ["recent", "older"]
    assert events[0]["service"] == "Initial evaluation"
    assert events[0]["patient_age_group"] == "Child (0-12)"
    query = service.events.return_value.list.call_args.kwargs
    query_min = datetime.fromisoformat(query["timeMin"])
    query_max = datetime.fromisoformat(query["timeMax"])
    assert query_max - query_min == timedelta(days=183)
    assert 0 <= (query_max - now).total_seconds() < 1


def test_past_lookup_matches_complete_labeled_contact_number():
    client, service = make_client()
    start = (datetime.now(client._tz) - timedelta(days=1)).isoformat()
    service.events.return_value.list.return_value.execute.return_value = {
        "items": [
            {"id": "formatted", "description": "WhatsApp: +65 9123 4567",
             "start": {"dateTime": start}},
            {"id": "phone", "description": "Phone: 6591234567",
             "start": {"dateTime": start}},
            {"id": "local", "description": "Phone: 9123 4567",
             "start": {"dateTime": start}},
            {"id": "other", "description": "WhatsApp: 16591234567",
             "start": {"dateTime": start}},
            {"id": "note", "description": "Note: 6591234567",
             "start": {"dateTime": start}},
        ],
    }

    found = client.find_past_events_by_phone("6591234567")

    assert {event["id"] for event in found} == {"formatted", "phone", "local"}


def test_each_thread_gets_its_own_google_service(mocker):
    import threading
    from modules.booking import calendar as cal

    mocker.patch.object(cal, "_get_credentials", return_value=object())
    mocker.patch.object(cal, "AuthorizedHttp", side_effect=lambda creds, http: http)
    built = mocker.patch.object(cal, "build", side_effect=lambda *a, **k: object())
    service = cal._PerThreadService()

    main_first, main_second = service._service(), service._service()
    seen = []
    thread = threading.Thread(target=lambda: seen.append(service._service()))
    thread.start()
    thread.join()

    assert main_first is main_second
    assert seen[0] is not main_first
    assert built.call_count == 2


def test_google_http_requests_have_a_timeout(mocker):
    from modules.booking import calendar as cal

    mocker.patch.object(cal, "_get_credentials", return_value=object())
    captured = {}
    mocker.patch.object(cal, "AuthorizedHttp", side_effect=lambda creds, http: captured.setdefault("http", http))
    mocker.patch.object(cal, "build", return_value=object())
    cal._PerThreadService()._service()
    assert captured["http"].timeout == cal.GOOGLE_REQUEST_TIMEOUT_SECONDS
