from datetime import date, datetime, time, timedelta
from unittest.mock import MagicMock

import pytest
import pytz

from modules.booking.availability import availability_range_with_time_constraints, check_availability_range
from modules.booking.calendar import CalendarClient, Slot


def _next_weekday(day: int = 0) -> date:
    today = datetime.now(pytz.timezone("Asia/Singapore")).date()
    days_ahead = (day - today.weekday()) % 7 or 7
    return today + timedelta(days=days_ahead)


def _config(start_date: date, end_date: date) -> tuple[dict, dict]:
    config = {
        "client": {"timezone": "Asia/Singapore"},
        "modules": {"booking": True},
        "booking": {
            "business_hours": {"start": "08:00", "end": "18:00"},
            "services": [
                {"name": "Initial evaluation", "duration_minutes": 60},
            ],
            "locations": [{
                "name": "Main clinic",
                "days": ["monday", "tuesday", "wednesday", "thursday", "friday"],
            }],
        },
    }
    intent = {
        "service": "Initial evaluation",
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "location": "Main clinic",
    }
    return config, intent


def test_find_available_slots_queries_calendar_once_and_excludes_busy_times(monkeypatch):
    service = MagicMock()
    start_date = _next_weekday()
    calendar_id = "test@calendar"
    timezone = pytz.timezone("Asia/Singapore")
    service.freebusy.return_value.query.return_value.execute.return_value = {
        "calendars": {
            calendar_id: {
                "busy": [{
                    "start": f"{start_date.isoformat()}T09:00:00+08:00",
                    "end": f"{start_date.isoformat()}T10:00:00+08:00",
                }],
            }
        }
    }
    monkeypatch.setattr("modules.booking.calendar._get_redis", lambda: None)
    client = CalendarClient.__new__(CalendarClient)
    client._calendar_id = calendar_id
    client._tz = timezone
    client._service = service

    slots = client.find_available_slots(
        start_date,
        start_date,
        60,
        {"start": "08:00", "end": "18:00"},
        ["monday", "tuesday", "wednesday", "thursday", "friday"],
        "Main clinic",
    )

    assert slots[0] == Slot(start_date, time(8), "Main clinic")
    assert Slot(start_date, time(9), "Main clinic") not in slots
    assert Slot(start_date, time(10), "Main clinic") in slots
    service.freebusy.return_value.query.assert_called_once()


def test_check_availability_range_checks_all_consultants_and_returns_real_options():
    start_date = _next_weekday()
    end_date = start_date + timedelta(days=6)
    config, intent = _config(start_date, end_date)
    config["booking"]["consultants"] = [
        {"name": "Consultant Sarah", "calendar_id": "sarah@calendar"},
        {"name": "Consultant Serena", "calendar_id": "serena@calendar"},
    ]
    calendars = {
        "Consultant Sarah": MagicMock(),
        "Consultant Serena": MagicMock(),
    }
    calendars["Consultant Sarah"].find_available_slots.return_value = [
        Slot(start_date, time(14), "Main clinic"),
    ]
    available_date = start_date + timedelta(days=1)
    calendars["Consultant Serena"].find_available_slots.return_value = [
        Slot(available_date, time(10), "Main clinic"),
    ]

    response = check_availability_range(
        config,
        intent,
        lambda name: calendars[name],
    )

    assert "available" in response
    assert "14:00 with Consultant Sarah" in response
    assert "10:00 with Consultant Serena" in response
    for calendar in calendars.values():
        calendar.find_available_slots.assert_called_once()


@pytest.mark.parametrize(
    "period,expected,excluded",
    [
        ("morning", "11:00", ("12:00", "14:00")),
        ("afternoon", "12:00", ("11:00",)),
    ],
)
def test_range_filters_slot_start_times_before_limiting_results(period, expected, excluded):
    start_date = _next_weekday()
    config, intent = _config(start_date, start_date)
    intent["time_of_day"] = period
    calendar = MagicMock()
    calendar.find_available_slots.return_value = [
        Slot(start_date, time(hour), "Main clinic") for hour in (11, 12, 14)
    ]

    response = check_availability_range(config, intent, lambda _name: calendar)

    assert expected in response
    for slot in excluded:
        assert slot not in response
    if period == "afternoon":
        assert "14:00" in response


def test_range_reports_no_matching_morning_even_when_afternoon_is_available():
    start_date = _next_weekday()
    config, intent = _config(start_date, start_date)
    intent["time_of_day"] = "morning"
    calendar = MagicMock()
    calendar.find_available_slots.return_value = [Slot(start_date, time(14), "Main clinic")]

    response = check_availability_range(config, intent, lambda _name: calendar)

    assert "morning" in response
    assert "couldn't find" in response
    assert "14:00" not in response


def test_range_rejects_unknown_time_of_day():
    start_date = _next_weekday()
    config, intent = _config(start_date, start_date)
    intent["time_of_day"] = "evening"

    with pytest.raises(ValueError, match="morning or afternoon"):
        check_availability_range(config, intent, MagicMock())


def test_range_filters_before_ten_result_limit():
    start_date = _next_weekday()
    config, intent = _config(start_date, start_date + timedelta(days=14))
    intent["time_of_day"] = "afternoon"
    calendar = MagicMock()
    calendar.find_available_slots.return_value = [
        Slot(start_date + timedelta(days=day), time(9), "Main clinic")
        for day in range(10)
    ] + [Slot(start_date + timedelta(days=10), time(12), "Main clinic")]

    response = check_availability_range(config, intent, lambda _name: calendar)

    assert "12:00" in response
    assert "09:00" not in response


@pytest.mark.parametrize(
    "message,expected",
    [
        ("Afternoons instead", "afternoon"),
        ("Any time is fine", "any"),
        ("Any time in the morning", "morning"),
        ("Any time in the afternoon", "afternoon"),
    ],
)
def test_new_time_preference_overrides_earlier_preference(message, expected):
    history = [
        {"role": "user", "content": "Can I have mornings?"},
        {"role": "assistant", "content": "Which service?"},
    ]

    result = availability_range_with_time_constraints({"time_of_day": "morning"}, message, history)

    assert result["time_of_day"] == expected


def test_either_works_clears_preference_when_asked_about_time_of_day():
    history = [
        {"role": "user", "content": "Can I have mornings?"},
        {"role": "assistant", "content": "Would morning or afternoon work?"},
    ]

    result = availability_range_with_time_constraints({}, "Either is fine", history)

    assert result["time_of_day"] == "any"


def test_excluding_a_period_requires_clarification_instead_of_showing_any_time():
    with pytest.raises(ValueError, match="clarify"):
        availability_range_with_time_constraints({}, "Any time except afternoon", [])


def test_exact_time_is_filtered_before_the_result_limit():
    start_date = _next_weekday()
    config, intent = _config(start_date, start_date + timedelta(days=14))
    intent["exact_time"] = "10:00"
    calendar = MagicMock()
    calendar.find_available_slots.return_value = [
        Slot(start_date + timedelta(days=day), time(8), "Main clinic")
        for day in range(10)
    ] + [Slot(start_date + timedelta(days=10), time(10), "Main clinic")]

    response = check_availability_range(config, intent, lambda _name: calendar)

    assert "at 10:00" in response
    assert "at 08:00" not in response


def test_exact_time_with_no_matching_slots_does_not_offer_other_times():
    start_date = _next_weekday()
    config, intent = _config(start_date, start_date)
    intent["exact_time"] = "10:00"
    calendar = MagicMock()
    calendar.find_available_slots.return_value = [Slot(start_date, time(8), "Main clinic")]

    response = check_availability_range(config, intent, lambda _name: calendar)

    assert "couldn't find" in response
    assert "10:00" in response
    assert "08:00" not in response


def test_exact_time_ignores_rejected_earlier_time_in_current_request():
    result = availability_range_with_time_constraints(
        {"time_of_day": "morning"},
        "8am is too early. Any 10am appointments? Give me a list of 10am appointments.",
        [],
    )

    assert result["exact_time"] == "10:00"
    assert "time_of_day" not in result


def test_exact_time_survives_follow_up_question_even_when_model_only_sends_period():
    history = [
        {"role": "user", "content": "Are there 10am appointments next week?"},
        {"role": "assistant", "content": "Which service would you like?"},
    ]

    result = availability_range_with_time_constraints(
        {"time_of_day": "morning"}, "Initial evaluation", history,
    )

    assert result["exact_time"] == "10:00"


def test_exact_time_rejects_ambiguous_time_range():
    with pytest.raises(ValueError, match="clarify"):
        availability_range_with_time_constraints({}, "From 2pm onwards", [])


@pytest.mark.parametrize("requested_time", ["25:00", "10am", "10:99"])
def test_range_rejects_invalid_exact_times(requested_time):
    start_date = _next_weekday()
    config, intent = _config(start_date, start_date)
    intent["exact_time"] = requested_time

    with pytest.raises(ValueError, match="valid appointment time"):
        check_availability_range(config, intent, MagicMock())


def test_combined_alternatives_preserve_weekday_grouping_and_requested_count():
    monday = _next_weekday()
    config, intent = _config(monday, monday + timedelta(days=6))
    intent.update({
        "limit": 5,
        "alternatives": [
            {"exact_time": "10:00"},
            {"weekdays": ["tuesday"], "exact_time": "14:00"},
        ],
    })
    calendar = MagicMock()
    calendar.find_available_slots.return_value = [
        Slot(monday + timedelta(days=day), time(hour), "Main clinic")
        for day in range(5) for hour in (10, 14)
    ]

    response = check_availability_range(config, intent, lambda _name: calendar)

    assert response.count("\n- ") == 5
    assert f"Tuesday, {(monday + timedelta(days=1)).strftime('%d %B')} at 14:00" in response
    assert f"Monday, {monday.strftime('%d %B')} at 14:00" not in response
    assert f"Wednesday, {(monday + timedelta(days=2)).strftime('%d %B')} at 14:00" not in response


@pytest.mark.parametrize(
    "inclusive,expected",
    [(True, ("14:00", "15:00")), (False, ("15:00",))],
)
def test_combined_time_window_respects_its_start_boundary(inclusive, expected):
    start_date = _next_weekday()
    config, intent = _config(start_date, start_date)
    intent["alternatives"] = [{
        "earliest_time": "14:00",
        "earliest_inclusive": inclusive,
    }]
    calendar = MagicMock()
    calendar.find_available_slots.return_value = [
        Slot(start_date, time(hour), "Main clinic") for hour in (13, 14, 15)
    ]

    response = check_availability_range(config, intent, lambda _name: calendar)

    for selected in expected:
        assert f" at {selected}" in response
    assert " at 13:00" not in response
    if not inclusive:
        assert " at 14:00" not in response


def test_structured_alternatives_allow_multiple_times_and_honor_requested_count():
    intent = {
        "alternatives": [
            {"exact_time": "10:00"},
            {"weekdays": ["tuesday"], "exact_time": "14:00"},
        ]
    }

    result = availability_range_with_time_constraints(
        intent, "Next five appointments where 10am is available or 2pm on Tuesdays", [],
    )

    assert result["alternatives"] == intent["alternatives"]
    assert result["limit"] == 5


def test_spelled_out_limit_above_cap_is_not_silently_truncated():
    config, intent = _config(_next_weekday(), _next_weekday())
    constrained = availability_range_with_time_constraints(intent, "Next eleven appointments", [])
    with pytest.raises(ValueError, match="1 and 10"):
        check_availability_range(config, constrained, MagicMock())


def test_structured_alternatives_do_not_silently_drop_a_requested_time():
    with pytest.raises(ValueError, match="clarify"):
        availability_range_with_time_constraints(
            {"alternatives": [{"exact_time": "10:00"}]},
            "10am or 2pm on Tuesdays",
            [],
        )


def test_structured_filters_are_preserved_after_a_service_question():
    history = [
        {"role": "user", "content": "The next five 10am appointments or 2pm on Tuesdays"},
        {"role": "assistant", "content": "Which service would you like?"},
    ]
    alternatives = [
        {"exact_time": "10:00"},
        {"weekdays": ["tuesday"], "exact_time": "14:00"},
    ]
    result = availability_range_with_time_constraints(
        {"alternatives": alternatives}, "Initial evaluation", history,
    )
    assert result["alternatives"] == alternatives
    assert result["limit"] == 5
    with pytest.raises(ValueError, match="clarify"):
        availability_range_with_time_constraints(
            {"alternatives": [{"exact_time": "10:00"}]}, "Initial evaluation", history,
        )


@pytest.mark.parametrize("message,alternatives", [
    ("From 2pm onwards", [{"exact_time": "14:00"}]),
    ("After 2pm", [{"earliest_time": "14:00", "earliest_inclusive": True}]),
    ("Between 10am and 2pm", [{"exact_time": "10:00"}, {"exact_time": "14:00"}]),
    ("10am or 2pm on Tuesdays", [{"exact_time": "10:00"}, {"exact_time": "14:00"}]),
    ("10am or 2pm on Tuesdays", [
        {"weekdays": ["tuesday"], "exact_time": "10:00"}, {"exact_time": "14:00"},
    ]),
    ("10am or 2pm on Tuesdays", [
        {"weekdays": ["tuesday"], "exact_time": "10:00"},
        {"weekdays": ["tuesday"], "exact_time": "14:00"},
    ]),
    ("Next five appointments where 10am is available or 2pm on Tuesdays", [
        {"weekdays": ["tuesday"], "exact_time": "10:00"}, {"exact_time": "14:00"},
    ]),
    ("Tuesday mornings", [{"weekdays": ["tuesday"]}]),
])
def test_missing_structured_constraints_require_clarification(message, alternatives):
    with pytest.raises(ValueError, match="clarify"):
        availability_range_with_time_constraints({"alternatives": alternatives}, message, [])


def test_weekday_cannot_be_dropped_when_the_model_omits_alternatives():
    with pytest.raises(ValueError, match="weekdays"):
        availability_range_with_time_constraints({}, "Any 10am appointments on Tuesdays?", [])


def test_from_two_onwards_is_accepted_as_an_inclusive_window():
    alternatives = [{"earliest_time": "14:00", "earliest_inclusive": True}]
    result = availability_range_with_time_constraints(
        {"alternatives": alternatives}, "From 2pm onwards", [],
    )
    assert result["alternatives"] == alternatives


def test_structured_date_windows_and_no_matches():
    monday = _next_weekday()
    tuesday = monday + timedelta(days=1)
    config, intent = _config(monday, tuesday)
    intent["alternatives"] = [
        {"start_date": tuesday.isoformat(), "exact_time": "10:00"},
        {"end_date": monday.isoformat(), "exact_time": "14:00"},
    ]
    calendar = MagicMock()
    calendar.find_available_slots.return_value = [
        Slot(monday, time(10), "Main clinic"),
        Slot(tuesday, time(14), "Main clinic"),
    ]
    response = check_availability_range(config, intent, lambda _name: calendar)
    assert "couldn't find" in response
    assert "\n- " not in response


@pytest.mark.parametrize("inclusive,expected", [(True, True), (False, False)])
def test_combined_time_window_respects_its_end_boundary(inclusive, expected):
    start_date = _next_weekday()
    config, intent = _config(start_date, start_date)
    intent["alternatives"] = [{"latest_time": "14:00", "latest_inclusive": inclusive}]
    calendar = MagicMock()
    calendar.find_available_slots.return_value = [Slot(start_date, time(14), "Main clinic")]
    response = check_availability_range(config, intent, lambda _name: calendar)
    assert ("\n- " in response) is expected


def test_next_available_without_dates_searches_three_months(monkeypatch):
    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2027, 1, 31, tzinfo=tz)

    monkeypatch.setattr("modules.booking.availability.datetime", FixedDatetime)
    config, intent = _config(_next_weekday(), _next_weekday())
    del intent["start_date"], intent["end_date"]
    intent["next_available"] = True
    calendar = MagicMock()
    calendar.find_available_slots.return_value = []
    check_availability_range(config, intent, lambda _name: calendar)
    arguments = calendar.find_available_slots.call_args.kwargs
    assert arguments["start_date"] == date(2027, 1, 31)
    assert arguments["end_date"] == date(2027, 4, 30)


@pytest.mark.parametrize("alternatives", [
    [],
    [{}],
    [{"weekdays": ["funday"]}],
    [{"exact_time": "10:00", "earliest_time": "14:00"}],
    [{"weekdays": ["tuesday"], "unknown_filter": "x"}],
])
def test_invalid_combined_filters_never_return_unfiltered_slots(alternatives):
    start_date = _next_weekday()
    config, intent = _config(start_date, start_date)
    intent["alternatives"] = alternatives

    with pytest.raises(ValueError):
        check_availability_range(config, intent, MagicMock())


@pytest.mark.parametrize("limit", [0, 11, -1, True, "5"])
def test_invalid_result_limit_is_rejected(limit):
    start_date = _next_weekday()
    config, intent = _config(start_date, start_date)
    intent["limit"] = limit

    with pytest.raises(ValueError, match="1 and 10"):
        check_availability_range(config, intent, MagicMock())


def test_check_availability_range_accepts_three_calendar_months():
    start_date = date(2027, 1, 31)
    config, intent = _config(start_date, date(2027, 4, 30))
    calendar = MagicMock()
    calendar.find_available_slots.return_value = []

    check_availability_range(config, intent, lambda _name: calendar)

    calendar.find_available_slots.assert_called_once()


def test_check_availability_range_rejects_more_than_three_calendar_months():
    start_date = date(2027, 1, 31)
    config, intent = _config(start_date, date(2027, 5, 1))
    calendar_factory = MagicMock()

    with pytest.raises(ValueError, match="up to 3 calendar months"):
        check_availability_range(config, intent, calendar_factory)

    calendar_factory.assert_not_called()


def test_check_availability_range_reports_no_open_slots():
    start_date = _next_weekday()
    config, intent = _config(start_date, start_date)
    calendar = MagicMock()
    calendar.find_available_slots.return_value = []

    response = check_availability_range(config, intent, lambda _name: calendar)

    assert "couldn't find an available Initial evaluation appointment" in response


def test_check_availability_range_omits_consultant_reserved_times():
    start_date = _next_weekday()
    thursday = start_date + timedelta(days=3)
    config, intent = _config(start_date, start_date + timedelta(days=6))
    config["booking"]["consultants"] = [{
        "name": "Consultant Sarah",
        "calendar_id": "sarah@calendar",
    }]
    calendar = MagicMock()
    calendar.find_available_slots.return_value = [
        Slot(thursday, time(12), "Main clinic"),
        Slot(thursday, time(13), "Main clinic"),
    ]

    response = check_availability_range(config, intent, lambda _name: calendar)

    assert "Thursday, " in response
    assert "13:00 with Consultant Sarah" in response
    assert "12:00" not in response


def test_check_availability_range_limits_reply_to_ten_options():
    start_date = _next_weekday()
    config, intent = _config(start_date, start_date + timedelta(days=30))
    calendar = MagicMock()
    slots = [
        Slot(start_date + timedelta(days=day), time(10), "Main clinic")
        for day in range(20)
    ]
    calendar.find_available_slots.return_value = slots

    response = check_availability_range(config, intent, lambda _name: calendar)

    assert response.count("\n- ") == 10
    assert "more available times" in response


@pytest.fixture(autouse=False)
def _env(monkeypatch):
    monkeypatch.setenv("A", "a@cal")
    monkeypatch.setenv("B", "b@cal")


def _slot_config():
    return {
        "client": {"timezone": "Asia/Singapore"},
        "booking": {
            "consultants": [
                {"name": "Consultant Sarah", "calendar_id_env": "A"},
                {"name": "Consultant Serena", "calendar_id_env": "B"},
            ],
            "business_hours": {"start": "08:00", "end": "18:00"},
            "services": [{"name": "Initial evaluation", "duration_minutes": 60, "price": 300}],
            "locations": [{"name": "Main Office", "days": ["monday"]}],
        },
    }


def _future_monday():
    from datetime import date, timedelta
    d = date.today() + timedelta(days=14)
    return d + timedelta(days=(7 - d.weekday()) % 7)


class _Cal:
    def __init__(self, free):
        self.free = free

    def is_slot_available(self, *_):
        return self.free


def test_slot_check_assigns_a_free_consultant_and_remembers_it(_env):
    from modules.booking.availability import check_slot_availability
    remembered = []
    intent = {"intent": "availability_check", "service": "Initial evaluation",
              "date": _future_monday().isoformat(), "time": "10:00"}
    reply = check_slot_availability(
        _slot_config(), intent,
        lambda name: _Cal(name == "Consultant Serena"),
        lambda checked, name: remembered.append((checked["location"], name)),
    )
    assert "is available at Main Office with Consultant Serena" in reply
    assert "isn't reserved yet" in reply
    assert remembered == [("Main Office", "Consultant Serena")]


def test_slot_check_reports_when_both_consultants_are_busy(_env):
    from modules.booking.availability import check_slot_availability
    intent = {"service": "Initial evaluation", "date": _future_monday().isoformat(), "time": "10:00"}
    reply = check_slot_availability(_slot_config(), intent, lambda name: _Cal(False))
    assert "isn't available with either consultant" in reply


def test_slot_check_clearly_reports_selected_consultant_is_unavailable(_env):
    from modules.booking.availability import check_slot_availability
    booking_date = _future_monday()
    intent = {
        "service": "Initial evaluation",
        "date": booking_date.isoformat(),
        "time": "10:00",
        "consultant": "Consultant Sarah",
    }

    reply = check_slot_availability(_slot_config(), intent, lambda name: _Cal(False))

    assert reply.startswith("Consultant Sarah is unavailable for Initial evaluation on ")
    assert booking_date.strftime("%B") in reply
    assert "at 10:00 at Main Office" in reply
    assert "What other date and time would work?" in reply
    assert "already booked" not in reply


def test_slot_check_reports_unavailability_without_a_configured_consultant():
    from modules.booking.availability import check_slot_availability
    booking_date = _future_monday()
    config = _slot_config()
    config["booking"].pop("consultants")
    intent = {"service": "Initial evaluation", "date": booking_date.isoformat(), "time": "10:00"}

    reply = check_slot_availability(config, intent, lambda name: _Cal(False))

    assert reply.startswith("The requested Initial evaluation on ")
    assert "is unavailable at Main Office" in reply
    assert "already booked" not in reply


def test_whatsapp_prompt_has_availability_check_and_lookup():
    from core.ai import build_system_prompt
    prompt = build_system_prompt(
        {"client": {"name": "T"}, "modules": {"booking": True},
         "booking": {"services": [{"name": "A", "price": 1, "duration_minutes": 60}],
                     "locations": [{"name": "M", "address": "x", "days": ["monday"]}],
                     "business_hours": {"start": "08:00", "end": "18:00"}}},
        "knowledge",
    )
    assert '"intent": "availability_check"' in prompt
    assert "WHATSAPP APPOINTMENT LOOKUPS" in prompt


def test_slash_shorthand_and_negated_time_are_understood():
    from modules.booking.availability import _mentioned_times
    text = "No need to be 10am, is there other time slots on 28 December ? Like 9am or 1/2/3pm ?"
    assert _mentioned_times(text) == {"09:00", "13:00", "14:00", "15:00"}


def test_several_requested_times_become_alternatives():
    from modules.booking.availability import availability_range_with_time_constraints as f
    intent = {"intent": "availability_range_check", "start_date": "2026-12-28", "end_date": "2026-12-28"}
    out = f(intent, "No need to be 10am, any slots on 28 December? Like 9am or 1/2/3pm ?", [])
    assert out["alternatives"] == [{"exact_time": t} for t in ("09:00", "13:00", "14:00", "15:00")]
