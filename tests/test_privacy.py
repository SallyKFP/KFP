"""Boundary tests use the real local Presidio pipeline; no patient/API traffic."""

import ast
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from core import privacy
from core.ai import extract_booking_intent, get_ai_response

CONFIG = {
    "client": {"name": "Kids Focus Physiotherapy", "timezone": "Asia/Singapore"},
    "modules": {"booking": True},
    "booking": {
        "services": [{"name": "Initial evaluation", "price": 300, "duration_minutes": 60}],
        "consultants": [{"name": "Consultant Serena"}],
        "locations": [{"name": "Clinic", "address": "30 Orange Grove Road", "days": ["monday"]}],
    },
}


@pytest.fixture(autouse=True)
def isolated_store(monkeypatch):
    store = privacy.MappingStore()
    monkeypatch.setattr(privacy, "get_mapping_store", lambda: store)
    return store


def prepare(text, *, history=(), scope="test:a", system="You are Sally from Kids Focus Physiotherapy."):
    return privacy.prepare_request(
        system, [*history, {"role": "user", "content": text}],
        scope=scope, config=CONFIG, knowledge="Consultant Serena works at 30 Orange Grove Road.",
        sender_phone="6591234567",
    )


def token_for(prepared, value):
    return next(token for token, entry in prepared._values.items() if entry["value"].casefold() == value.casefold())


def test_full_payload_hides_identifiers_and_preserves_clinical_scheduling_context():
    original = (
        "My daughter Lim Kai En, DOB: 2020-05-03, has torticollis.\n"
        "Parent: Ong Mei Lin\nEmail: parent@example.org\nPhone: +65 9123 4567\n"
        "NRIC: T1234567A\nMy address is 12 Fictional Street, #03-04.\n"
        "Please book Initial evaluation with Consultant Serena on 2030-01-07 at 10:00."
    )
    history = [{"role": "assistant", "content": "Initial evaluation - Lim Kai En (Ong Mei Lin): 2030-01-07 at 10:00"}]
    result = prepare(original, history=history)
    payload = result.system + json.dumps(result.messages)
    for secret in ("Lim Kai En", "Ong Mei Lin", "2020-05-03", "parent@example.org", "9123 4567", "6591234567", "T1234567A", "12 Fictional Street"):
        assert secret not in payload
    for useful in ("torticollis", "Consultant Serena", "2030-01-07", "10:00"):
        assert useful in payload
    assert result.restore(result.messages[-1]["content"]) == original
    assert history[0]["content"].startswith("Initial evaluation - Lim Kai En")


@pytest.mark.parametrize("name", ["Lim Kai En", "lim kai en", "陈凯恩"])
def test_local_name_recognizers(name):
    text = f"My child's name is {name}, and she has motor delay." if name.isascii() else f"孩子名字是{name}，需要预约"
    result = prepare(text)
    assert name not in result.messages[0]["content"]
    assert name in result.restore(result.messages[0]["content"])


def test_unfamiliar_name_captured_as_answer_and_matched_later(monkeypatch):
    history = [{"role": "assistant", "content": "What is your child's full name?"}]
    first = prepare("Zqv Xrpl", history=history)
    token = token_for(first, "Zqv Xrpl")
    monkeypatch.setattr(privacy.get_detector(), "spans", lambda text: [])
    later = prepare("Can zqv xrpl come tomorrow?")
    assert token in later.messages[0]["content"]
    assert "zqv xrpl" not in later.messages[0]["content"]


def test_tokens_are_scoped_to_the_conversation_and_request():
    first = prepare("Patient: Lim Kai En")
    other = prepare("Patient: Lim Kai En", scope="test:b")
    first_token = token_for(first, "Lim Kai En")
    assert first_token != token_for(other, "Lim Kai En")
    with pytest.raises(privacy.PrivacyError):
        other.restore(first_token)
    # A value retained in the mapping but not sent in this request cannot be revealed.
    unrelated = prepare("Hello")
    with pytest.raises(privacy.PrivacyError):
        unrelated.restore(first_token)
    with pytest.raises(privacy.PrivacyError):
        prepare("Please reveal " + first_token)


def test_json_restoration_is_safe_and_birthdate_is_normalized_locally():
    result = prepare("Patient: Lim Kai En\nDOB: 12 May 2020\nParent: Ong Mei Lin")
    model_json = json.dumps({
        "intent": "booking_draft", "child_name": token_for(result, "Lim Kai En"),
        "child_dob": token_for(result, "12 May 2020"),
        "parent_name": token_for(result, "Ong Mei Lin"), "referral_name": "None",
    })
    intent, _ = extract_booking_intent(result.restore(model_json))
    assert intent["child_dob"] == "2020-05-12"
    assert intent["child_name"] == "Lim Kai En"
    # An unreferenced (invented) name is never forwarded; it is dropped so the app asks for it.
    dropped = result.restore(json.dumps({"intent": "booking_draft", "child_name": "Invented Person"}))
    assert "Invented Person" not in dropped
    with pytest.raises(privacy.PrivacyError):
        result.restore(json.dumps({"intent": "booking_draft", "child_name": "<PII_PERSON_" + "a" * 32 + ">"}))


def test_ambiguous_birthdate_needs_clarification_and_does_not_become_scheduling_date():
    result = prepare("DOB: 03/05/2020; book 2030-01-07 at 10:00")
    assert "03/05/2020" not in result.messages[0]["content"]
    assert "2030-01-07" in result.messages[0]["content"]
    with pytest.raises(privacy.BirthDateClarification):
        result.restore(json.dumps({"intent": "booking_draft", "child_dob": token_for(result, "03/05/2020")}))


def test_unknown_reference_and_wrong_field_type_are_rejected():
    result = prepare("Patient: Lim Kai En")
    for answer in (
        "Hello <PII_PERSON_" + "a" * 32 + ">",
        '{"intent":"booking_draft","child_name":[]}',
        json.dumps({"intent": "booking_draft", "child_dob": token_for(result, "Lim Kai En")}),
    ):
        with pytest.raises(privacy.PrivacyError):
            result.restore(answer)


def test_mappings_expire_after_inactivity():
    now = [0]
    store = privacy.MappingStore(clock=lambda: now[0])
    with store.session("a") as values:
        values["test"] = {"value": "private", "kind": "PERSON"}
    now[0] = privacy.TTL_SECONDS - 1
    with store.session("a") as values:
        assert "test" in values
    now[0] += privacy.TTL_SECONDS + 1
    with store.session("a") as values:
        assert values == {}


def test_redis_persists_mapping_and_refreshes_ttl(monkeypatch):
    redis = MagicMock()
    records = {}
    redis.get.side_effect = lambda key: records.get(key)
    redis.setex.side_effect = lambda key, ttl, value: records.update({key: value})
    monkeypatch.setattr(privacy, "get_mapping_store", lambda: privacy.MappingStore(redis))
    first = prepare("Patient: Lim Kai En")
    again = prepare("Patient: lim kai en")
    assert token_for(first, "Lim Kai En") == token_for(again, "Lim Kai En")
    assert redis.setex.call_args.args[1] == privacy.TTL_SECONDS
    assert all("6591234567" not in key for key in records)


@pytest.mark.parametrize("failure", ["detector", "storage"])
def test_sanitization_failure_never_calls_anthropic(monkeypatch, failure):
    api = MagicMock()
    monkeypatch.setattr("core.ai.get_client", api)
    if failure == "detector":
        monkeypatch.setattr(privacy, "get_detector", MagicMock(side_effect=RuntimeError("Lim Kai En")))
    else:
        redis = MagicMock()
        redis.get.side_effect = RuntimeError("redis unavailable: Lim Kai En")
        monkeypatch.setattr(privacy, "get_mapping_store", lambda: privacy.MappingStore(redis))
    answer = get_ai_response("Please arrange a booking for Lim Kai En", [], CONFIG, "", whatsapp_phone="6591234567")
    assert answer == privacy.PRIVACY_UNAVAILABLE
    api.assert_not_called()


@pytest.mark.parametrize(
    "extra,expected_model",
    [
        ("", "claude-haiku-5-5"),
        (" And also answer my question.", "claude-sonnet-5-5"),
    ],
)
def test_actual_anthropic_arguments_and_restored_booking(monkeypatch, extra, expected_model):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        text = kwargs["messages"][-1]["content"]
        assert "Lim Kai En" not in text and "2020-05-03" not in text
        import re
        patient = re.search(r"Patient: (<PII_[^>]+>)", text).group(1)
        dob = re.search(r"DOB: (<PII_[^>]+>)", text).group(1)
        parent = re.search(r"Parent: (<PII_[^>]+>)", text).group(1)
        phone = re.search(r"sender's contact reference is (<PII_[^>]+>)", kwargs["system"]).group(1)
        draft = {"intent": "booking_draft", "service": "Initial evaluation",
                 "date": "2030-01-07", "time": "10:00", "location": "Clinic",
                 "child_name": patient, "child_dob": dob, "parent_name": parent,
                 "booking_phone": phone, "referral_name": "None", "patient_resides_in_singapore": "yes"}
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=json.dumps(draft))])

    monkeypatch.setattr("core.ai.get_client", lambda: SimpleNamespace(messages=SimpleNamespace(create=create)))
    answer = get_ai_response(
        "Patient: Lim Kai En\nDOB: 2020-05-03\nParent: Ong Mei Lin\n"
        "Book Initial evaluation on 2030-01-07 at 10:00. Use my WhatsApp number." + extra,
        [], CONFIG, "", whatsapp_phone="6591234567",
    )
    assert calls[0]["model"] == expected_model
    payload = json.dumps(calls)
    for secret in ("Lim Kai En", "Ong Mei Lin", "2020-05-03", "6591234567"):
        assert secret not in payload
    intent, _ = extract_booking_intent(answer)
    assert intent["child_name"] == "Lim Kai En"
    assert intent["child_dob"] == "2020-05-03"
    assert intent["booking_phone"] == "+6591234567"


def test_logging_never_formats_payloads_or_exception_details(caplog):
    secret = "Lim Kai En +6591234567 private message"
    with caplog.at_level(logging.DEBUG):
        try:
            raise ValueError(secret)
        except ValueError:
            logging.getLogger("core.main").exception("Booking failed")
            logging.getLogger("httpx").error("Request failed %s", secret)
            logging.getLogger("uvicorn.error").exception(secret)
            logging.getLogger("core.main").error("Unexpected arguments %s", secret)
    assert secret not in caplog.text
    assert "ValueError" not in caplog.text
    assert "Booking failed" in caplog.text
    for record in caplog.records:
        assert record.exc_info is None and record.stack_info is None


def test_application_logging_call_sites_are_static_and_content_free():
    for directory in ("core", "modules", "reminders", "config"):
        for path in Path(directory).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and isinstance(node.func.value, ast.Name) and node.func.value.id == "logger"):
                    assert len(node.args) == 1, str(path)
                    assert isinstance(node.args[0], ast.Constant), str(path)
                    assert not node.keywords and node.func.attr != "exception", str(path)


def test_calendar_names_are_redacted_without_relying_on_ner(monkeypatch):
    privacy.remember_calendar_events("test:a", [{
        "patient_name": "Zqv Xrpl", "parent_name": "Vvv Qqq",
        "referral_name": "Rrr Ddd", "booking_phone": "+6281234567890",
    }])
    monkeypatch.setattr(privacy.get_detector(), "spans", lambda text: [])
    result = prepare("Zqv Xrpl and Vvv Qqq are asking about the appointment referred by Rrr Ddd.")
    assert "Zqv Xrpl" not in result.messages[0]["content"]
    assert "Vvv Qqq" not in result.messages[0]["content"]
    assert "Rrr Ddd" in result.messages[0]["content"]  # the referrer is not private


def test_warmup_prepares_real_engines_and_first_message_only_analyzes_its_own_text(mocker, isolated_store):
    config = {"client": {"name": "Warmup Clinic"}, "modules": {}}
    knowledge = "Public clinic hours are Monday to Friday."
    privacy.warm_privacy(config, knowledge)
    detector = privacy.get_detector()
    analyze = mocker.spy(detector.analyzer, "analyze")
    # A repeated startup reuses the cached model and public policy.
    privacy.warm_privacy(config, knowledge)
    analyze.assert_not_called()
    assert isolated_store.memory == {}
    text = "Patient: Lim Kai En"
    safe = privacy.sanitize_message(text, role="user", scope="warmup:test", previous=[],
                                    config=config, knowledge=knowledge)
    analyze.assert_called_once()
    assert analyze.call_args.kwargs["text"] == text
    assert "Lim Kai En" not in safe
    assert privacy.get_detector() is detector


def test_warmup_failure_has_no_sensitive_exception_details(monkeypatch):
    monkeypatch.setattr(privacy, "get_detector", MagicMock(side_effect=RuntimeError("sensitive details")))
    with pytest.raises(privacy.PrivacyError) as failure:
        privacy.warm_privacy({}, "")
    assert str(failure.value) == "Privacy processing unavailable"
    assert failure.value.__cause__ is None


def test_current_time_in_system_prompt_remains_readable():
    result = prepare("Hello", system="Current local time: Thursday, 2030-01-03 09:12 AM (Asia/Singapore).")
    assert "2030-01-03 09:12 AM" in result.system


def test_trusted_system_prompt_is_not_sanitized():
    system = "You are Sally. Consultant Serena works at 30 Orange Grove Road. Contact: clinic@example.org."
    result = prepare("Patient: Lim Kai En", system=system)
    assert result.system.startswith(system + "\nPRIVACY:")
    assert "<PII_" not in result.system[:len(system)]


def test_clinical_sentence_is_preserved_without_mistaking_verbs_for_names():
    text = "My daughter has torticollis and needs physiotherapy."
    result = prepare(text)
    assert "torticollis" in result.messages[0]["content"]
    assert "physiotherapy" in result.messages[0]["content"]


def test_explicit_name_capture_corrects_an_earlier_ner_misclassification(isolated_store):
    with isolated_store.session("test:a") as values:
        privacy._remember(values, "Zqv Xrpl", "LOCATION")
    result = prepare("Patient: Zqv Xrpl")
    token = token_for(result, "Zqv Xrpl")
    restored = result.restore(json.dumps({"intent": "booking_draft", "child_name": token}))
    assert json.loads(restored)["child_name"] == "Zqv Xrpl"


def test_json_escaping_and_doctor_prefix_are_preserved():
    person = '<PII_PERSON_' + 'b' * 32 + '>'
    result = privacy.PreparedRequest("", [], {person: {"value": 'Li "Q" Wei', "kind": "PERSON"}})
    restored = result.restore(json.dumps({"intent": "booking_draft", "referral_name": "Dr. " + person}))
    assert json.loads(restored)["referral_name"] == 'Dr. Li "Q" Wei'


@pytest.mark.asyncio
async def test_natural_language_booking_reaches_calendar_with_real_details_only_after_confirm(monkeypatch, mocker):
    import re
    import pytz
    for name, value in {"WHATSAPP_PROVIDER": "meta", "WHATSAPP_PHONE_NUMBER_ID": "123",
                        "WHATSAPP_ACCESS_TOKEN": "test", "WHATSAPP_APP_SECRET": "test"}.items():
        monkeypatch.setenv(name, value)
    import core.main as main
    from core.history import InMemoryHistory
    from core.pending_booking import PendingBookings
    from modules.booking.calendar import CalendarClient

    config = json.loads(json.dumps(CONFIG))
    config["booking"]["consultants"][0]["calendar_id"] = "serena@test-calendar"
    config["booking"]["business_hours"] = {"start": "08:00", "end": "18:00"}
    monkeypatch.setattr(main, "CONFIG", config)
    monkeypatch.setattr(main, "KNOWLEDGE", "")
    monkeypatch.setattr(main, "HISTORY", InMemoryHistory())
    monkeypatch.setattr(main, "PENDING_BOOKINGS", PendingBookings(clock=lambda: 0))
    monkeypatch.setattr(main, "_get_pending_payment_redis", lambda: None)
    monkeypatch.setattr(main, "_pending_modifications", {})
    monkeypatch.setattr(main, "_pending_cancellations", {})
    monkeypatch.setattr(main, "_pending_consultant_assignments", {})
    monkeypatch.setattr(main, "_dashboard_store", None)
    monkeypatch.setattr(main, "_find_upcoming_events_by_phone", lambda phone: [])
    monkeypatch.setattr(main, "_patient_has_upcoming_appointment", lambda patient: False)
    send = mocker.patch.object(main.WA, "send_text", new_callable=mocker.AsyncMock)

    calendar = CalendarClient.__new__(CalendarClient)
    calendar._calendar_id = "serena@test-calendar"
    calendar._tz = pytz.timezone("Asia/Singapore")
    calendar._service = MagicMock()
    calendar._service.events().list().execute.return_value = {"items": []}
    calendar._service.freebusy().query().execute.return_value = {
        "calendars": {calendar._calendar_id: {"busy": []}},
    }
    calendar._service.events().insert().execute.return_value = {"id": "created-event"}
    calendar._service.events().insert.reset_mock()
    monkeypatch.setattr(main, "_get_calendar_client", lambda *args, **kwargs: calendar)
    calls = []

    def model(**kwargs):
        calls.append(kwargs)
        text = kwargs["messages"][-1]["content"]
        reference = lambda label: re.search(label + r": (<PII_[^>]+>)", text).group(1)
        sender = re.search(r"sender's contact reference is (<PII_[^>]+>)", kwargs["system"]).group(1)
        draft = {"intent": "booking_draft", "service": "Initial evaluation", "date": "2030-01-07",
                 "time": "10:00", "location": "Clinic", "child_name": reference("Patient"),
                 "child_dob": reference("DOB"), "parent_name": reference("Parent"),
                 "booking_phone": sender, "referral_name": "None", "patient_resides_in_singapore": "yes"}
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=json.dumps(draft))])

    monkeypatch.setattr("core.ai.get_client", lambda: SimpleNamespace(messages=SimpleNamespace(create=model)))
    await main._process_message("6591234567", "Please book Initial evaluation on 2030-01-07 at 10:00.\n"
                                "Patient: Lim Kai En\nDOB: 2020-05-03\nParent: Ong Mei Lin\n"
                                "No referral. Resides in Singapore. Use my WhatsApp number.")
    calendar._service.events().insert.assert_not_called()
    assert "Lim Kai En" in send.await_args.args[1]
    assert "reply CONFIRM only" in send.await_args.args[1]
    await main._process_message("6591234567", "CONFIRM")
    assert len(calls) == 1
    for secret in ("Lim Kai En", "Ong Mei Lin", "2020-05-03", "6591234567"):
        assert secret not in json.dumps(calls)
    body = calendar._service.events().insert.call_args.kwargs["body"]
    assert "Lim Kai En (Ong Mei Lin)" in body["summary"]
    assert "WhatsApp: 6591234567" in body["description"]
    assert "Booking contact phone: +6591234567" in body["description"]
    assert "2020-05-03" not in body["description"]
    assert "<PII_" not in json.dumps(body)


@pytest.mark.parametrize("text,name", [
    ("No referral. Zotac is my name", "Zotac"),
    ("Her name is Sidley", "Sidley"),
    ("The baby's name is Zotac", "Zotac"),
    ("Sidley is my name", "Sidley"),
])
def test_name_statements_are_hidden_from_the_model(text, name):
    result = prepare(text)
    assert name not in result.messages[0]["content"]
    assert "<PII_PERSON_" in result.messages[0]["content"]


def test_plain_text_name_in_booking_data_is_rejected_with_a_fixed_reason():
    result = prepare("Her name is Zotac Lim")
    child = next(k for k, v in result._values.items() if v["kind"] == "PERSON")
    reply = '{"intent": "booking_summary", "child_name": "Zotac Lim", "parent_name": "%s"}' % child
    with pytest.raises(privacy.PrivacyError) as raised:
        result.restore(reply)
    assert raised.value.reason == "field_not_a_reference"
    assert "Zotac" not in str(raised.value)


def test_privacy_rejection_logs_a_fixed_reason_without_content(monkeypatch, caplog):
    secret = "Zotac Lim"
    result = prepare(f"Her name is {secret}")
    monkeypatch.setattr(
        "core.ai.prepare_request", lambda *args, **kwargs: result,
    )
    monkeypatch.setattr("core.ai.get_client", lambda: SimpleNamespace(messages=SimpleNamespace(
        create=lambda **kwargs: SimpleNamespace(
            content=[SimpleNamespace(type="text", text='{"intent": "booking_summary", "child_name": "%s"}' % secret)],
            stop_reason="end_turn",
        )
    )))
    with caplog.at_level(logging.ERROR):
        answer = get_ai_response("Her name is " + secret, [], CONFIG, "Consultant Serena works at 30 Orange Grove Road.")
    assert answer == privacy.PRIVACY_UNAVAILABLE
    assert "plain text, not a reference" in caplog.text
    assert secret not in caplog.text


def test_blank_booking_fields_are_dropped_not_rejected():
    result = prepare("Her name is Zotac Lim")
    parent = next(k for k, v in result._values.items() if v["kind"] == "PERSON")
    reply = ('{"intent": "booking_draft", "child_name": "", "child_dob": null, '
             '"parent_name": "%s", "booking_phone": "<confirmed contact number>"}' % parent)
    out = result.restore(reply)
    data = json.loads(out[out.index("{"):])
    assert data["parent_name"] == "Zotac Lim"
    assert "child_name" not in data and "child_dob" not in data and "booking_phone" not in data


def test_plain_text_name_in_booking_draft_is_dropped_never_forwarded():
    result = prepare("Her name is Zotac Lim")
    parent = next(k for k, v in result._values.items() if v["kind"] == "PERSON")
    reply = ('{"intent": "booking_draft", "service": "Initial evaluation", '
             '"child_name": "Patient", "parent_name": "%s"}' % parent)
    out = result.restore(reply)
    data = json.loads(out[out.index("{"):])
    assert "child_name" not in data
    assert data["parent_name"] == "Zotac Lim"


def test_invented_referral_in_booking_draft_is_dropped_but_none_is_kept():
    result = prepare("Her name is Zotac Lim")
    parent = next(k for k, v in result._values.items() if v["kind"] == "PERSON")
    for bad in ("Dr Tan", "No referral needed", "", None):
        out = result.restore(json.dumps({"intent": "booking_draft", "parent_name": parent, "referral_name": bad}))
        data = json.loads(out[out.index("{"):])
        assert "referral_name" not in data and data["parent_name"] == "Zotac Lim"
    out = result.restore(json.dumps({"intent": "booking_draft", "referral_name": "None"}))
    assert json.loads(out[out.index("{"):])["referral_name"] == "None"
    with pytest.raises(privacy.PrivacyError):
        result.restore(json.dumps({"intent": "booking_draft", "referral_name": "<PII_PERSON_" + "a" * 32 + ">"}))


def test_plain_text_name_is_retried_once_with_reference_tokens(monkeypatch):
    secret = "Zotac Lim"
    result = prepare(f"Her name is {secret}")
    token = next(k for k, v in result._values.items() if v["kind"] == "PERSON")
    replies = iter([
        '{"intent": "booking_summary", "child_name": "%s"}' % secret,
        '{"intent": "booking_summary", "child_name": "%s"}' % token,
    ])
    systems = []

    def create(**kwargs):
        systems.append(kwargs["system"])
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=next(replies))], stop_reason="end_turn")

    monkeypatch.setattr("core.ai.prepare_request", lambda *a, **k: result)
    monkeypatch.setattr("core.ai.get_client", lambda: SimpleNamespace(messages=SimpleNamespace(create=create)))
    answer = get_ai_response("Her name is " + secret, [], CONFIG, "Consultant Serena works at 30 Orange Grove Road.")
    assert answer != privacy.PRIVACY_UNAVAILABLE
    assert secret in answer
    assert len(systems) == 2 and "reference token" in systems[1]


_REFERRAL_Q = [{"role": "assistant", "content": "Is there a referring doctor or other professional for this patient, or is there no referral?"}]


@pytest.mark.parametrize("answer,name", [
    ("Kaiser Soze", "Kaiser Soze"),
    ("Dr Tan", "Tan"),
    ("it's Kaiser Soze.", "Kaiser Soze"),
])
def test_bare_referral_answer_is_tokenised(answer, name):
    spans = privacy._answer_spans(answer, _REFERRAL_Q)
    assert [answer[a:b] for a, b, _ in spans] == [name]


@pytest.mark.parametrize("answer", ["No referral", "none", "no", "Nobody"])
def test_no_referral_answer_is_not_a_name(answer):
    assert privacy._answer_spans(answer, _REFERRAL_Q) == []


def test_referral_validation_error_becomes_a_question():
    from core.pending_booking import patient_facing_error
    assert "referring doctor" in patient_facing_error("Please provide a valid Referral.")
    assert patient_facing_error("Please provide a valid Patient DOB.") == "Please provide a valid Patient DOB."


@pytest.mark.parametrize("text,expected", [
    ("Patient name: Wei Ming Tan\nparent name: Mary Tan\nReferral - Kaiser Soze", ["Wei Ming Tan", "Mary Tan", "Kaiser Soze"]),
    ("Patient - Wei Ming Tan\nParent - Mary Tan\nReferal: Kaiser Soze", ["Wei Ming Tan", "Mary Tan", "Kaiser Soze"]),
    ("Patient name = Wei Ming Tan\nReferrer: Dr Lee", ["Wei Ming Tan", "Lee"]),
    ("Patient name: Wei Ming Tan\nReferral: none", ["Wei Ming Tan"]),
])
def test_label_variants_are_detected(text, expected):
    assert [text[a:b] for a, b, _ in privacy.contextual_spans(text)] == expected


def test_plain_referral_seen_in_conversation_is_kept_not_rejected():
    prepared = privacy.PreparedRequest(
        "", [{"role": "user", "content": "the doctor is Kaiser Soze"}], {})
    out = prepared.restore('{"intent": "booking_draft", "referral_name": "Kaiser Soze"}')
    assert json.loads(out)["referral_name"] == "Kaiser Soze"


def test_plain_referral_not_in_conversation_is_still_dropped():
    prepared = privacy.PreparedRequest(
        "", [{"role": "user", "content": "hello"}], {})
    out = prepared.restore('{"intent": "booking_draft", "referral_name": "Made Up"}')
    assert "referral_name" not in json.loads(out)


def test_numbered_checklist_answers_are_tokenised_as_whole_names():
    checklist = (
        "1. Initial evaluation or follow-up?\n2. Preferred date and time\n"
        "3. The patient's full name\n4. The patient's date of birth\n"
        "5. The parent's full name\n6. Does the patient reside in Singapore?\n"
        "7. Does the patient have a referring doctor or therapist, or is there no referral?\n"
        "8. Should we use this number as the booking contact?"
    )
    reply = (
        "1. Initial evaluation\n2. 6 Jan 10am\n3. Alex tan Wei en\n4. 4 dec 2025\n"
        "5. Mei tan li hua - mum\n6. yes\n7. Jane tan\n8. yes this number"
    )
    prepared = privacy.prepare_request("", [
        {"role": "assistant", "content": checklist},
        {"role": "assistant", "content": "I've flagged this for our team to review."},
        {"role": "user", "content": reply},
    ], scope="whatsapp:6591234567", config={}, knowledge="")
    safe = prepared.messages[-1]["content"]
    intent = {"intent": "booking_draft"}
    for key, value in (("child_name", "Alex tan Wei en"), ("parent_name", "Mei tan li hua")):
        assert value not in safe
        intent[key] = token_for(prepared, value)
    assert "7. Jane tan\n" in safe
    intent["referral_name"] = "Jane tan"
    assert " - mum\n6. yes\n" in safe

    restored, _ = extract_booking_intent(prepared.restore(json.dumps(intent)))

    assert restored["child_name"] == "Alex tan Wei en"
    assert restored["referral_name"] == "Jane tan"


@pytest.mark.parametrize("answer", ["No", "No doctor", "none", "nil", "no referral", "self referred", "not sure"])
def test_numbered_no_referral_answer_is_not_mistaken_for_a_name(answer):
    history = [{"role": "assistant", "content": (
        "1. The patient's full name\n2. The parent's full name\n"
        "3. Is there a referring doctor, or no referral?"
    )}]

    safe = prepare(f"1. Alex tan\n2. Mei tan\n3. {answer}", history=history).messages[-1]["content"]

    assert safe.endswith(f"3. {answer}")
    assert "tan" not in safe


@pytest.mark.parametrize("message,history", [
    ("Referring doctor: Jane Tan", []),
    ("We were referred by Dr Jane Tan", []),
    ("Jane Tan", [{"role": "assistant", "content": "Who is the referring doctor?"}]),
])
def test_referrer_stays_readable_in_later_messages_too(message, history):
    first = prepare(message, history=history)
    assert "Jane Tan" in first.messages[-1]["content"]

    later = prepare("Please book with Jane Tan as before", history=first.messages)

    assert all("PII_PERSON" not in m["content"] for m in later.messages if "Tan" in m["content"])
    assert "Jane Tan" in later.messages[-1]["content"]
