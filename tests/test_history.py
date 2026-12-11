import pytest
import json
from unittest.mock import MagicMock
from core.history import InMemoryHistory, MessageRevoked, RedisHistory, get_history
from core import privacy

MAX = 20


@pytest.fixture(autouse=True)
def private_map(monkeypatch):
    store = privacy.MappingStore()
    monkeypatch.setattr(privacy, "get_mapping_store", lambda: store)
    return store

def test_in_memory_add_and_get():
    h = InMemoryHistory()
    h.add("phone1", "user", "hello")
    h.add("phone1", "assistant", "hi")
    msgs = h.get("phone1")
    assert len(msgs) == 2
    assert msgs[0] == {"role": "user", "content": "hello"}
    assert msgs[1] == {"role": "assistant", "content": "hi"}

def test_in_memory_max_messages():
    h = InMemoryHistory(max_messages=MAX)
    for i in range(25):
        h.add("phone1", "user", f"msg {i}")
    assert len(h.get("phone1")) == MAX


@pytest.mark.parametrize("backend", ["memory", "redis"])
def test_default_history_retains_latest_50_messages(backend, monkeypatch):
    detector = MagicMock()
    detector.public_values.return_value = set()
    detector.spans.return_value = []
    monkeypatch.setattr(privacy, "get_detector", lambda: detector)
    if backend == "redis":
        records = {}
        redis = MagicMock()
        redis.get.side_effect = lambda key: records.get(key)
        redis.setex.side_effect = lambda key, ttl, value: records.update({key: value})
        monkeypatch.setattr("redis.from_url", lambda *args, **kwargs: redis)
        history = RedisHistory("redis://test")
    else:
        history = InMemoryHistory()

    for i in range(51):
        history.add("phone1", "user" if i % 2 == 0 else "assistant", f"message {i}")

    messages = history.get("phone1")
    assert len(messages) == 50
    assert messages[0] == {"role": "assistant", "content": "message 1"}
    assert messages[-1] == {"role": "user", "content": "message 50"}


@pytest.mark.parametrize("backend", ["memory", "redis"])
def test_revoking_message_removes_only_matching_history_and_blocks_late_delivery(backend, monkeypatch):
    detector = MagicMock()
    detector.public_values.return_value = set()
    detector.spans.return_value = []
    monkeypatch.setattr(privacy, "get_detector", lambda: detector)
    if backend == "redis":
        records = {}
        redis = MagicMock()
        redis.get.side_effect = lambda key: records.get(key)
        redis.mget.side_effect = lambda keys: [records.get(key) for key in keys]
        redis.setex.side_effect = lambda key, ttl, value: records.update({key: value})
        redis.ttl.side_effect = lambda key: 100 if key in records else -2
        monkeypatch.setattr("redis.from_url", lambda *args, **kwargs: redis)
        history = RedisHistory("redis://test")
    else:
        history = InMemoryHistory()

    history.add("phone1", "user", "first", message_id="first-id")
    history.add("phone1", "assistant", "reply")
    history.add("phone1", "user", "second", message_id="second-id")
    history.add("phone2", "user", "other chat", message_id="first-id")
    history.revoke("phone1", "first-id")
    history.revoke("phone1", "first-id")
    assert history.get("phone1") == [
        {"role": "assistant", "content": "reply"},
        {"role": "user", "content": "second"},
    ]
    assert history.get("phone2") == [{"role": "user", "content": "other chat"}]
    with pytest.raises(MessageRevoked):
        history.add("phone1", "user", "first", message_id="first-id")
    history.revoke("phone1", "early-id")
    with pytest.raises(MessageRevoked):
        history.add("phone1", "user", "late delivery", message_id="early-id")


def test_redis_revocation_hides_message_if_history_rewrite_fails(monkeypatch):
    records = {}
    redis = MagicMock()
    redis.get.side_effect = lambda key: records.get(key)
    redis.mget.side_effect = lambda keys: [records.get(key) for key in keys]
    redis.setex.side_effect = lambda key, ttl, value: records.update({key: value})
    redis.ttl.return_value = 100
    monkeypatch.setattr("redis.from_url", lambda *args, **kwargs: redis)
    history = RedisHistory("redis://test")
    history.add("phone1", "user", "hello", message_id="message-id")
    def fail_history_write(key, ttl, value):
        if key == history._key("phone1"):
            raise RuntimeError("unavailable")
        records[key] = value
    redis.setex.side_effect = fail_history_write
    with pytest.raises(privacy.PrivacyError):
        history.revoke("phone1", "message-id")
    assert history.get("phone1") == []


@pytest.mark.parametrize("backend", ["memory", "redis"])
def test_staff_history_is_private_deduplicated_and_identified_to_model(backend, monkeypatch):
    records = {}
    if backend == "redis":
        redis = MagicMock()
        redis.get.side_effect = lambda key: records.get(key)
        redis.mget.side_effect = lambda keys: [records.get(key) for key in keys]
        redis.setex.side_effect = lambda key, ttl, value: records.update({key: value})
        redis.ttl.side_effect = lambda key: 100 if key in records else -2
        monkeypatch.setattr("redis.from_url", lambda *args, **kwargs: redis)
        history = RedisHistory("redis://test")
    else:
        history = InMemoryHistory()

    history.add("6591234567", "user", "Patient: Lim Kai En", message_id="patient-id")
    history.add("6591234567", "staff", "Lim Kai En can come Tuesday.", message_id="staff-id")
    history.add("6591234567", "staff", "Lim Kai En can come Tuesday.", message_id="staff-id")
    messages = history.get("6591234567")
    assert len(messages) == 2
    assert messages[-1]["role"] == "staff"
    assert "Lim Kai En" not in json.dumps(messages)
    if backend == "redis":
        assert "Lim Kai En" not in json.dumps(records)
    request = privacy.prepare_request(
        "Trusted instructions", messages, scope="whatsapp:6591234567",
        config={}, knowledge="",
    )
    assert request.messages[-1]["role"] == "user"
    assert request.messages[-1]["content"].startswith("[Staff message] ")
    assert "Lim Kai En" not in json.dumps(request.messages)
    assert "not by Sally" in request.system
    history.revoke("6591234567", "staff-id")
    assert len(history.get("6591234567")) == 1


def test_in_memory_different_phones_isolated():
    h = InMemoryHistory()
    h.add("phone1", "user", "msg for 1")
    h.add("phone2", "user", "msg for 2")
    assert len(h.get("phone1")) == 1
    assert h.get("phone1")[0]["content"] == "msg for 1"

def test_get_history_returns_in_memory_without_redis(monkeypatch):
    monkeypatch.delenv("REDIS_URL", raising=False)
    h = get_history()
    assert isinstance(h, InMemoryHistory)


def test_redis_startup_failure_does_not_acknowledge_deletions_in_fallback(monkeypatch):
    redis = MagicMock()
    redis.ping.side_effect = RuntimeError("unavailable")
    monkeypatch.setattr("redis.from_url", lambda *args, **kwargs: redis)
    monkeypatch.setenv("REDIS_URL", "redis://test")
    history = get_history()
    with pytest.raises(privacy.PrivacyError):
        history.revoke("phone1", "message-id")
    for role in ("user", "staff"):
        with pytest.raises(privacy.PrivacyError):
            history.add_handover("phone1", role, "message", message_id="message-id")


def test_user_and_assistant_history_are_sanitized_before_retention():
    history = InMemoryHistory()
    history.add("6591234567", "user", "Patient: Lim Kai En\nDOB: 2020-05-03")
    history.add("6591234567", "assistant", "Appointment for Lim Kai En. Contact: +6591234567")
    stored = json.dumps(history._store)
    # The in-memory dictionary still uses the backend contact as its key.
    content = json.dumps(history.get("6591234567"))
    assert "Lim Kai En" not in stored and "2020-05-03" not in stored
    assert "6591234567" not in content
    assert "<PII_" in content


def test_redis_history_contains_references_and_survives_a_history_restart(monkeypatch):
    records = {}
    redis = MagicMock()
    redis.get.side_effect = lambda key: records.get(key)
    redis.setex.side_effect = lambda key, ttl, value: records.update({key: value})
    monkeypatch.setattr("redis.from_url", lambda *args, **kwargs: redis)
    first = RedisHistory("redis://test")
    first.add("6591234567", "user", "Patient: Lim Kai En\nDOB: 2020-05-03")
    first.add("6591234567", "assistant", "Appointment for Lim Kai En at 10:00.")
    payload = json.dumps(records)
    for raw in ("Lim Kai En", "2020-05-03", "6591234567"):
        assert raw not in payload
    assert "<PII_" in payload
    restarted = RedisHistory("redis://test")
    messages = restarted.get("6591234567")
    assert all(isinstance(m["content"], privacy.SanitizedText) for m in messages)
    request = privacy.prepare_request("Trusted instructions", messages, scope="whatsapp:6591234567",
                                      config={}, knowledge="")
    assert "Lim Kai En" in request.restore(messages[1]["content"])


def test_preparing_stored_history_does_not_run_presidio_again(monkeypatch):
    from types import SimpleNamespace
    from core.ai import get_ai_response

    history = InMemoryHistory()
    history.add("6591234567", "user", "Patient: Lim Kai En")
    previous = history.get("6591234567")
    raw = "Please help me arrange an appointment."
    current = history.add("6591234567", "user", raw)
    # Any further detector access would fail the request before the fake SDK call.
    monkeypatch.setattr(privacy, "get_detector", MagicMock(side_effect=AssertionError("rescan")))
    create = MagicMock(return_value=SimpleNamespace(content=[SimpleNamespace(type="text", text="Reply")]))
    monkeypatch.setattr("core.ai.get_client", lambda: SimpleNamespace(messages=SimpleNamespace(create=create)))
    assert get_ai_response(raw, previous, {"client": {"name": "Clinic"}}, "",
                           whatsapp_phone="6591234567", sanitized_user_message=current) == "Reply"
    create.assert_called_once()
    assert "Lim Kai En" not in json.dumps(create.call_args.kwargs)


def test_newly_known_names_refresh_old_messages_without_ner_rescanning_them(monkeypatch):
    detector = privacy.get_detector()
    spans = MagicMock(return_value=[])
    monkeypatch.setattr(detector, "spans", spans)
    history = InMemoryHistory()
    older = "Zqv Xrpl needs an appointment."
    history.add("6591234567", "user", older)
    assert "Zqv Xrpl" in history.get("6591234567")[0]["content"]
    history.add("6591234567", "user", "Patient: Zqv Xrpl")
    assert "Zqv Xrpl" not in json.dumps(history.get("6591234567"))
    assert sum(call.args[0] == older for call in spans.call_args_list) == 1


def test_copied_reference_from_raw_input_is_not_trusted():
    history = InMemoryHistory()
    safe = history.add("6591234567", "user", "Patient: Lim Kai En")
    with pytest.raises(privacy.PrivacyError):
        history.add("6591234567", "user", str(safe))
    assert len(history.get("6591234567")) == 1


def test_failed_sanitization_never_stores_raw_text(monkeypatch):
    history = InMemoryHistory()
    monkeypatch.setattr(privacy, "get_detector", MagicMock(side_effect=RuntimeError("unavailable")))
    with pytest.raises(privacy.PrivacyError):
        history.add("6591234567", "user", "Lim Kai En")
    assert history.add("6591234567", "assistant", "Lim Kai En is booked.") is None
    assert history.get("6591234567") == []


def test_memory_history_expires_and_channel_namespaces_are_separate():
    now = [0]
    history = InMemoryHistory(clock=lambda: now[0])
    history.add("6591234567", "user", "Patient: Lim Kai En")
    now[0] = privacy.TTL_SECONDS + 1
    assert history.get("6591234567") == []
    whatsapp = RedisHistory("redis://unused", channel="whatsapp")
    telegram = RedisHistory("redis://unused", channel="telegram")
    assert whatsapp._key("12345") != telegram._key("12345")


def test_unsanitized_legacy_history_is_not_read(monkeypatch):
    redis = MagicMock()
    redis.get.side_effect = lambda key: '[{"role":"user","content":"Lim Kai En"}]' if key == "history:6591234567" else None
    monkeypatch.setattr("redis.from_url", lambda *args, **kwargs: redis)
    history = RedisHistory("redis://test")
    assert history.get("6591234567") == []
    assert redis.get.call_args.args[0].startswith("history:v2:")


def test_booking_questions_survive_storage_and_previous_turn_references_restore(monkeypatch):
    import re
    from types import SimpleNamespace
    from core.ai import get_ai_response, extract_booking_intent

    history = InMemoryHistory()
    history.add("6591234567", "assistant", "What is your child's full name?")
    history.add("6591234567", "user", "Lim Kai En")
    question = "What is your child's date of birth?"
    history.add("6591234567", "assistant", question)
    assert history.get("6591234567")[-1]["content"] == question
    before = history.get("6591234567")
    current = history.add("6591234567", "user", "2020-05-03")

    def create(**kwargs):
        patient = re.search(privacy.TOKEN, kwargs["messages"][1]["content"]).group()
        dob = re.search(privacy.TOKEN, kwargs["messages"][-1]["content"]).group()
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=json.dumps({
            "intent": "booking_draft", "child_name": patient, "child_dob": dob,
        }))])

    monkeypatch.setattr("core.ai.get_client", lambda: SimpleNamespace(messages=SimpleNamespace(create=create)))
    response = get_ai_response("2020-05-03", before, {"client": {"name": "Clinic"}}, "",
                               whatsapp_phone="6591234567", sanitized_user_message=current)
    intent, _ = extract_booking_intent(response)
    assert intent["child_name"] == "Lim Kai En"
    assert intent["child_dob"] == "2020-05-03"
    assert "2020-05-03" not in json.dumps(history.get("6591234567"))
