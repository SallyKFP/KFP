import json
import logging
import re
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from core import pending_booking
from core.pending_booking import (
    PendingBookings,
    merge_booking_draft,
    messages_since_summary,
    rejected_field,
)

SAVED = {
    "service": "Initial evaluation", "date": "2030-01-07", "time": "10:00",
    "child_name": "Lim Kai En", "parent_name": "Ong Mei Lin", "referral_name": "None",
    "patient_resides_in_singapore": "yes", "location": "Clinic",
    "child_dob": "2020-05-03", "booking_phone": "+6591234567",
}


def saved_booking():
    store = PendingBookings(clock=lambda: 0)
    return store.put("k", dict(SAVED))


# ---- merge rules -----------------------------------------------------------

@pytest.mark.parametrize("draft", [
    {"intent": "booking_draft", "time": "14:00"},
    {"intent": "booking_draft", "time": "14:00", "child_name": None, "parent_name": ""},
    {"intent": "booking_draft", "time": "14:00", "child_name": "<PII_PERSON_x>", "parent_name": "the patient"},
])
def test_omitted_or_garbled_names_keep_saved_values(draft):
    merge = merge_booking_draft(saved_booking(), draft, recent={}, user_text="change it to 2pm")
    assert merge.question is None
    assert merge.details["time"] == "14:00"
    assert merge.details["child_name"] == "Lim Kai En"
    assert merge.details["parent_name"] == "Ong Mei Lin"
    assert merge.details["child_dob"] == "2020-05-03"
    assert merge.details["booking_phone"] == "+6591234567"


def test_without_a_saved_booking_the_draft_is_used_as_is():
    draft = {"intent": "booking_draft", **SAVED}
    assert merge_booking_draft(None, draft, recent={}, user_text="").details == draft


def test_parent_name_changes_only_when_the_patient_gave_it():
    draft = {"intent": "booking_draft", "parent_name": "Tan Ah Mei"}
    kept = merge_booking_draft(saved_booking(), draft, recent={}, user_text="2pm please")
    assert kept.details["parent_name"] == "Ong Mei Lin"
    assert kept.not_given == ("parent_name",)
    changed = merge_booking_draft(
        saved_booking(), draft, recent={"PERSON": {"tan ah mei"}}, user_text="parent is Tan Ah Mei",
    )
    assert changed.details["parent_name"] == "Tan Ah Mei"
    assert changed.not_given == ()


def test_unrequested_patient_name_is_ignored():
    merge = merge_booking_draft(
        saved_booking(), {"intent": "booking_draft", "child_name": "Mary Tan"},
        recent={}, user_text="2pm please",
    )
    assert merge.details["child_name"] == "Lim Kai En"
    assert merge.not_given == ("child_name",)


def test_different_patient_name_asks_and_changes_nothing():
    merge = merge_booking_draft(
        saved_booking(), {"intent": "booking_draft", "child_name": "Mary Tan", "time": "14:00"},
        recent={"PERSON": {"mary tan"}}, user_text="it is for Mary Tan at 2pm",
    )
    assert merge.details is None
    assert "Lim Kai En" in merge.question and "Mary Tan" in merge.question
    assert "date of birth" in merge.question


def test_new_patient_with_new_dob_is_accepted():
    merge = merge_booking_draft(
        saved_booking(),
        {"intent": "booking_draft", "child_name": "Mary Tan", "child_dob": "2019-01-02"},
        recent={"PERSON": {"mary tan"}, "DOB": {"2019-01-02"}}, user_text="Mary Tan, born 2 Jan 2019",
    )
    assert merge.question is None
    assert merge.details["child_name"] == "Mary Tan"
    assert merge.details["child_dob"] == "2019-01-02"


@pytest.mark.parametrize("new_name,text", [
    ("Lim Kai Ern", "2pm"),                        # one-letter typo fix
    ("Lim Kai Xin", "the spelling should be Lim Kai Xin"),
])
def test_spelling_correction_is_accepted(new_name, text):
    merge = merge_booking_draft(
        saved_booking(), {"intent": "booking_draft", "child_name": new_name},
        recent={"PERSON": {new_name.casefold()}}, user_text=text,
    )
    assert merge.question is None and merge.details["child_name"] == new_name


def test_dob_and_phone_change_only_when_given():
    draft = {"intent": "booking_draft", "child_dob": "2021-01-01", "booking_phone": "+6598765432"}
    kept = merge_booking_draft(saved_booking(), draft, recent={}, user_text="")
    assert kept.details["child_dob"] == "2020-05-03" and kept.details["booking_phone"] == "+6591234567"
    assert kept.not_given == ("child_dob", "booking_phone")
    changed = merge_booking_draft(
        saved_booking(), draft,
        recent={"DOB": {"2021-01-01"}, "PHONE_NUMBER": {"+65 9876 5432"}}, user_text="",
    )
    assert changed.details["child_dob"] == "2021-01-01"
    assert changed.details["booking_phone"] == "+6598765432"


def test_messages_since_summary_starts_after_the_last_summary():
    history = [
        {"role": "user", "content": "old"},
        {"role": "assistant", "content": "Please check these booking details:\n- Service: x"},
        {"role": "user", "content": "newer"},
        {"role": "assistant", "content": "Anything else?"},
    ]
    assert [m["content"] for m in messages_since_summary(history, "now")] == ["newer", "now"]


def test_rejected_field_names_the_field_only():
    assert rejected_field("Please provide a valid Patient.") == "child_name"
    assert rejected_field("Please provide a valid Parent.") == "parent_name"
    assert rejected_field("Please provide valid dates (YYYY-MM-DD) and time (HH:MM).") == "date"
    assert rejected_field("something unexpected") == "other"


# ---- Redis-backed store ----------------------------------------------------

class FakeRedis:
    def __init__(self):
        self.data, self.ttl = {}, {}
        self.fail = False

    def _check(self):
        if self.fail:
            raise ConnectionError("down")

    def get(self, key):
        self._check()
        return self.data.get(key)

    def pttl(self, key):
        self._check()
        return self.ttl.get(key, -2) * 1000

    def setex(self, key, seconds, value):
        self._check()
        self.data[key], self.ttl[key] = value, seconds

    def delete(self, key):
        self._check()
        self.data.pop(key, None)


def test_pending_booking_survives_a_restart_through_redis():
    redis = FakeRedis()
    before = PendingBookings(clock=lambda: 0, redis_factory=lambda: redis)
    before.put("whatsapp:6591234567", dict(SAVED))
    assert all("6591234567" not in key for key in redis.data)  # key is hashed
    after = PendingBookings(clock=lambda: 0, redis_factory=lambda: redis)  # new process, empty memory
    record = after.get("whatsapp:6591234567")
    assert record.details["child_name"] == "Lim Kai En"
    assert list(redis.ttl.values()) == [24 * 60 * 60]
    assert after.take("whatsapp:6591234567").details["parent_name"] == "Ong Mei Lin"
    assert PendingBookings(clock=lambda: 0, redis_factory=lambda: redis).get("whatsapp:6591234567") is None


def test_invalidate_and_note_edits_are_persisted():
    redis = FakeRedis()
    store = PendingBookings(clock=lambda: 0, redis_factory=lambda: redis)
    store.put("k", dict(SAVED))
    store.set_observations("k", "She likes blocks")
    fresh = PendingBookings(clock=lambda: 0, redis_factory=lambda: redis)
    assert fresh.get("k").proposed_observations == "She likes blocks"
    fresh.invalidate("k")
    assert PendingBookings(clock=lambda: 0, redis_factory=lambda: redis).get("k").awaiting_confirmation is False


def test_redis_failure_falls_back_to_memory(caplog):
    redis = FakeRedis()
    store = PendingBookings(clock=lambda: 0, redis_factory=lambda: redis)
    redis.fail = True
    with caplog.at_level(logging.ERROR):
        store.put("k", dict(SAVED))
        assert store.get("k").details["child_name"] == "Lim Kai En"
    assert "Pending booking store" in caplog.text
    assert "Lim Kai En" not in caplog.text


def test_failed_replacement_keeps_the_old_booking():
    store = PendingBookings(clock=lambda: 0)
    store.put("k", dict(SAVED))
    with pytest.raises(ValueError):
        store.put("k", {**SAVED, "child_name": ""})
    assert store.get("k").details["child_name"] == "Lim Kai En"


# ---- end to end through the real privacy layer (WhatsApp) -------------------

PHONE = "6591234567"
FIRST = ("Please book Initial evaluation on 2030-01-07 at 10:00.\nPatient: {child}\nDOB: 2020-05-03\n"
         "Parent: {parent}\nNo referral. Resides in Singapore. Use my WhatsApp number.")


@pytest.fixture
def chat(monkeypatch, mocker):
    from core import main
    from core.history import InMemoryHistory

    config = json.loads(json.dumps(main.CONFIG))
    monkeypatch.setattr(main, "CONFIG", config)
    monkeypatch.setattr(main, "KNOWLEDGE", "")
    monkeypatch.setattr(main, "HISTORY", InMemoryHistory())
    monkeypatch.setattr(main, "PENDING_BOOKINGS", PendingBookings(clock=lambda: 0))
    monkeypatch.setattr(main, "_get_pending_payment_redis", lambda: None)
    for name in ("_pending_modifications", "_pending_cancellations", "_pending_consultant_assignments"):
        monkeypatch.setattr(main, name, {})
    monkeypatch.setattr(main, "_dashboard_store", None)
    monkeypatch.setattr(main, "_find_upcoming_events_by_phone", lambda phone: [])
    monkeypatch.setattr(main, "_find_past_events_by_phone", lambda phone: [])
    send = mocker.patch.object(main.WA, "send_text", new_callable=AsyncMock)
    state = NS(main=main, send=send, calls=[], second=None)

    def model(**kwargs):
        state.calls.append(kwargs)
        first_message = kwargs["messages"][0]["content"]
        ref = lambda label: re.search(label + r": (<PII_[^>]+>)", first_message).group(1)
        if len(state.calls) == 1:
            sender = re.search(r"contact reference is (<PII_[^>]+>)", kwargs["system"]).group(1)
            draft = {"intent": "booking_draft", "service": "Initial evaluation", "date": "2030-01-07",
                     "time": "10:00", "location": "Clinic", "child_name": ref("Patient"),
                     "child_dob": ref("DOB"), "parent_name": ref("Parent"), "booking_phone": sender,
                     "referral_name": "None", "patient_resides_in_singapore": "yes"}
        else:
            draft = state.second(kwargs, ref)
        text = draft if isinstance(draft, str) else json.dumps(draft)
        return NS(content=[NS(type="text", text=text)], stop_reason="end_turn")

    monkeypatch.setattr("core.ai.get_client", lambda: NS(messages=NS(create=model)))
    return state


def pending(state):
    return state.main.PENDING_BOOKINGS.get(f"whatsapp:{PHONE}")


NAMES = [("Lim Kai En", "Ong Mei Lin"), ("Sidley Wong", "YK Wong")]
SECOND_REPLIES = {
    "only_the_change": lambda kw, ref: {"intent": "booking_draft", "time": "14:00"},
    "names_omitted": lambda kw, ref: {"intent": "booking_draft", "time": "14:00", "service": "Initial evaluation"},
    "names_null": lambda kw, ref: {"intent": "booking_draft", "time": "14:00", "child_name": None, "parent_name": None},
    "names_in_plain_words": lambda kw, ref: {"intent": "booking_draft", "time": "14:00",
                                             "child_name": "the patient", "parent_name": "the parent"},
}


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", SECOND_REPLIES)
@pytest.mark.parametrize("child,parent", NAMES)
async def test_time_change_keeps_the_saved_names(chat, mode, child, parent):
    chat.second = SECOND_REPLIES[mode]
    await chat.main._process_message(PHONE, FIRST.format(child=child, parent=parent))
    assert pending(chat).details["child_name"] == child
    await chat.main._process_message(PHONE, "Can we change it to 2pm instead?")
    reply = chat.send.await_args.args[1]
    assert "Please provide a valid" not in reply
    assert f"- Patient: {child}" in reply and f"- Parent: {parent}" in reply
    assert "- Time: 14:00" in reply
    record = pending(chat)
    assert record.details["time"] == "14:00" and record.details["child_dob"] == "2020-05-03"
    # The model was told to send only what changed, and never saw a real name.
    assert "ONLY the fields" in json.dumps(chat.calls[1]["messages"])
    assert child not in json.dumps(chat.calls[1]["messages"])
    assert chat.calls[0]["messages"][-1]["content"].count("ONLY the fields") == 0


@pytest.mark.asyncio
async def test_rejected_change_keeps_the_saved_booking(chat, caplog):
    chat.second = lambda kw, ref: {"intent": "booking_draft", "date": "next tuesday"}
    await chat.main._process_message(PHONE, FIRST.format(child="Lim Kai En", parent="Ong Mei Lin"))
    with caplog.at_level(logging.WARNING):
        await chat.main._process_message(PHONE, "Make it next Tuesday")
    assert "valid dates" in chat.send.await_args.args[1]
    record = pending(chat)
    assert record is not None and record.details["child_name"] == "Lim Kai En"
    assert record.details["date"] == "2030-01-07"
    assert "Booking draft rejected, saved booking kept: date" in caplog.text
    assert "Lim Kai En" not in caplog.text and "Ong Mei Lin" not in caplog.text


@pytest.mark.asyncio
async def test_dropped_name_is_logged_without_its_value(chat, caplog):
    # A name the patient never gave is dropped by the privacy layer.
    chat.second = lambda kw, ref: {"intent": "booking_draft", "time": "14:00",
                                   "child_name": "Zorp Quill", "parent_name": "Blip Vandel"}
    await chat.main._process_message(PHONE, FIRST.format(child="Lim Kai En", parent="Ong Mei Lin"))
    with caplog.at_level(logging.WARNING):
        await chat.main._process_message(PHONE, "Change it to 2pm")
    assert "Booking draft field dropped by privacy layer: patient name" in caplog.text
    assert "Booking draft field dropped by privacy layer: parent name" in caplog.text
    assert not any(v in caplog.text for v in ("Lim Kai En", "Ong Mei Lin", "Zorp Quill", "Blip Vandel"))
    assert "- Patient: Lim Kai En" in chat.send.await_args.args[1]


@pytest.mark.asyncio
async def test_ignored_name_is_logged_when_patient_did_not_give_it(chat, caplog):
    chat.second = SECOND_REPLIES["names_in_plain_words"]
    await chat.main._process_message(PHONE, FIRST.format(child="Lim Kai En", parent="Ong Mei Lin"))
    with caplog.at_level(logging.WARNING):
        await chat.main._process_message(PHONE, "Change it to 2pm")
    assert "patient did not give it, saved value kept: patient name" in caplog.text
    assert "Lim Kai En" not in caplog.text


@pytest.mark.asyncio
async def test_a_different_patient_name_is_asked_about_not_applied(chat):
    def second(kw, ref):
        user = kw["messages"][-1]["content"]
        return {"intent": "booking_draft", "time": "14:00",
                "child_name": re.search(r"(<PII_PERSON_[^>]+>)", user).group(1)}

    chat.second = second
    await chat.main._process_message(PHONE, FIRST.format(child="Lim Kai En", parent="Ong Mei Lin"))
    await chat.main._process_message(PHONE, "Sorry, the patient is Mary Tan and 2pm please")
    reply = chat.send.await_args.args[1]
    assert "different patient" in reply and "Lim Kai En" in reply and "Mary Tan" in reply
    record = pending(chat)
    assert record.details["child_name"] == "Lim Kai En" and record.details["time"] == "10:00"


# ---- Telegram: same behaviour through its own handler ------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("second", [
    {"intent": "booking_draft", "time": "14:00"},
    {"intent": "booking_draft", "time": "14:00", "child_name": None, "parent_name": "the parent"},
])
async def test_telegram_time_change_keeps_the_saved_names(monkeypatch, second):
    from core import main, telegram
    from core.history import InMemoryHistory

    chat_id = 4242
    config = json.loads(json.dumps(main.CONFIG))
    store = PendingBookings(clock=lambda: 0)
    monkeypatch.setattr(telegram, "PENDING_BOOKINGS", store)
    monkeypatch.setattr(telegram, "_dashboard_store", None)
    monkeypatch.setattr(telegram, "_pending_modifications", {})
    monkeypatch.setattr(telegram, "_pending_cancellations", {})
    monkeypatch.setattr(telegram, "_pending_consultant_assignments", {})
    reply = AsyncMock()
    monkeypatch.setattr(telegram, "_reply_to_message", reply)
    monkeypatch.setattr(telegram, "_handle_telegram_attendance_confirmation", AsyncMock(return_value=None))
    calls = []

    def model(**kwargs):
        calls.append(kwargs)
        first_message = kwargs["messages"][0]["content"]
        ref = lambda label: re.search(label + r": (<PII_[^>]+>)", first_message).group(1)
        if len(calls) == 1:
            draft = {"intent": "booking_draft", "service": "Initial evaluation", "date": "2030-01-07",
                     "time": "10:00", "location": "Clinic", "child_name": ref("Patient"),
                     "child_dob": ref("DOB"), "parent_name": ref("Parent"),
                     "booking_phone": ref("Booking contact phone"), "referral_name": "None",
                     "patient_resides_in_singapore": "yes"}
        else:
            draft = second
        return NS(content=[NS(type="text", text=json.dumps(draft))], stop_reason="end_turn")

    monkeypatch.setattr("core.ai.get_client", lambda: NS(messages=NS(create=model)))
    history = InMemoryHistory(channel="telegram", config=config, knowledge="")

    async def say(text):
        await telegram._handle_update(
            {"message": {"from": {"id": chat_id}, "chat": {"id": chat_id, "type": "private"}, "text": text}},
            client=None, token="", allowed_user_ids={chat_id}, history=history,
            config=config, knowledge="",
        )

    await say(FIRST.format(child="Lim Kai En", parent="Ong Mei Lin").replace(
        "Use my WhatsApp number.", "Booking contact phone: +6591234567"))
    assert store.get(f"telegram:{chat_id}").details["child_name"] == "Lim Kai En"
    await say("Can we change it to 2pm instead?")
    summary = reply.await_args.args[3]
    assert "Please provide a valid" not in summary
    assert "- Patient: Lim Kai En" in summary and "- Parent: Ong Mei Lin" in summary
    assert "- Time: 14:00" in summary and "+6591234567" in summary
    assert "ONLY the fields" in json.dumps(calls[1]["messages"])


# ---- questions while a summary waits for CONFIRM ------------------------------

@pytest.mark.parametrize("text", [
    "So which consultant will the child be seeing?",
    "Is there parking at the clinic?",
    "How long does the session take?",
    "Do I need to bring anything",
    "What should we wear?",
    "oh before i do that, can i confirm that the clinic is air conditioned",
    "Just checking, is there a lift at the clinic",
])
def test_questions_are_side_questions(text):
    assert pending_booking.is_booking_side_question(text)


@pytest.mark.parametrize("text", [
    "Can we do 2pm instead?",
    "Actually make it Tuesday",
    "Is Monday 4 Jan possible?",
    "Can I move it to the afternoon?",
    "Please cancel this",
    "The name is spelt wrong",
    "Please send it",
])
def test_changes_are_not_side_questions(text):
    assert not pending_booking.is_booking_side_question(text)


def test_answer_with_summary_drops_confirm_instructions_and_ai_summaries():
    summary = "Please check these booking details:\n- Time: 10:00\n\nReply CONFIRM only."
    out = pending_booking.answer_with_summary(
        "Parking is free. To book this appointment, reply CONFIRM only.\n\n"
        "Please check these booking details:\n- Time: 99:00", summary,
    )
    assert out.startswith("Parking is free.")
    assert out.count("Please check these booking details") == 1 and "99:00" not in out


@pytest.mark.asyncio
async def test_question_keeps_the_summary_and_is_answered(chat):
    chat.second = lambda kw, ref: "Parking is free for patients. To book it, reply CONFIRM only."
    await chat.main._process_message(PHONE, FIRST.format(child="Lim Kai En", parent="Ong Mei Lin"))
    await chat.main._process_message(PHONE, "Is there parking at the clinic?")
    texts = [c.args[1] for c in chat.send.await_args_list]
    assert not any("no longer awaiting" in t or "couldn't prepare" in t for t in texts)
    assert texts[-1].startswith("Parking is free for patients.")
    assert "- Patient: Lim Kai En" in texts[-1]
    assert pending(chat).awaiting_confirmation


@pytest.mark.asyncio
async def test_a_change_still_replaces_the_summary(chat):
    chat.second = lambda kw, ref: {"intent": "booking_draft", "time": "14:00"}
    await chat.main._process_message(PHONE, FIRST.format(child="Lim Kai En", parent="Ong Mei Lin"))
    await chat.main._process_message(PHONE, "Can we do 2pm instead?")
    assert "- Time: 14:00" in chat.send.await_args.args[1]


@pytest.mark.asyncio
async def test_consultant_question_with_none_chosen_names_who_is_free(chat, monkeypatch):
    seen = {}

    def free(booking, details, factory):
        seen["details"] = details
        return ["Sarah", "Serena"]

    monkeypatch.setattr(chat.main, "free_consultant_names", free)
    await chat.main._process_message(PHONE, FIRST.format(child="Lim Kai En", parent="Ong Mei Lin"))
    await chat.main._process_message(PHONE, "So which consultant will the child be seeing?")
    reply = chat.send.await_args.args[1]
    assert "No consultant has been chosen" in reply
    assert "Sarah and Serena" in reply
    assert "assigns an available consultant when you confirm" in reply
    assert "- Patient: Lim Kai En" in reply and "reply CONFIRM" in reply
    assert len(chat.calls) == 1  # answered without another model call
    assert pending(chat).awaiting_confirmation
    assert seen["details"]["time"] == "10:00"


def test_consultant_reply_when_one_is_chosen():
    out = pending_booking.consultant_question_reply({"consultant": "Serena"}, [], "SUMMARY")
    assert out.startswith("The summary below has Serena") and out.endswith("SUMMARY")


def test_free_consultants_skips_reserved_and_booked(monkeypatch):
    from modules.booking.consultants import free_consultant_names

    booking = {
        "services": [{"name": "Initial evaluation", "duration_minutes": 60}],
        "consultants": [
            {"name": "Sarah", "calendar_id": "a"}, {"name": "Serena", "calendar_id": "b"},
            {"name": "Mia", "calendar_id": "c"},
        ],
    }
    free = {"Sarah": True, "Serena": False, "Mia": True}
    details = {"service": "Initial evaluation", "date": "2030-01-07", "time": "16:00"}  # Monday, Sarah reserved 16:00
    cal = lambda name: NS(is_slot_available=lambda d, t, m: free[name])
    assert free_consultant_names(booking, details, cal) == ["Mia"]
    assert free_consultant_names(booking, {"service": "x"}, cal) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("question,answer", [
    ("So which consultant will the child be seeing?", None),
    ("Is there parking at the clinic?", "Parking is free. Reply CONFIRM to book."),
])
async def test_telegram_question_keeps_the_summary(monkeypatch, question, answer):
    from core import main, telegram
    from core.history import InMemoryHistory

    chat_id = 4243
    config = json.loads(json.dumps(main.CONFIG))
    store = PendingBookings(clock=lambda: 0)
    monkeypatch.setattr(telegram, "PENDING_BOOKINGS", store)
    monkeypatch.setattr(telegram, "_dashboard_store", None)
    for name in ("_pending_modifications", "_pending_cancellations", "_pending_consultant_assignments"):
        monkeypatch.setattr(telegram, name, {})
    reply = AsyncMock()
    monkeypatch.setattr(telegram, "_reply_to_message", reply)
    monkeypatch.setattr(telegram, "_handle_telegram_attendance_confirmation", AsyncMock(return_value=None))
    monkeypatch.setattr(telegram, "free_consultant_names", lambda *a: ["Sarah", "Serena"])
    calls = []

    def model(**kwargs):
        calls.append(kwargs)
        first_message = kwargs["messages"][0]["content"]
        ref = lambda label: re.search(label + r": (<PII_[^>]+>)", first_message).group(1)
        if len(calls) == 1:
            text = json.dumps({
                "intent": "booking_draft", "service": "Initial evaluation", "date": "2030-01-07",
                "time": "10:00", "location": "Clinic", "child_name": ref("Patient"),
                "child_dob": ref("DOB"), "parent_name": ref("Parent"),
                "booking_phone": ref("Booking contact phone"), "referral_name": "None",
                "patient_resides_in_singapore": "yes"})
        else:
            text = answer
        return NS(content=[NS(type="text", text=text)], stop_reason="end_turn")

    monkeypatch.setattr("core.ai.get_client", lambda: NS(messages=NS(create=model)))
    history = InMemoryHistory(channel="telegram", config=config, knowledge="")

    async def say(text):
        await telegram._handle_update(
            {"message": {"from": {"id": chat_id}, "chat": {"id": chat_id, "type": "private"}, "text": text}},
            client=None, token="", allowed_user_ids={chat_id}, history=history,
            config=config, knowledge="",
        )

    await say(FIRST.format(child="Lim Kai En", parent="Ong Mei Lin").replace(
        "Use my WhatsApp number.", "Booking contact phone: +6591234567"))
    await say(question)
    texts = [c.args[3] for c in reply.await_args_list]
    assert not any("no longer awaiting" in t or "couldn't prepare" in t for t in texts)
    assert "- Patient: Lim Kai En" in texts[-1] and "reply CONFIRM" in texts[-1]
    if answer is None:
        assert "Sarah and Serena" in texts[-1] and len(calls) == 1
    else:
        assert texts[-1].startswith("Parking is free.")
    assert store.get(f"telegram:{chat_id}").awaiting_confirmation


# ---- default consultant (Serena unless busy, then Sarah) ------------------------

BOOKING_CFG = {
    "services": [{"name": "Initial evaluation", "duration_minutes": 60}],
    "consultants": [
        {"name": "Consultant Sarah", "calendar_id": "a"},
        {"name": "Consultant Serena", "calendar_id": "b"},
    ],
}


def calendars(sarah_free=True, serena_free=True):
    free = {"Consultant Sarah": sarah_free, "Consultant Serena": serena_free}
    return lambda name: NS(is_slot_available=lambda d, t, m: free[name])


def default_for(details, **free):
    from modules.booking.consultants import apply_default_consultant

    apply_default_consultant(BOOKING_CFG, details, calendars(**free))
    return details


MONDAY_10 = {"service": "Initial evaluation", "date": "2030-01-07", "time": "10:00"}


def test_default_consultant_is_serena():
    details = default_for(dict(MONDAY_10))
    assert details["consultant"] == "Consultant Serena" and details["consultant_auto"] == "yes"


def test_default_consultant_is_sarah_when_serena_is_busy():
    assert default_for(dict(MONDAY_10), serena_free=False)["consultant"] == "Consultant Sarah"


def test_default_consultant_skips_serena_on_her_reserved_wednesday():
    details = default_for({**MONDAY_10, "date": "2030-01-09"})  # Wednesday
    assert details["consultant"] == "Consultant Sarah"


def test_nobody_free_asks_for_another_time():
    with pytest.raises(ValueError, match="isn't available with any consultant"):
        default_for(dict(MONDAY_10), serena_free=False, sarah_free=False)


def test_a_consultant_the_patient_chose_is_kept():
    details = default_for({**MONDAY_10, "consultant": "Consultant Sarah"})
    assert details["consultant"] == "Consultant Sarah" and "consultant_auto" not in details


def test_unknown_slot_leaves_no_preference():
    details = default_for({"service": "Initial evaluation"})
    assert "consultant" not in details


@pytest.mark.parametrize("value", ["No preference", "no pref", "any", "Anyone", "either", "None"])
def test_no_preference_wording_is_not_a_consultant(value):
    merge = merge_booking_draft(
        saved_booking(), {"intent": "booking_draft", "consultant": value},
        recent={}, user_text="no preference",
    )
    assert "consultant" not in merge.details
    out = pending_booking.validate_details({**SAVED, "consultant": value})
    assert "consultant" not in out


def test_automatic_pick_is_made_again_when_the_time_changes():
    store = PendingBookings(clock=lambda: 0)
    saved = store.put("k", default_for({**SAVED, "time": "10:00", "date": "2030-01-07"}))
    assert saved.details["consultant"] == "Consultant Serena"
    merge = merge_booking_draft(saved, {"intent": "booking_draft", "time": "14:00"}, recent={}, user_text="2pm")
    assert "consultant" not in merge.details and "consultant_auto" not in merge.details
    redone = default_for(merge.details, serena_free=False)
    assert redone["consultant"] == "Consultant Sarah"


def test_a_consultant_named_after_the_summary_replaces_the_automatic_one():
    store = PendingBookings(clock=lambda: 0)
    saved = store.put("k", default_for(dict(SAVED)))
    merge = merge_booking_draft(
        saved, {"intent": "booking_draft", "consultant": "Consultant Sarah"}, recent={}, user_text="Sarah please",
    )
    assert merge.details["consultant"] == "Consultant Sarah" and "consultant_auto" not in merge.details
    assert default_for(merge.details)["consultant"] == "Consultant Sarah"


def test_summary_shows_the_consultant_and_the_question_is_answered_from_it():
    details = default_for(dict(SAVED))
    summary = PendingBookings(clock=lambda: 0).put("k", details).summary
    assert "- Consultant: Consultant Serena" in summary
    reply = pending_booking.consultant_question_reply(details, [], summary)
    assert reply.startswith("Consultant Serena will see the patient")


# ---- follow-up appointments need fewer details ----------------------------------

FOLLOW_UP = {
    "service": "Follow-up intervention", "date": "2030-01-07", "time": "10:00",
    "child_name": "Lim Kai En", "parent_name": "Ong Mei Lin", "location": "Clinic",
    "child_dob": "2020-05-03", "booking_phone": "+6591234567",
}


def test_follow_up_needs_no_referral_or_residence():
    summary = PendingBookings(clock=lambda: 0).put("k", dict(FOLLOW_UP))
    assert summary.details["referral_name"] == "None"
    assert summary.details["patient_resides_in_singapore"] == "yes"
    assert "Referral" not in summary.summary and "resides" not in summary.summary
    assert "- Patient: Lim Kai En" in summary.summary and "- Parent: Ong Mei Lin" in summary.summary


@pytest.mark.parametrize("blank", [None, "", "  "])
def test_follow_up_blank_referral_and_residence_use_defaults(blank):
    out = pending_booking.validate_details(
        {**FOLLOW_UP, "referral_name": blank, "patient_resides_in_singapore": blank}
    )
    assert out["referral_name"] == "None" and out["patient_resides_in_singapore"] == "yes"


def test_follow_up_keeps_a_referral_the_patient_gave():
    record = PendingBookings(clock=lambda: 0).put("k", {**FOLLOW_UP, "referral_name": "Dr Tan"})
    assert "- Referral: Dr Tan" in record.summary


def test_initial_evaluation_still_needs_referral_and_residence():
    details = {k: v for k, v in SAVED.items() if k not in {"referral_name", "patient_resides_in_singapore"}}
    with pytest.raises(ValueError, match="Referral"):
        pending_booking.validate_details(details)
    with pytest.raises(ValueError, match="Patient"):
        pending_booking.validate_details({**FOLLOW_UP, "child_name": ""})
    with pytest.raises(ValueError, match="Parent"):
        pending_booking.validate_details({**FOLLOW_UP, "parent_name": ""})


def test_details_message_for_follow_up_asks_only_name_dob_and_parent():
    from core import main

    follow_up = main._details_required_message("Follow-up intervention")
    assert "patient's full name" in follow_up and "parent" in follow_up
    assert "date of birth" not in follow_up and "referr" not in follow_up and "Singapore" not in follow_up and "service" not in follow_up
    assert "referring" in main._details_required_message("Initial evaluation")
    assert "referring" in main._details_required_message(None)


def test_prompt_limits_the_follow_up_questions():
    from core import main
    from core.ai import build_system_prompt

    prompt = build_system_prompt(main.CONFIG, "")
    assert "EXCEPTION for the Follow-up service only" in prompt
    assert "The patient is already on record" in prompt
    assert "Never ask for a date of birth, age range, referral, residence or contact number for a follow-up" in prompt


PAST = [
    {"patient_name": "Lim Kai En", "patient_age_group": "Child (0-12)", "booking_phone": "+6598765432",
     "parent_name": "Ong Mei Lin"},
    {"patient_name": "Testing", "patient_age_group": "Teen (13-17)", "booking_phone": "+6500000000"},
]
RETURNING = {k: v for k, v in FOLLOW_UP.items() if k not in {"child_dob", "booking_phone"}}


def test_follow_up_takes_age_range_and_phone_from_the_patients_last_appointment():
    details = dict(RETURNING)
    pending_booking.fill_follow_up_from_record(details, PAST)
    assert details["patient_age_group"] == "Child (0-12)"
    assert details["booking_phone"] == "+6598765432"
    record = PendingBookings(clock=lambda: 0).put("k", details)
    assert record.summary.splitlines()[1:] and "Please check these booking details:" in record.summary


def test_follow_up_summary_has_only_the_agreed_lines():
    details = dict(RETURNING)
    pending_booking.fill_follow_up_from_record(details, PAST)
    summary = PendingBookings(clock=lambda: 0).put("k", details).summary
    shown = [line[2:].split(":")[0] for line in summary.splitlines() if line.startswith("- ")]
    assert shown == ["Service", "Date", "Time", "Patient", "Parent", "Location", "Consultant"]
    assert "age range" not in summary and "phone" not in summary and "DOB" not in summary


def test_follow_up_summary_shows_a_date_of_birth_the_patient_gave():
    summary = PendingBookings(clock=lambda: 0).put("k", dict(FOLLOW_UP)).summary
    assert "- Patient DOB: 2020-05-03" in summary


def test_record_is_matched_by_the_patient_named_in_the_booking():
    details = {**RETURNING, "child_name": "Someone Else"}
    pending_booking.fill_follow_up_from_record(details, PAST)
    assert "patient_age_group" not in details and "booking_phone" not in details


def test_record_never_overrides_what_the_patient_gave_and_ignores_initial_evaluations():
    details = {**RETURNING, "booking_phone": "+6591111111", "child_dob": "2019-01-02"}
    pending_booking.fill_follow_up_from_record(details, PAST)
    assert details["booking_phone"] == "+6591111111" and "patient_age_group" not in details
    initial = {**SAVED}
    initial.pop("child_dob"); initial.pop("booking_phone")
    pending_booking.fill_follow_up_from_record(initial, PAST)
    assert "patient_age_group" not in initial and "booking_phone" not in initial


def test_a_follow_up_needs_no_age_range_or_dob():
    record = PendingBookings(clock=lambda: 0).put("k", dict(RETURNING))
    assert "patient_age_group" not in record.details and "child_dob" not in record.details
    assert "age range" not in record.summary and "DOB" not in record.summary


def test_an_initial_evaluation_still_needs_an_age_range_or_dob():
    details = {k: v for k, v in SAVED.items() if k != "child_dob"}
    with pytest.raises(ValueError, match="age range or date of birth"):
        PendingBookings(clock=lambda: 0).put("k", details)


@pytest.mark.asyncio
async def test_returning_follow_up_summary_from_parent_name_and_date_only(chat, monkeypatch):
    monkeypatch.setattr(chat.main, "_find_past_events_by_phone", lambda phone: PAST)

    def model(**kwargs):
        chat.calls.append(kwargs)
        first = kwargs["messages"][-1]["content"]
        ref = lambda label: re.search(label + r": (<PII_[^>]+>)", first).group(1)
        draft = {"intent": "booking_draft", "service": "Follow-up intervention", "date": "2030-01-07",
                 "time": "10:00", "location": "Clinic", "child_name": ref("Patient"),
                 "parent_name": ref("Parent")}
        return NS(content=[NS(type="text", text=json.dumps(draft))], stop_reason="end_turn")

    monkeypatch.setattr("core.ai.get_client", lambda: NS(messages=NS(create=model)))
    await chat.main._process_message(
        PHONE, "Please book a follow-up on 2030-01-07 at 10:00.\nPatient: Lim Kai En\nParent: Ong Mei Lin",
    )
    reply = chat.send.await_args.args[1]
    assert reply.startswith("Please check these booking details:")
    for line in ("- Service: Follow-up intervention", "- Date: 2030-01-07", "- Time: 10:00",
                 "- Patient: Lim Kai En", "- Parent: Ong Mei Lin", "- Consultant:"):
        assert line in reply
    for hidden in ("Referral", "resides", "age range", "phone", "DOB"):
        assert hidden not in reply
    saved = pending(chat).details
    assert saved["patient_age_group"] == "Child (0-12)" and saved["booking_phone"] == "+6598765432"


def test_prompt_does_not_ask_a_single_known_follow_up_patient_to_confirm_their_name():
    import inspect
    import core.ai as ai
    source = inspect.getsource(ai)
    assert "use that patient without asking for or confirming the name" in source
    assert "for a follow-up, do not ask: just use them" in source
    assert "ask the patient to confirm reused details" not in source


@pytest.mark.asyncio
async def test_question_with_a_preamble_and_no_question_mark_keeps_the_summary(chat):
    chat.second = lambda kw, ref: "Yes, the clinic is air conditioned. To book, reply CONFIRM only."
    await chat.main._process_message(PHONE, FIRST.format(child="Lim Kai En", parent="Ong Mei Lin"))
    await chat.main._process_message(
        PHONE, "oh before i do that, can i confirm that the clinic is air conditioned",
    )
    texts = [c.args[1] for c in chat.send.await_args_list]
    assert not any("no longer awaiting" in t or "couldn't prepare" in t for t in texts)
    assert texts[-1].startswith("Yes, the clinic is air conditioned.")
    assert "- Patient: Lim Kai En" in texts[-1] and pending(chat).awaiting_confirmation


def test_answer_survives_when_there_is_no_summary_to_show():
    reply = "Yes, the clinic is air conditioned. If you want to book, reply CONFIRM only."
    out = pending_booking.answer_without_confirm_prompt(reply)
    assert out == "Yes, the clinic is air conditioned."
    assert pending_booking.answer_without_confirm_prompt("To book this appointment, reply CONFIRM only.") == ""


def test_confirm_instruction_is_removed_whole():
    reply = ("Not yet. To book this appointment, reply CONFIRM only, without punctuation "
             "or other words. Other replies will not book it. Any other reply will not book it.")
    assert pending_booking.answer_without_confirm_prompt(reply) == "Not yet."


@pytest.mark.asyncio
async def test_lost_summary_is_rebuilt_instead_of_telling_the_patient_to_confirm(chat):
    def reply(kw, ref):
        if "No booking summary is waiting" in json.dumps(kw["system"]) + json.dumps(kw["messages"]):
            return {"intent": "booking_draft", "service": "Initial evaluation", "date": "2030-01-07",
                    "time": "10:00", "location": "Clinic", "child_name": ref("Patient"),
                    "child_dob": ref("DOB"), "parent_name": ref("Parent"),
                    "referral_name": "None", "patient_resides_in_singapore": "yes"}
        return ("Not yet. To book this appointment, reply CONFIRM only, without punctuation "
                "or other words. Other replies will not book it.")

    chat.second = reply
    await chat.main._process_message(PHONE, FIRST.format(child="Lim Kai En", parent="Ong Mei Lin"))
    chat.main.PENDING_BOOKINGS.invalidate(f"whatsapp:{PHONE}")
    await chat.main._process_message(PHONE, "I want to book it")
    last = chat.send.await_args.args[1]
    assert last.startswith("Please check these booking details:")
    assert "- Patient: Lim Kai En" in last
    assert pending(chat).awaiting_confirmation


@pytest.mark.asyncio
async def test_confirm_with_no_saved_summary_rebuilds_it(chat):
    def reply(kw, ref):
        assert "No booking summary is waiting" in json.dumps(kw["system"]) + json.dumps(kw["messages"])
        return {"intent": "booking_draft", "service": "Initial evaluation", "date": "2030-01-07",
                "time": "10:00", "location": "Clinic", "child_name": ref("Patient"),
                "child_dob": ref("DOB"), "parent_name": ref("Parent"),
                "booking_phone": re.search(r"contact reference is (<PII_[^>]+>)", kw["system"]).group(1),
                "referral_name": "None", "patient_resides_in_singapore": "yes"}

    chat.second = reply
    await chat.main._process_message(PHONE, FIRST.format(child="Lim Kai En", parent="Ong Mei Lin"))
    chat.main.PENDING_BOOKINGS.invalidate(f"whatsapp:{PHONE}")
    await chat.main._process_message(PHONE, "confirm")
    last = chat.send.await_args.args[1]
    assert last.startswith("Please check these booking details:") and "- Patient: Lim Kai En" in last
    assert "no active booking summary" not in last


def test_parent_name_comes_from_the_record_when_the_draft_has_none():
    details = {k: v for k, v in RETURNING.items() if k != "parent_name"}
    pending_booking.fill_follow_up_from_record(details, PAST)
    assert details["parent_name"] == "Ong Mei Lin"
    typed = dict(RETURNING)
    pending_booking.fill_follow_up_from_record(typed, PAST)
    assert typed["parent_name"] == RETURNING["parent_name"]


@pytest.mark.asyncio
async def test_returning_follow_up_needs_only_the_date_when_the_record_has_the_parent(chat, monkeypatch):
    monkeypatch.setattr(chat.main, "_find_past_events_by_phone", lambda phone: PAST)

    def model(**kwargs):
        chat.calls.append(kwargs)
        context = " ".join(str(m["content"]) for m in kwargs["messages"])
        assert re.search(r"Parent/guardian: <PII_", context)
        patient = re.search(r"Patient: (<PII_[^>]+>)", context).group(1)
        draft = {"intent": "booking_draft", "service": "Follow-up intervention", "date": "2030-01-07",
                 "time": "10:00", "location": "Clinic", "child_name": patient}
        return NS(content=[NS(type="text", text=json.dumps(draft))], stop_reason="end_turn")

    monkeypatch.setattr("core.ai.get_client", lambda: NS(messages=NS(create=model)))
    await chat.main._process_message(PHONE, "Please book a follow-up on 2030-01-07 at 10:00")
    reply = chat.send.await_args.args[1]
    assert reply.startswith("Please check these booking details:")
    assert "- Parent: Ong Mei Lin" in reply
