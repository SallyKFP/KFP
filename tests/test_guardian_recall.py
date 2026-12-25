"""A guardian name given in a one-line reply is confirmed back, never asked for again."""

import pytest

from core import privacy
from core.guardian_recall import asks_for_guardian_name, confirm_question, earlier_guardian_answer

SCOPE = "whatsapp:6585280976"
CONSULTANTS = [{"name": "Consultant Sarah Wong"}, {"name": "Consultant Serena Kwa"}]
ASK = (
    "Hi Hang, I can help with a follow-up on Tuesday, 29 December 2026. Please let me know:\n\n"
    "1. Which hour you'd prefer on 29 December, such as 3:00 PM or 4:00 PM\n"
    "2. Your consultant preference: Sarah Wong, Serena Kwa, or no preference\n"
    "3. The parent or guardian's full name\n\nOnce I have these, I'll check availability."
)
LATER_ASK = (
    "Thanks, Hang. For the follow-up with Consultant Serena on Tuesday, 29 December 2026 at "
    "3:00 PM, please share the parent or guardian's full name."
)


@pytest.fixture(autouse=True)
def isolated_store(monkeypatch):
    store = privacy.MappingStore()
    monkeypatch.setattr(privacy, "get_mapping_store", lambda: store)


def build_history(*turns):
    history = []
    for role, text in turns:
        safe = privacy.sanitize_message(
            text, role=role, scope=SCOPE, previous=list(history), config={}, knowledge="",
        )
        history.append({"role": role, "content": safe})
    return history


@pytest.mark.parametrize("reply", [
    "4pm, Serena, Julian Yu",
    "4pm, serena, julian yu",
    "4pm; Serena; Julian Yu",
    "3pm\nSerena\nJulian Yu",
    "Julian Yu, 4pm, Serena",
])
def test_name_in_one_line_reply_is_recalled(reply):
    history = build_history(
        ("assistant", ASK), ("user", reply),
        ("assistant", "These times are not booked or reserved yet."),
        ("user", "29 Dec 3pm"),
        ("assistant", "May I use this WhatsApp number as the booking contact number?"),
        ("user", "Yes"),
    )
    name = earlier_guardian_answer(history, scope=SCOPE, consultants=CONSULTANTS)
    assert name is not None and name.casefold() == "julian yu"
    assert "Julian Yu".casefold() in confirm_question(name).casefold()


def test_consultant_alone_is_not_the_guardian():
    history = build_history(("assistant", ASK), ("user", "4pm, Serena"))
    assert earlier_guardian_answer(history, scope=SCOPE, consultants=CONSULTANTS) is None


def test_patient_name_is_not_the_guardian():
    history = build_history(("assistant", ASK), ("user", "4pm, Serena, Hang Tan"))
    assert earlier_guardian_answer(
        history, scope=SCOPE, consultants=CONSULTANTS, patients=["Hang Tan"]) is None


def test_no_earlier_request_means_nothing_to_recall():
    history = build_history(("user", "hello"))
    assert earlier_guardian_answer(history, scope=SCOPE, consultants=CONSULTANTS) is None


def test_yes_to_the_confirmation_is_not_treated_as_a_name():
    history = build_history(
        ("assistant", ASK), ("user", "4pm, Serena, Julian Yu"),
        ("assistant", confirm_question("Julian Yu")), ("user", "yes"),
    )
    assert earlier_guardian_answer(history, scope=SCOPE, consultants=CONSULTANTS) is None


@pytest.mark.parametrize("text,expected", [
    (LATER_ASK, True),
    ("Please share the parent's full name.", True),
    ("What is the guardian's full name?", True),
    ("Your booking is confirmed.", False),
    ("The parent or guardian's name is recorded.", False),
])
def test_detects_a_guardian_name_request(text, expected):
    assert asks_for_guardian_name(text) is expected
