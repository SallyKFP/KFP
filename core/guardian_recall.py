"""Stop the bot asking again for a parent/guardian name the patient already gave.

The model rebuilds the booking from the conversation each turn and sometimes loses a
name that was given inside a one-line reply to a multi-item question. When it asks for
the name again, look back for the answer to the earlier request and ask the patient to
confirm that name instead of making them type it again.
"""

import re

from core.privacy import person_values_in

_ASKS_GUARDIAN = re.compile(
    r"\b(?:parent|guardian)(?:['’]s)?(?:\s+or\s+(?:parent|guardian)(?:['’]s)?)?\s+(?:full\s+)?name\b",
    re.I,
)
_ASKING = re.compile(r"\b(?:please|share|provide|send|could you|may i|what is|what's)\b|\?", re.I)


def asks_for_guardian_name(text: str) -> bool:
    return bool(_ASKS_GUARDIAN.search(text or "")) and bool(_ASKING.search(text))


def _known_other_names(consultants: list[dict], patients: list[str]) -> set[str]:
    names: set[str] = set()
    for consultant in consultants:
        full = re.sub(r"^\s*consultant\s+", "", str(consultant.get("name", "")), flags=re.I)
        names.add(full.casefold())
        names.update(part.casefold() for part in full.split())
    for patient in patients:
        names.add(patient.casefold())
    return names


def earlier_guardian_answer(
    history: list[dict], *, scope: str, consultants: list[dict], patients: list[str] = (),
) -> str | None:
    """The one name the patient gave after an earlier guardian-name request, if any.

    Consultant and patient names are excluded. More than one candidate is ambiguous, so
    nothing is returned and the normal question stands.
    """
    others = _known_other_names(consultants, list(patients))
    for index in range(len(history) - 1, -1, -1):
        message = history[index]
        if message.get("role") not in {"assistant", "staff"}:
            continue
        if not asks_for_guardian_name(str(message.get("content", ""))):
            continue
        answer = next(
            (m for m in history[index + 1:] if m.get("role") == "user"), None,
        )
        if answer is None:
            continue
        candidates = [
            name for name in person_values_in([answer], scope=scope)
            if name.casefold() not in others
            and not all(part.casefold() in others for part in name.split())
        ]
        return candidates[0] if len(candidates) == 1 else None
    return None


def confirm_question(name: str) -> str:
    return (
        f"I have {name} as the parent or guardian's full name. Is that right? "
        "Reply yes to confirm, or send the correct full name."
    )
