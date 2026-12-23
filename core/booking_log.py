"""Fixed-message logging of which booking field was dropped, never its value.

Application logs must be constant strings (see core/logging_config.py), so each
field has its own literal message here.
"""

import logging

logger = logging.getLogger(__name__)

_PRIVACY_DROPPED = {
    "child_name": lambda: logger.warning("Booking draft field dropped by privacy layer: patient name"),
    "parent_name": lambda: logger.warning("Booking draft field dropped by privacy layer: parent name"),
    "child_dob": lambda: logger.warning("Booking draft field dropped by privacy layer: patient date of birth"),
    "booking_phone": lambda: logger.warning("Booking draft field dropped by privacy layer: booking phone"),
    "referral_name": lambda: logger.warning("Booking draft field dropped by privacy layer: referral"),
}

_NOT_GIVEN = {
    "child_name": lambda: logger.warning("Booking draft value ignored, patient did not give it, saved value kept: patient name"),
    "parent_name": lambda: logger.warning("Booking draft value ignored, patient did not give it, saved value kept: parent name"),
    "child_dob": lambda: logger.warning("Booking draft value ignored, patient did not give it, saved value kept: patient date of birth"),
    "booking_phone": lambda: logger.warning("Booking draft value ignored, patient did not give it, saved value kept: booking phone"),
}

_REJECTED = {
    "service": lambda: logger.warning("Booking draft rejected, saved booking kept: service"),
    "date": lambda: logger.warning("Booking draft rejected, saved booking kept: date"),
    "time": lambda: logger.warning("Booking draft rejected, saved booking kept: time"),
    "child_name": lambda: logger.warning("Booking draft rejected, saved booking kept: patient name"),
    "child_dob": lambda: logger.warning("Booking draft rejected, saved booking kept: patient date of birth"),
    "parent_name": lambda: logger.warning("Booking draft rejected, saved booking kept: parent name"),
    "referral_name": lambda: logger.warning("Booking draft rejected, saved booking kept: referral"),
    "patient_resides_in_singapore": lambda: logger.warning("Booking draft rejected, saved booking kept: residency"),
    "location": lambda: logger.warning("Booking draft rejected, saved booking kept: location"),
    "booking_phone": lambda: logger.warning("Booking draft rejected, saved booking kept: booking phone"),
    "consultant": lambda: logger.warning("Booking draft rejected, saved booking kept: consultant"),
    "patient_age_group": lambda: logger.warning("Booking draft rejected, saved booking kept: patient age range"),
    "observations": lambda: logger.warning("Booking draft rejected, saved booking kept: note"),
}


def dropped_by_privacy(field: str) -> None:
    (_PRIVACY_DROPPED.get(field) or (lambda: logger.warning("Booking draft field dropped by privacy layer: other")))()


def not_given(field: str) -> None:
    (_NOT_GIVEN.get(field) or (lambda: logger.warning("Booking draft value ignored, patient did not give it: other")))()


def rejected(field: str) -> None:
    (_REJECTED.get(field) or (lambda: logger.warning("Booking draft rejected, saved booking kept: other")))()
