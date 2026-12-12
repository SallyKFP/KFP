import os
import pytest
from pathlib import Path
from config.loader import load_config, ConfigError

MINIMAL_CONFIG = """
client:
  name: "Test Client"
  timezone: "America/Argentina/Buenos_Aires"
modules:
  booking: false
  payments: false
  reminders: false
"""

def test_load_minimal_config(tmp_path):
    f = tmp_path / "config.yaml"
    f.write_text(MINIMAL_CONFIG)
    config = load_config(f)
    assert config["client"]["name"] == "Test Client"
    assert config["modules"]["booking"] is False

def test_env_var_substitution(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_TOKEN", "abc123")
    f = tmp_path / "config.yaml"
    f.write_text('token: "${MY_TOKEN}"')
    config = load_config(f)
    assert config["token"] == "abc123"

def test_missing_env_var_raises(tmp_path):
    f = tmp_path / "config.yaml"
    f.write_text('token: "${NONEXISTENT_VAR_XYZ}"')
    with pytest.raises(ConfigError, match="NONEXISTENT_VAR_XYZ"):
        load_config(f)

def test_file_not_found_raises():
    with pytest.raises(ConfigError):
        load_config(Path("/nonexistent/config.yaml"))


def test_booking_cancellation_policy_uses_requested_wording():
    policy = load_config()["booking"]["cancellation_policy"]

    assert policy == (
        "You can cancel and reschedule without incurring any cancellation fees if it is done with more than 36 hours notice.\n\n"
        "Within or at 36 hours, a cancellation or reschedulement with a valid medical certificate (MC) will not incur a cancellation fee.\n\n"
        "Without a valid MC, any cancellation or reschedulement will incur fees equal to 100% of the physiotherapy fee.\n\n"
        "To reschedule, the appointment must be cancelled and rebooked from scratch, providing all booking details again.\n\n"
        "For all Saturday appointment related queries, please contact the consultants at your next appointment."
    )
