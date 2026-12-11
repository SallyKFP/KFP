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


def test_booking_cancellation_policy_covers_weekdays_and_weekends():
    policy = load_config()["booking"]["cancellation_policy"]

    assert "weekday and weekend appointments" in policy
    assert "Within or exactly 36 hours" in policy
    assert "cancellation with a valid medical certificate (MC) does not incur a cancellation charge" in policy
    assert "Without a valid MC, a patient-requested cancellation incurs a charge" in policy
    assert "automatic cancellation because attendance was not confirmed" in policy
    assert "cancellations/reschedulements are allowed more than 36 hours" in policy
    assert "rescheduling is allowed with a valid MC" in policy
    assert "Prepaid Saturday appointments are non-refundable if cancelled" in policy
    assert "including cancellations with an MC and automatic cancellations" in policy
    assert "rescheduled to another available time slot under the same rules" in policy
    assert "A patient residing in Singapore" not in policy
