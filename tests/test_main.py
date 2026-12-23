import asyncio
import time
import os
import json
import hashlib
import hmac
import re
import pytest
from fastapi.testclient import TestClient

from core.handover import HANDOVER_PLACEHOLDER

os.environ.setdefault("ANTHROPIC_API_KEY", "test")
os.environ.setdefault("WHATSAPP_ACCESS_TOKEN", "test")
os.environ.setdefault("WHATSAPP_PHONE_NUMBER_ID", "123")
os.environ.setdefault("WHATSAPP_VERIFY_TOKEN", "mytoken")
os.environ.setdefault("WHATSAPP_APP_SECRET", "appsecret")
os.environ.setdefault("INTERNAL_SECRET", "internalsecret")
os.environ.setdefault("GOOGLE_CALENDAR_ID", "test@calendar")
os.environ.setdefault("GOOGLE_CALENDAR_OWNER_EMAIL", "test@test.com")

from core.main import app, parse_contact_lines

client = TestClient(app)


def test_parse_contact_lines():
    contacts, skipped = parse_contact_lines(
        'phone,name\n+65 9123 4567,"Jamie Tan"\n91234567\n0812-3456-789;Budi\n12345678901234567\n'
    )
    assert contacts == [("6591234567", "Jamie Tan"), ("628123456789", "Budi")]
    assert skipped == ["12345678901234567"]


def test_contact_warning_shows_singapore_time_and_handles_missing_timestamp():
    from datetime import datetime, timezone
    from core.main import _contact_row_html

    contact = {
        "channel": "whatsapp",
        "contact_id": "15551234567",
        "bot_enabled": False,
        "context_gaps": [
            {
                "sender": "patient",
                "message_type": "reaction",
                "sent_at": int(datetime(2026, 12, 12, 11, 22, tzinfo=timezone.utc).timestamp()),
                "status": "unavailable",
                "message_id": "reaction-1",
            },
            {
                "sender": "patient",
                "message_type": "image",
                "sent_at": 1700000000,
                "status": "pending",
                "message_id": "image-1",
            },
            {
                "sender": "patient",
                "message_type": "document",
                "sent_at": None,
                "status": "unavailable",
                "message_id": "document-1",
            },
        ],
    }

    result = _contact_row_html(contact, "csrf")

    assert "patient, reaction, 12 Dec 2026 19:22 SGT (GMT+8) — unavailable" in result
    assert "patient, image, 15 Nov 2023 06:13 SGT (GMT+8) — not confirmed saved" in result
    assert "patient, document, time unavailable — unavailable" in result


@pytest.fixture(autouse=True)
def isolated_pending_bookings(monkeypatch):
    from core.pending_booking import PendingBookings
    store = PendingBookings(clock=lambda: 0.0)
    monkeypatch.setattr("core.main.PENDING_BOOKINGS", store)
    return store


def booking_details(**overrides):
    return {
        "service": "Initial evaluation", "date": "2026-11-23", "time": "10:00",
        "child_name": "Jane", "child_dob": "2020-05-03", "parent_name": "Alex",
        "referral_name": "None", "patient_resides_in_singapore": "yes",
        "location": "Main Office", "booking_phone": "+6591234567", **overrides,
    }


def test_health_check():
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_dashboard_shows_only_on_off_switches(dashboard_client, mocker, monkeypatch):
    store = mocker.MagicMock()
    store.get_global_enabled.return_value = True
    store.list_contacts.return_value = [
        {
            "channel": "whatsapp",
            "contact_id": "15551234567",
            "contact_label": "Alex <b>",
            "canonical_label": "",
            "whatsapp_profile_name": "Alex Profile",
            "bot_enabled": False,
        },
        {
            "channel": "whatsapp",
            "contact_id": "15557654321",
            "contact_label": None,
            "canonical_label": "Jane Tan (Alex Tan)",
            "whatsapp_profile_name": "Meta Nickname",
            "bot_enabled": True,
        },
    ]
    monkeypatch.setattr("core.main._dashboard_store", store)
    test_client = dashboard_client
    response = test_client.get("/dashboard", follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"] == "/dashboard/login"
    resp = test_client.get(response.headers["location"])
    csrf_token = re.search(r'name="csrf_token" value="([^"]+)"', resp.text).group(1)
    test_client.post(
        "/dashboard/login",
        data={
            "username": "staff",
            "password": "test-dashboard-password",
            "csrf_token": csrf_token,
        },
    )
    resp = test_client.get("/dashboard")
    assert resp.status_code == 200
    assert resp.headers["cache-control"] == "no-store"
    assert "Sign out" in resp.text
    assert "Sally ON" in resp.text
    assert "Sally OFF" in resp.text
    assert "Turn off" in resp.text
    assert "Alex &lt;b&gt;" in resp.text
    assert "Existing label not yet verified" in resp.text
    assert "WhatsApp profile: Alex Profile" in resp.text
    assert "Jane Tan (Alex Tan)" in resp.text
    assert "WhatsApp profile: Meta Nickname" in resp.text
    assert 'name="canonical_label"' in resp.text
    assert "Preview only" not in resp.text

    csrf = re.search(r'name="csrf_token" value="([^"]+)"', resp.text).group(1)
    toggled = test_client.post(
        "/dashboard/switch",
        data={"csrf_token": csrf, "scope": "global", "enabled": "false"},
        follow_redirects=False,
    )
    assert toggled.status_code == 303
    store.set_global_enabled.assert_called_once_with(False)
    store.set_contact_enabled.return_value = True
    test_client.post(
        "/dashboard/switch",
        data={
            "csrf_token": csrf, "scope": "contact", "channel": "whatsapp",
            "contact_id": "15551234567", "enabled": "true",
        },
    )
    store.set_contact_enabled.assert_called_once_with("whatsapp", "15551234567", True)
    bad = test_client.post(
        "/dashboard/switch",
        data={"csrf_token": "wrong", "scope": "global", "enabled": "true"},
    )
    assert bad.status_code == 403


def test_dashboard_saves_canonical_whatsapp_label(dashboard_client, mocker, monkeypatch):
    store = mocker.MagicMock()
    store.get_global_enabled.return_value = True
    store.get_new_contacts_enabled.return_value = True
    store.list_contacts.return_value = []
    store.set_canonical_contact_label.return_value = True
    monkeypatch.setattr("core.main._dashboard_store", store)
    _dashboard_login_as(dashboard_client, "staff", "test-dashboard-password")
    dashboard = dashboard_client.get("/dashboard")

    response = dashboard_client.post(
        "/dashboard/contact-label",
        data={
            "csrf_token": _dashboard_csrf(dashboard),
            "channel": "whatsapp",
            "contact_id": "6591234567",
            "canonical_label": "Jane Tan (Alex Tan)",
        },
        follow_redirects=False,
    )

    assert response.status_code == 303
    store.set_canonical_contact_label.assert_called_once_with(
        "whatsapp", "6591234567", "Jane Tan (Alex Tan)"
    )


@pytest.mark.asyncio
async def test_confirmed_booking_saves_patient_parent_label(mocker, monkeypatch):
    store = mocker.MagicMock()
    store.set_canonical_contact_label.return_value = True
    monkeypatch.setattr("core.main._dashboard_store", store)

    from core.main import _save_confirmed_contact_label

    await _save_confirmed_contact_label("6591234567", "Jane   Tan", "Alex Tan")

    store.set_canonical_contact_label.assert_called_once_with(
        "whatsapp", "6591234567", "Jane Tan (Alex Tan)"
    )


def test_dashboard_switch_requires_login(dashboard_client):
    response = dashboard_client.post(
        "/dashboard/switch", data={"scope": "global", "enabled": "false"}, follow_redirects=False
    )
    assert response.status_code == 303
    assert response.headers["location"] == "/dashboard/login"


@pytest.fixture
def dashboard_client(monkeypatch):
    monkeypatch.delenv("DASHBOARD_ACCOUNTS", raising=False)
    monkeypatch.setenv("DASHBOARD_USERNAME", "staff")
    monkeypatch.setenv("DASHBOARD_PASSWORD", "test-dashboard-password")
    monkeypatch.setenv("DASHBOARD_SESSION_SECRET", "test-session-secret-" * 3)
    return TestClient(app, base_url="https://testserver")


def _dashboard_csrf(response):
    return re.search(r'name="csrf_token" value="([^"]+)"', response.text).group(1)


def test_dashboard_requires_login_and_supports_logout(dashboard_client):
    response = dashboard_client.get("/dashboard", follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"] == "/dashboard/login"

    login_page = dashboard_client.get("/dashboard/login")
    csrf_token = _dashboard_csrf(login_page)
    response = dashboard_client.post(
        "/dashboard/login",
        data={
            "username": "staff",
            "password": "test-dashboard-password",
            "csrf_token": csrf_token,
        },
        follow_redirects=False,
    )
    assert response.status_code == 303
    dashboard = dashboard_client.get("/dashboard")
    assert dashboard.status_code == 200
    assert "Sign out" in dashboard.text
    cookie_header = dashboard.headers.get("set-cookie", "").lower()
    assert "secure" in cookie_header
    assert "httponly" in cookie_header
    assert "samesite=lax" in cookie_header
    logout_response = dashboard_client.post(
        "/dashboard/logout",
        data={"csrf_token": _dashboard_csrf(dashboard)},
        follow_redirects=False,
    )
    assert logout_response.status_code == 303
    assert dashboard_client.get(
        "/dashboard", follow_redirects=False
    ).headers["location"] == "/dashboard/login"


def test_dashboard_rejects_bad_credentials(dashboard_client):
    login_page = dashboard_client.get("/dashboard/login")
    response = dashboard_client.post(
        "/dashboard/login",
        data={
            "username": "staff",
            "password": "wrong-password",
            "csrf_token": _dashboard_csrf(login_page),
        },
    )
    assert response.status_code == 401
    assert "username or password is incorrect" in response.text
    assert "wrong-password" not in response.text
    assert dashboard_client.get("/dashboard", follow_redirects=False).status_code == 303


def test_dashboard_rejects_invalid_csrf_token(dashboard_client):
    response = dashboard_client.post(
        "/dashboard/login",
        data={
            "username": "staff",
            "password": "test-dashboard-password",
            "csrf_token": "invalid",
        },
    )
    assert response.status_code == 400
    assert dashboard_client.get("/dashboard", follow_redirects=False).status_code == 303


def test_dashboard_is_unavailable_without_secure_credentials(monkeypatch):
    for name in (
        "DASHBOARD_ACCOUNTS",
        "DASHBOARD_USERNAME",
        "DASHBOARD_PASSWORD",
        "DASHBOARD_SESSION_SECRET",
    ):
        monkeypatch.delenv(name, raising=False)
    response = TestClient(app).get("/dashboard")
    assert response.status_code == 503
    assert "DASHBOARD_SESSION_SECRET" in response.text


def _dashboard_login_as(test_client, username, password):
    login_page = test_client.get("/dashboard/login")
    return test_client.post(
        "/dashboard/login",
        data={"username": username, "password": password, "csrf_token": _dashboard_csrf(login_page)},
        follow_redirects=False,
    )


def test_dashboard_individual_accounts(dashboard_client, monkeypatch):
    monkeypatch.setenv(
        "DASHBOARD_ACCOUNTS",
        json.dumps({"alice": "alice-password-123", "bob": "bob-password-123"}),
    )
    assert _dashboard_login_as(dashboard_client, "alice", "bob-password-123").status_code == 401
    assert _dashboard_login_as(dashboard_client, "staff", "test-dashboard-password").status_code == 401
    assert _dashboard_login_as(dashboard_client, "alice", "alice-password-123").status_code == 303
    assert dashboard_client.get("/dashboard").status_code == 200
    dashboard = dashboard_client.get("/dashboard")
    dashboard_client.post("/dashboard/logout", data={"csrf_token": _dashboard_csrf(dashboard)})
    assert _dashboard_login_as(dashboard_client, "bob", "bob-password-123").status_code == 303
    assert dashboard_client.get("/dashboard").status_code == 200


def test_removing_another_account_does_not_revoke_session(dashboard_client, monkeypatch):
    monkeypatch.setenv(
        "DASHBOARD_ACCOUNTS",
        json.dumps({"alice": "alice-password-123", "bob": "bob-password-123"}),
    )
    assert _dashboard_login_as(dashboard_client, "bob", "bob-password-123").status_code == 303
    monkeypatch.setenv("DASHBOARD_ACCOUNTS", json.dumps({"bob": "bob-password-123"}))
    assert dashboard_client.get("/dashboard").status_code == 200


@pytest.mark.parametrize(
    "accounts",
    ["", "{", "{}", "[]", '{"alice":"short"}', '{"alice":123}',
     '{"alice":"password-long-one","alice":"password-long-two"}'],
)
def test_invalid_dashboard_accounts_fail_closed(dashboard_client, monkeypatch, accounts):
    monkeypatch.setenv("DASHBOARD_ACCOUNTS", accounts)
    assert dashboard_client.get("/dashboard").status_code == 503
    assert dashboard_client.get("/dashboard/login").status_code == 503


@pytest.mark.parametrize("change", ["removed", "password_changed", "invalid_config"])
def test_dashboard_account_changes_revoke_session(dashboard_client, monkeypatch, change):
    monkeypatch.setenv(
        "DASHBOARD_ACCOUNTS",
        json.dumps({"alice": "alice-password-123", "bob": "bob-password-123"}),
    )
    assert _dashboard_login_as(dashboard_client, "alice", "alice-password-123").status_code == 303
    dashboard = dashboard_client.get("/dashboard")
    csrf = _dashboard_csrf(dashboard)
    if change == "removed":
        new_accounts = {"bob": "bob-password-123"}
    elif change == "password_changed":
        new_accounts = {"alice": "different-password-123", "bob": "bob-password-123"}
    else:
        new_accounts = {}
    monkeypatch.setenv("DASHBOARD_ACCOUNTS", json.dumps(new_accounts))
    for path in ("/dashboard/switch", "/dashboard/import"):
        response = dashboard_client.post(path, data={"csrf_token": csrf}, follow_redirects=False)
        assert response.status_code == 303
        assert response.headers["location"] == "/dashboard/login"
    response = dashboard_client.get("/dashboard", follow_redirects=False)
    assert response.status_code == (503 if change == "invalid_config" else 303)


def test_configured_database_is_initialized_on_app_startup(mocker, monkeypatch):
    from core.main import app

    monkeypatch.setenv("DATABASE_URL", "postgresql://test")
    mocker.patch("core.main.CONFIG", {"modules": {"reminders": False}})
    store = mocker.MagicMock()
    mocker.patch("core.main.DashboardStore", return_value=store)

    with TestClient(app) as app_client:
        assert app_client.get("/").status_code == 200

    store.initialize.assert_called_once_with()


def test_privacy_is_warm_before_app_accepts_requests(mocker, monkeypatch):
    from core.main import KNOWLEDGE

    config = {"modules": {"reminders": False}}
    monkeypatch.setattr("core.main.CONFIG", config)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    warm = mocker.patch("core.main.warm_privacy")
    with TestClient(app) as app_client:
        warm.assert_called_once_with(config, KNOWLEDGE)
        assert app_client.get("/").status_code == 200


def test_privacy_warmup_failure_prevents_app_startup(mocker, monkeypatch):
    from core.privacy import PrivacyError

    monkeypatch.setenv("DATABASE_URL", "postgresql://test")
    mocker.patch("core.main.warm_privacy", side_effect=PrivacyError())
    store = mocker.patch("core.main.DashboardStore")
    with pytest.raises(PrivacyError), TestClient(app):
        pytest.fail("App served requests before privacy warmup succeeded")
    store.assert_not_called()


def test_daily_reminder_scheduler_targets_nine_am_singapore():
    from datetime import datetime
    import pytz

    from core.main import _seconds_until_next_reminder

    timezone = pytz.timezone("Asia/Singapore")
    before_nine = timezone.localize(datetime(2026, 11, 6, 8, 30))
    after_nine = timezone.localize(datetime(2026, 11, 6, 9, 1))

    assert _seconds_until_next_reminder(before_nine, "Asia/Singapore") == 30 * 60
    assert _seconds_until_next_reminder(after_nine, "Asia/Singapore") == (
        23 * 60 * 60 + 59 * 60
    )


def test_reminder_endpoint_sends_only_whatsapp_reminders(mocker, monkeypatch):
    config = {
        "modules": {"booking": True, "reminders": True},
    }
    mocker.patch("core.main.CONFIG", config)
    mock_calendar = mocker.MagicMock()
    mocker.patch("core.main._get_calendar_client", return_value=mock_calendar)
    whatsapp_reminders = mocker.patch(
        "core.main.send_reminders",
        new_callable=mocker.AsyncMock,
        return_value=2,
    )
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-telegram-token")

    response = client.post(
        "/internal/send-reminders",
        headers={"X-Internal-Secret": "internalsecret"},
    )

    assert response.status_code == 200
    assert response.json() == {"sent": 2}
    whatsapp_reminders.assert_awaited_once_with(
        config,
        mock_calendar._service,
        mocker.ANY,
        should_send=mocker.ANY,
        schedule_followup=mocker.ANY,
        record_sent=mocker.ANY,
    )


def test_reminder_endpoint_skips_telegram_without_token(mocker, monkeypatch):
    mocker.patch("core.main.CONFIG", {"modules": {"booking": True, "reminders": True}})
    mock_calendar = mocker.MagicMock()
    mocker.patch("core.main._get_calendar_client", return_value=mock_calendar)
    mocker.patch("core.main.send_reminders", new_callable=mocker.AsyncMock, return_value=2)
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)

    response = client.post(
        "/internal/send-reminders",
        headers={"X-Internal-Secret": "internalsecret"},
    )

    assert response.status_code == 200
    assert response.json() == {"sent": 2}


def test_webhook_verification():
    resp = client.get("/webhook", params={
        "hub.mode": "subscribe",
        "hub.verify_token": "mytoken",
        "hub.challenge": "12345",
    })
    assert resp.status_code == 200
    assert resp.text == "12345"


def test_webhook_verification_wrong_token():
    resp = client.get("/webhook", params={
        "hub.mode": "subscribe",
        "hub.verify_token": "wrong",
        "hub.challenge": "12345",
    })
    assert resp.status_code == 403


def test_webhook_invalid_signature():
    resp = client.post(
        "/webhook",
        content=b'{"test": "data"}',
        headers={"X-Hub-Signature-256": "sha256=invalid", "Content-Type": "application/json"},
    )
    assert resp.status_code == 403


def test_360dialog_webhook_uses_platform_signature(mocker, monkeypatch):
    secret = "360dialog-platform-secret"
    monkeypatch.setattr("core.main.WHATSAPP_PROVIDER", "360dialog")
    monkeypatch.setattr("core.main.WHATSAPP_WEBHOOK_SECRET", secret)
    monkeypatch.setattr("core.main._sally_should_reply", mocker.AsyncMock(return_value=True))
    process = mocker.patch("core.main._process_message", new_callable=mocker.AsyncMock)
    body = _whatsapp_text_body().encode()
    signature = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()

    response = client.post(
        "/webhook",
        content=body,
        headers={"x-360dialog-signature": signature, "Content-Type": "application/json"},
    )

    assert response.status_code == 200
    process.assert_awaited_once_with(
        "15551234567", "I need help from a consultant", message_id="wamid.test-message"
    )


def test_webhook_status_update_ignored():
    body = json.dumps({
        "entry": [{"changes": [{"value": {"statuses": [{"status": "delivered"}]}}]}]
    }).encode()
    sig = "sha256=" + hmac.new(b"appsecret", body, hashlib.sha256).hexdigest()
    resp = client.post(
        "/webhook",
        content=body,
        headers={"X-Hub-Signature-256": sig, "Content-Type": "application/json"},
    )
    assert resp.status_code == 200


def _echo_change(*echoes):
    return {
        "field": "smb_message_echoes",
        "value": {
            "metadata": {"phone_number_id": "123"},
            "message_echoes": list(echoes),
        },
    }


def _post_signed_webhook(payload):
    body = json.dumps(payload).encode()
    signature = "sha256=" + hmac.new(b"appsecret", body, hashlib.sha256).hexdigest()
    return client.post(
        "/webhook", content=body,
        headers={"X-Hub-Signature-256": signature, "Content-Type": "application/json"},
    )


def test_revoke_webhook_removes_message_even_when_chat_is_off(mocker, monkeypatch):
    history = mocker.MagicMock()
    monkeypatch.setattr("core.main.HISTORY", history)
    should_reply = mocker.patch("core.main._sally_should_reply", new_callable=mocker.AsyncMock)
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    payload = {"entry": [{"changes": [{"value": {"messages": [{
        "from": "15551234567", "id": "revoke-id", "type": "revoke",
        "revoke": {"original_message_id": "original-id"},
    }]}}]}]}

    assert _post_signed_webhook(payload).status_code == 200
    history.revoke.assert_called_once_with("15551234567", "original-id")
    should_reply.assert_not_awaited()
    send.assert_not_awaited()


def test_revoke_webhook_returns_error_when_history_is_unavailable(mocker, monkeypatch):
    from core.privacy import PrivacyError
    history = mocker.MagicMock()
    history.revoke.side_effect = PrivacyError()
    monkeypatch.setattr("core.main.HISTORY", history)
    payload = {"entry": [{"changes": [{"value": {"messages": [{
        "from": "15551234567", "id": "revoke-id", "type": "revoke",
        "revoke": {"original_message_id": "original-id"},
    }]}}]}]}

    assert _post_signed_webhook(payload).status_code == 503


def test_revoke_webhook_rejects_missing_original_message_id(mocker, monkeypatch):
    history = mocker.MagicMock()
    monkeypatch.setattr("core.main.HISTORY", history)
    payload = {"entry": [{"changes": [{"value": {"messages": [{
        "from": "15551234567", "type": "revoke", "revoke": {},
    }]}}]}]}

    assert _post_signed_webhook(payload).status_code == 400
    history.revoke.assert_not_called()


def test_revoke_and_later_message_in_same_webhook_are_both_handled(mocker, monkeypatch):
    history = mocker.MagicMock()
    monkeypatch.setattr("core.main.HISTORY", history)
    monkeypatch.setattr("core.main._sally_should_reply", mocker.AsyncMock(return_value=True))
    process = mocker.patch("core.main._process_message", new_callable=mocker.AsyncMock)
    payload = json.loads(_whatsapp_text_body())
    messages = payload["entry"][0]["changes"][0]["value"]["messages"]
    messages.insert(0, {
        "from": "15551234567", "id": "revoke-id", "type": "revoke",
        "revoke": {"original_message_id": "original-id"},
    })

    assert _post_signed_webhook(payload).status_code == 200
    history.revoke.assert_called_once_with("15551234567", "original-id")
    process.assert_awaited_once_with(
        "15551234567", "I need help from a consultant", message_id="wamid.test-message"
    )


def test_revoking_a_processed_message_removes_it_from_whatsapp_history(mocker, monkeypatch):
    from core import privacy
    from core.history import InMemoryHistory

    monkeypatch.setattr(privacy, "get_mapping_store", lambda: privacy.MappingStore())
    detector = mocker.MagicMock()
    detector.public_values.return_value = set()
    detector.spans.return_value = []
    monkeypatch.setattr(privacy, "get_detector", lambda: detector)
    history = InMemoryHistory()
    monkeypatch.setattr("core.main.HISTORY", history)
    monkeypatch.setattr("core.main._sally_should_reply", mocker.AsyncMock(return_value=True))
    mocker.patch("core.main._handle_whatsapp_attendance_confirmation",
                 new_callable=mocker.AsyncMock, return_value=False)
    mocker.patch("core.main.get_ai_response", return_value="Thank you.")
    mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    mocker.patch("core.main.CONFIG", {"modules": {"booking": False}})
    payload = json.loads(_whatsapp_text_body())
    assert _post_signed_webhook(payload).status_code == 200
    assert history.get("15551234567")[0]["content"] == "I need help from a consultant"

    revoke = {"entry": [{"changes": [{"value": {"messages": [{
        "from": "15551234567", "type": "revoke",
        "revoke": {"original_message_id": "wamid.test-message"},
    }]}}]}]}
    assert _post_signed_webhook(revoke).status_code == 200
    assert history.get("15551234567") == [{"role": "assistant", "content": "Thank you."}]


def test_revoke_before_original_message_does_not_generate_a_reply(mocker, monkeypatch):
    from core.history import InMemoryHistory

    history = InMemoryHistory()
    monkeypatch.setattr("core.main.HISTORY", history)
    monkeypatch.setattr("core.main._sally_should_reply", mocker.AsyncMock(return_value=True))
    ai = mocker.patch("core.main.get_ai_response")
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    payload = json.loads(_whatsapp_text_body())
    messages = payload["entry"][0]["changes"][0]["value"]["messages"]
    messages.insert(0, {
        "from": "15551234567", "type": "revoke",
        "revoke": {"original_message_id": "wamid.test-message"},
    })

    assert _post_signed_webhook(payload).status_code == 200
    assert history.get("15551234567") == []
    ai.assert_not_called()
    send.assert_not_awaited()


def test_message_echo_pauses_each_recipient_across_entries(mocker, monkeypatch):
    store = mocker.MagicMock()
    monkeypatch.setattr("core.main._dashboard_store", store)
    process = mocker.patch("core.main._process_message", new_callable=mocker.AsyncMock)
    payload = {"entry": [
        {"changes": [
            {"field": "other", "value": {}},
            _echo_change(
                {"id": "echo-1", "from": "6591111111", "to": "6591234567", "type": "text"},
                {"id": "echo-2", "from": "6591111111", "to": "6598765432", "type": "image"},
            ),
        ]},
        {"changes": [_echo_change({"id": "echo-3", "to": "628123456789", "type": "text"})]},
    ]}

    response = _post_signed_webhook(payload)

    assert response.status_code == 200
    assert store.begin_handover_capture.call_args_list == [
        mocker.call("6591234567", "echo-1", "staff", "text", None),
        mocker.call("6598765432", "echo-2", "staff", "image", None),
        mocker.call("628123456789", "echo-3", "staff", "text", None),
    ]
    process.assert_not_awaited()


@pytest.mark.parametrize("reason", ["missing_store", "database_error"])
def test_message_echo_returns_error_if_pause_cannot_be_saved(mocker, monkeypatch, reason):
    store = mocker.MagicMock() if reason == "database_error" else None
    if store is not None:
        store.begin_handover_capture.side_effect = RuntimeError("database unavailable")
    monkeypatch.setattr("core.main._dashboard_store", store)
    payload = {"entry": [{"changes": [_echo_change({"id": "echo-1", "to": "6591234567"})]}]}

    assert _post_signed_webhook(payload).status_code == 503


@pytest.mark.parametrize("echo", [{}, {"id": "echo-1"}, {"id": "", "to": "6591234567"},
                                   {"id": "echo-1", "to": "not-a-number"}])
def test_message_echo_rejects_malformed_entries(mocker, monkeypatch, echo):
    store = mocker.MagicMock()
    monkeypatch.setattr("core.main._dashboard_store", store)
    response = _post_signed_webhook({"entry": [{"changes": [_echo_change(echo)]}]})
    assert response.status_code == 400
    store.begin_handover_capture.assert_not_called()


def test_message_echo_rejects_wrong_number_and_invalid_signature(mocker, monkeypatch):
    store = mocker.MagicMock()
    monkeypatch.setattr("core.main._dashboard_store", store)
    change = _echo_change({"id": "echo-1", "to": "6591234567"})
    change["value"]["metadata"]["phone_number_id"] = "other"
    payload = {"entry": [{"changes": [change]}]}
    assert _post_signed_webhook(payload).status_code == 400
    assert client.post("/webhook", json=payload).status_code == 403
    store.begin_handover_capture.assert_not_called()


def test_message_echo_pauses_before_a_batched_incoming_message(mocker, monkeypatch):
    store = mocker.MagicMock()
    store.register_contact.return_value = False
    store.handover_event_exists.return_value = False
    monkeypatch.setattr("core.main._dashboard_store", store)
    process = mocker.patch("core.main._process_message", new_callable=mocker.AsyncMock)
    incoming = json.loads(_whatsapp_text_body())["entry"][0]["changes"][0]
    payload = {"entry": [{"changes": [
        _echo_change({"id": "echo-1", "to": "15551234567"}), incoming,
    ]}]}

    assert _post_signed_webhook(payload).status_code == 200
    assert store.begin_handover_capture.call_args_list[0] == mocker.call(
        "15551234567", "echo-1", "staff", "unknown", None
    )
    store.register_contact.assert_called_once_with("whatsapp", "15551234567", "Alex Parent")
    process.assert_not_awaited()


class HandoverFakeStore:
    def __init__(self):
        self.enabled = {}
        self.events = {}
        self.global_enabled = True

    def begin_handover_capture(self, phone, message_id, sender, message_type, sent_at):
        key = (phone, message_id)
        if key not in self.events:
            if sender == "staff":
                self.enabled[phone] = False
            self.events[key] = {
                "message_id": message_id, "sender": sender, "message_type": message_type,
                "sent_at": sent_at, "status": "pending",
            }
        return True

    def finish_handover_capture(self, phone, message_id, save):
        event = self.events[(phone, message_id)]
        if event["status"] == "pending":
            event["status"] = "saved" if save() else "gap"

    def handover_event_exists(self, phone, message_id):
        return (phone, message_id) in self.events

    def discard_deleted_handover_event(self, phone, message_id):
        event = self.events.get((phone, message_id))
        if event and event["status"] in ("pending", "gap"):
            event["status"] = "saved"

    def record_followup_patient_message(self, phone, message_id, patient_at):
        pass

    def register_contact(self, channel, phone, label=None):
        return self.enabled.setdefault(phone, True) and self.global_enabled and not self.list_handover_gaps(phone)

    def get_global_enabled(self):
        return self.global_enabled

    def set_global_enabled(self, enabled):
        self.global_enabled = enabled

    def get_new_contacts_enabled(self):
        return True

    def list_contacts(self):
        return [
            {"channel": "whatsapp", "contact_id": phone, "contact_label": None, "bot_enabled": enabled}
            for phone, enabled in self.enabled.items()
        ]

    def list_handover_gaps(self, phone):
        return [
            event for (number, _), event in self.events.items()
            if number == phone and event["status"] in ("pending", "gap")
        ]

    def list_all_handover_gaps(self):
        return [
            {"contact_id": number, **event} for (number, _), event in self.events.items()
            if event["status"] in ("pending", "gap")
        ]

    def set_contact_enabled(self, channel, phone, enabled):
        from core.dashboard_store import ContextGapError
        if enabled and self.list_handover_gaps(phone):
            raise ContextGapError()
        self.enabled[phone] = enabled
        return True

    def pause_for_handover(self, channel, phone, reason):
        self.enabled[phone] = False

    def acknowledge_handover_gaps(self, phone, expected_ids, mark_gap):
        from core.dashboard_store import ContextGapError
        gaps = self.list_handover_gaps(phone)
        if sorted(event["message_id"] for event in gaps) != sorted(expected_ids):
            raise ContextGapError()
        if gaps:
            mark_gap()
            for event in gaps:
                event["status"] = "acknowledged"


def test_human_takeover_stays_paused_until_dashboard_resume(dashboard_client, mocker, monkeypatch):
    from core import privacy
    from core.history import InMemoryHistory

    monkeypatch.setattr(privacy, "get_mapping_store", lambda: privacy.MappingStore())
    detector = mocker.MagicMock()
    detector.public_values.return_value = set()
    detector.spans.return_value = []
    monkeypatch.setattr(privacy, "get_detector", lambda: detector)
    history = InMemoryHistory()
    monkeypatch.setattr("core.main.HISTORY", history)
    store = HandoverFakeStore()
    monkeypatch.setattr("core.main._dashboard_store", store)
    process = mocker.patch("core.main._process_message", new_callable=mocker.AsyncMock)
    echo = {"entry": [{"changes": [_echo_change({
        "id": "echo-1", "to": "15551234567", "type": "text",
        "text": {"body": "Staff can help."},
    })]}]}
    incoming = json.loads(_whatsapp_text_body())
    other_incoming = json.loads(_whatsapp_text_body())
    other_value = other_incoming["entry"][0]["changes"][0]["value"]
    other_value["messages"][0]["from"] = "15557654321"

    assert _post_signed_webhook(echo).status_code == 200
    assert _post_signed_webhook(incoming).status_code == 200
    assert _post_signed_webhook(other_incoming).status_code == 200
    assert process.await_count == 1
    assert process.await_args.args[0] == "15557654321"
    assert history.get("15551234567") == [
        {"role": "staff", "content": "Staff can help."},
        {"role": "user", "content": "I need help from a consultant"},
    ]

    _dashboard_login_as(dashboard_client, "staff", "test-dashboard-password")
    dashboard = dashboard_client.get("/dashboard")
    response = dashboard_client.post("/dashboard/switch", data={
        "csrf_token": _dashboard_csrf(dashboard), "scope": "contact",
        "channel": "whatsapp", "contact_id": "15551234567", "enabled": "true",
    })
    assert response.status_code == 200
    assert _post_signed_webhook(echo).status_code == 200
    assert _post_signed_webhook(incoming).status_code == 200
    assert process.await_count == 1
    incoming["entry"][0]["changes"][0]["value"]["messages"][0]["id"] = "next-message"
    assert _post_signed_webhook(incoming).status_code == 200
    assert process.await_count == 2
    assert process.await_args.args[0] == "15551234567"


def test_missing_attachment_requires_acknowledgement_even_after_global_resume(
    dashboard_client, mocker, monkeypatch
):
    from core import privacy
    from core.history import InMemoryHistory

    monkeypatch.setattr(privacy, "get_mapping_store", lambda: privacy.MappingStore())
    detector = mocker.MagicMock()
    detector.public_values.return_value = set()
    detector.spans.return_value = []
    monkeypatch.setattr(privacy, "get_detector", lambda: detector)
    history = InMemoryHistory()
    monkeypatch.setattr("core.main.HISTORY", history)
    store = HandoverFakeStore()
    store.enabled["15551234567"] = True
    store.global_enabled = False
    monkeypatch.setattr("core.main._dashboard_store", store)
    process = mocker.patch("core.main._process_message", new_callable=mocker.AsyncMock)
    incoming = json.loads(_whatsapp_text_body())
    message = incoming["entry"][0]["changes"][0]["value"]["messages"][0]
    message.update({"id": "image-1", "type": "image", "timestamp": "1700000000"})
    assert _post_signed_webhook(incoming).status_code == 200
    assert store.list_handover_gaps("15551234567")[0]["message_type"] == "image"

    _dashboard_login_as(dashboard_client, "staff", "test-dashboard-password")
    page = dashboard_client.get("/dashboard")
    assert "Missing conversation context" in page.text
    assert "patient, image, 15 Nov 2023 06:13 SGT (GMT+8)" in page.text
    csrf = _dashboard_csrf(page)
    response = dashboard_client.post("/dashboard/switch", data={
        "csrf_token": csrf, "scope": "contact", "channel": "whatsapp",
        "contact_id": "15551234567", "enabled": "true",
    })
    assert response.status_code == 409
    assert dashboard_client.post("/dashboard/switch", data={
        "csrf_token": csrf, "scope": "global", "enabled": "true",
    }).status_code == 200
    text = json.loads(_whatsapp_text_body())
    text["entry"][0]["changes"][0]["value"]["messages"][0]["id"] = "text-after-image"
    assert _post_signed_webhook(text).status_code == 200
    process.assert_not_awaited()

    ack = {
        "csrf_token": csrf, "contact_id": "15551234567",
        "gap_id": "image-1", "acknowledge": "true",
    }
    assert dashboard_client.post("/dashboard/acknowledge-context", data={
        **ack, "acknowledge": "",
    }).status_code == 400
    assert dashboard_client.post("/dashboard/acknowledge-context", data={
        **ack, "csrf_token": "invalid",
    }).status_code == 403
    assert dashboard_client.post("/dashboard/acknowledge-context", data={
        **ack, "gap_id": "wrong-id",
    }).status_code == 409
    assert dashboard_client.post("/dashboard/acknowledge-context", data=ack).status_code == 200
    assert store.list_handover_gaps("15551234567") == []
    assert "missing from this conversation" in history.get("15551234567")[-1]["content"]
    text["entry"][0]["changes"][0]["value"]["messages"][0]["id"] = "new-message"
    assert _post_signed_webhook(text).status_code == 200
    process.assert_awaited_once()


def test_failed_handover_save_remains_pending_and_retry_finishes(mocker, monkeypatch):
    from core.privacy import PrivacyError

    history = mocker.MagicMock()
    history.add_handover.side_effect = [PrivacyError(), "saved"]
    monkeypatch.setattr("core.main.HISTORY", history)
    store = HandoverFakeStore()
    store.enabled["15551234567"] = False
    monkeypatch.setattr("core.main._dashboard_store", store)
    payload = json.loads(_whatsapp_text_body())

    assert _post_signed_webhook(payload).status_code == 503
    assert store.list_handover_gaps("15551234567")[0]["status"] == "pending"
    assert _post_signed_webhook(payload).status_code == 200
    assert store.list_handover_gaps("15551234567") == []
    assert history.add_handover.call_count == 2
    assert _post_signed_webhook(payload).status_code == 200
    assert history.add_handover.call_count == 2


def test_deleted_patient_attachment_clears_its_warning(mocker, monkeypatch):
    history = mocker.MagicMock()
    monkeypatch.setattr("core.main.HISTORY", history)
    store = HandoverFakeStore()
    store.enabled["15551234567"] = False
    monkeypatch.setattr("core.main._dashboard_store", store)
    payload = json.loads(_whatsapp_text_body())
    message = payload["entry"][0]["changes"][0]["value"]["messages"][0]
    message.update({"id": "image-1", "type": "image"})
    assert _post_signed_webhook(payload).status_code == 200
    assert len(store.list_handover_gaps("15551234567")) == 1
    revoke = {"entry": [{"changes": [{"value": {"messages": [{
        "from": "15551234567", "type": "revoke",
        "revoke": {"original_message_id": "image-1"},
    }]}}]}]}

    assert _post_signed_webhook(revoke).status_code == 200
    assert store.list_handover_gaps("15551234567") == []
    assert _post_signed_webhook(payload).status_code == 200
    assert store.list_handover_gaps("15551234567") == []
    history.revoke.assert_called_once_with("15551234567", "image-1")


def test_whatsapp_store_failure_does_not_allow_reply(mocker, monkeypatch):
    store = mocker.MagicMock()
    store.handover_event_exists.return_value = False
    store.register_contact.side_effect = RuntimeError("unavailable")
    monkeypatch.setattr("core.main._dashboard_store", store)
    process = mocker.patch("core.main._process_message", new_callable=mocker.AsyncMock)
    assert _post_signed_webhook(json.loads(_whatsapp_text_body())).status_code == 503
    process.assert_not_awaited()


def test_batched_off_messages_are_both_captured(mocker, monkeypatch):
    history = mocker.MagicMock()
    monkeypatch.setattr("core.main.HISTORY", history)
    store = HandoverFakeStore()
    store.enabled["15551234567"] = False
    monkeypatch.setattr("core.main._dashboard_store", store)
    payload = json.loads(_whatsapp_text_body())
    messages = payload["entry"][0]["changes"][0]["value"]["messages"]
    messages.append({
        "id": "second-message", "from": "15551234567", "type": "text",
        "text": {"body": "Please call me."},
    })

    assert _post_signed_webhook(payload).status_code == 200
    assert [call.args[2] for call in history.add_handover.call_args_list] == [
        "I need help from a consultant", "Please call me.",
    ]


def test_attachment_received_while_on_is_a_handover_gap(mocker, monkeypatch):
    history = mocker.MagicMock()
    monkeypatch.setattr("core.main.HISTORY", history)
    store = HandoverFakeStore()
    monkeypatch.setattr("core.main._dashboard_store", store)
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    payload = json.loads(_whatsapp_text_body())
    message = payload["entry"][0]["changes"][0]["value"]["messages"][0]
    message.update({"id": "image-while-on", "type": "image"})

    assert _post_signed_webhook(payload).status_code == 200
    assert store.enabled["15551234567"] is False
    assert store.list_handover_gaps("15551234567")[0]["message_id"] == "image-while-on"
    send.assert_awaited_once()


def test_sally_receives_handover_context_after_resume(mocker, monkeypatch):
    from core import privacy
    from core.history import InMemoryHistory

    mappings = privacy.MappingStore()
    monkeypatch.setattr(privacy, "get_mapping_store", lambda: mappings)
    detector = mocker.MagicMock()
    detector.public_values.return_value = set()
    detector.spans.return_value = []
    monkeypatch.setattr(privacy, "get_detector", lambda: detector)
    history = InMemoryHistory()
    monkeypatch.setattr("core.main.HISTORY", history)
    store = HandoverFakeStore()
    monkeypatch.setattr("core.main._dashboard_store", store)
    monkeypatch.setattr("core.main.CONFIG", {"modules": {"booking": False}})
    mocker.patch("core.main._handle_whatsapp_attendance_confirmation",
                 new_callable=mocker.AsyncMock, return_value=False)
    model = mocker.patch("core.main.get_ai_response", return_value="Thank you.")
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    staff = {"entry": [{"changes": [_echo_change({
        "id": "staff-1", "to": "15551234567", "type": "text",
        "text": {"body": "We can offer Wednesday."},
    })]}]}
    patient = json.loads(_whatsapp_text_body())
    patient_message = patient["entry"][0]["changes"][0]["value"]["messages"][0]
    patient_message["text"]["body"] = "Wednesday works."

    assert _post_signed_webhook(staff).status_code == 200
    assert _post_signed_webhook(patient).status_code == 200
    store.set_contact_enabled("whatsapp", "15551234567", True)
    patient_message["id"] = "next-message"
    patient_message["text"]["body"] = "What time?"
    assert _post_signed_webhook(patient).status_code == 200

    previous = model.call_args.args[1]
    assert [(item["role"], str(item["content"])) for item in previous] == [
        ("staff", "We can offer Wednesday."), ("user", "Wednesday works."),
    ]
    prepared = privacy.prepare_request(
        "Instructions", previous, scope="whatsapp:15551234567", config={}, knowledge=""
    )
    assert prepared.messages[0]["content"] == "[Staff message] We can offer Wednesday."
    send.assert_awaited_once_with("15551234567", "Thank you.")


def test_staff_deletion_removes_captured_message(mocker, monkeypatch):
    from core import privacy
    from core.history import InMemoryHistory

    monkeypatch.setattr(privacy, "get_mapping_store", lambda: privacy.MappingStore())
    detector = mocker.MagicMock()
    detector.public_values.return_value = set()
    detector.spans.return_value = []
    monkeypatch.setattr(privacy, "get_detector", lambda: detector)
    history = InMemoryHistory()
    monkeypatch.setattr("core.main.HISTORY", history)
    store = HandoverFakeStore()
    monkeypatch.setattr("core.main._dashboard_store", store)
    staff = {"entry": [{"changes": [_echo_change({
        "id": "staff-1", "to": "15551234567", "type": "text",
        "text": {"body": "Please come on Tuesday."},
    })]}]}
    assert _post_signed_webhook(staff).status_code == 200
    revoke = {"entry": [{"changes": [_echo_change({
        "id": "staff-revoke", "to": "15551234567", "type": "revoke",
        "revoke": {"original_message_id": "staff-1"},
    })]}]}
    assert _post_signed_webhook(revoke).status_code == 200
    assert history.get("15551234567") == []


def _whatsapp_text_body():
    return json.dumps({
        "entry": [{
            "changes": [{
                "value": {
                    "contacts": [{"wa_id": "15551234567", "profile": {"name": "Alex Parent"}}],
                    "messages": [{
                        "id": "wamid.test-message",
                        "from": "15551234567",
                        "type": "text",
                        "text": {"body": "I need help from a consultant"},
                    }],
                },
            }],
        }],
    })


@pytest.mark.parametrize("should_reply", [True, False])
def test_whatsapp_contact_is_registered_and_switch_controls_reply(mocker, monkeypatch, should_reply):
    store = mocker.MagicMock()
    store.register_contact.return_value = should_reply
    store.handover_event_exists.return_value = False
    monkeypatch.setattr("core.main._dashboard_store", store)
    monkeypatch.setattr("core.main.validate_webhook_signature", lambda *args: True)
    process = mocker.AsyncMock(return_value=None)
    monkeypatch.setattr("core.main._process_message", process)

    response = client.post("/webhook", content=_whatsapp_text_body())

    assert response.status_code == 200
    store.register_contact.assert_called_once_with("whatsapp", "15551234567", "Alex Parent")
    assert not store.add_message.called
    assert process.await_count == (1 if should_reply else 0)


def test_whatsapp_audio_hands_over_without_processing(mocker, monkeypatch):
    monkeypatch.setattr("core.main.validate_webhook_signature", lambda *args: True)
    monkeypatch.setattr("core.main._sally_should_reply", mocker.AsyncMock(return_value=True))
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    process = mocker.patch("core.main._process_message", new_callable=mocker.AsyncMock)
    pause = mocker.patch(
        "core.main._pause_for_handover",
        new_callable=mocker.AsyncMock,
        return_value=True,
    )
    payload = json.loads(_whatsapp_text_body())
    message = payload["entry"][0]["changes"][0]["value"]["messages"][0]
    message["type"] = "audio"
    message["id"] = "audio-media-1"
    message["audio"] = {"id": "test-media"}

    response = _post_signed_webhook(payload)

    assert response.status_code == 200
    pause.assert_awaited_once_with(
        "whatsapp",
        "15551234567",
        "Unsupported file received",
    )
    assert "flagged this for our team" in send.await_args.args[1]
    process.assert_not_awaited()


def test_booking_intent_creates_event_without_payments(mocker, isolated_pending_bookings):
    """When payments are disabled, booking intent creates calendar event immediately."""
    mocker.patch("core.main.CONFIG", {
        "client": {"name": "Test", "timezone": "America/Argentina/Buenos_Aires"},
        "modules": {"booking": True, "payments": False, "reminders": False},
        "booking": {
            "calendar_id": "test",
            "calendar_owner_email": "test@test.com",
            "business_hours": {"start": "09:00", "end": "18:00"},
            "services": [{"name": "Dental Cleaning", "price": 150, "duration_minutes": 60}],
            "locations": [{"name": "Downtown Office", "address": "456 Oak Avenue, Springfield", "days": ["monday"]}],
            "cancellation_policy": "24 hours in advance",
        }
    })
    mock_calendar = mocker.MagicMock()
    mock_calendar.is_slot_available.return_value = True
    mock_calendar.has_upcoming_appointment_for_patient.return_value = False
    mocker.patch("core.main._get_calendar_client", return_value=mock_calendar)
    mock_send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    history = mocker.MagicMock()
    history.get.return_value = [{
        "role": "assistant",
        "content": (
            "Thank you. Before I book, please confirm these details:\n"
            "- Service: Dental Cleaning\n- Date: 2027-03-15\n- Time: 10:00\n"
            "- Patient: Jane Child\n- Patient DOB: 2020-05-03\n- Parent: Alex Parent\n"
            "- Referral: None\n- Patient resides in Singapore: Yes\n"
            "Please reply Confirm if correct."
        ),
    }]
    mocker.patch("core.main.HISTORY", history)
    isolated_pending_bookings.put("whatsapp:5491112345678", booking_details(
        service="Dental Cleaning", date="2027-03-15", child_name="Jane Child",
        parent_name="Alex Parent", location="Downtown Office",
    ))
    isolated_pending_bookings.set_observations("whatsapp:5491112345678", "Enjoys playing")
    isolated_pending_bookings.approve_observations("whatsapp:5491112345678")
    mocker.patch("core.main.get_ai_response", return_value=(
        'Your appointment is confirmed. {"intent": "booking_confirmed", "service": "Dental Cleaning", '
        '"date": "2027-03-15", "time": "10:00", "location": "Downtown Office", '
        '"child_name": "Jane Child", "child_dob": "2020-05-03", '
        '"parent_name": "Alex Parent", "referral_name": "None", '
        '"patient_resides_in_singapore": "yes"}'
    ))

    import json
    import hashlib
    import hmac
    body = json.dumps({"entry": [{"changes": [{"value": {"messages": [
        {"from": "5491112345678", "type": "text", "text": {"body": "Confirm"}}
    ]}}]}]}).encode()
    sig = "sha256=" + hmac.new(b"appsecret", body, hashlib.sha256).hexdigest()

    from fastapi.testclient import TestClient
    from core.main import app
    test_client = TestClient(app)
    resp = test_client.post("/webhook", content=body,
        headers={"X-Hub-Signature-256": sig, "Content-Type": "application/json"})

    assert resp.status_code == 200
    mock_calendar.create_event.assert_called_once()
    assert mock_send.called
    confirmation = mock_send.call_args.args[1]
    assert "Fee: SGD 150." in confirmation
    assert mock_calendar.create_event.call_args.kwargs["child_name"] == "Jane Child"
    assert mock_calendar.create_event.call_args.kwargs["parent_name"] == "Alex Parent"
    event_args = mock_calendar.create_event.call_args.kwargs
    assert "child_dob" not in event_args
    assert event_args["referral_name"] == "None"
    assert event_args["patient_age_group"] == "Child (0-12)"
    assert event_args["observations"] == "Enjoys playing"
    assert event_args["duration_minutes"] == 60
    assert "location_address" not in event_args
    assert "24 hours in advance" in confirmation


@pytest.mark.asyncio
async def test_booking_intent_is_ignored_for_acknowledgement_after_confirmation(mocker):
    from core.main import _process_message

    history = mocker.MagicMock()
    history.get.return_value = [
        {
            "role": "assistant",
            "content": "Appointment confirmed: Initial evaluation for Jane on Thursday.",
        }
    ]
    mocker.patch("core.main.HISTORY", history)
    mocker.patch("core.main._find_upcoming_events_by_phone", return_value=[])
    mocker.patch("core.main.CONFIG", {"modules": {"booking": True}})
    mocker.patch(
        "core.main.get_ai_response",
        return_value=(
            'You are welcome. {"intent": "booking_confirmed", '
            '"service": "Initial evaluation"}'
        ),
    )
    booking_handler = mocker.patch(
        "core.main._handle_booking_intent",
        new_callable=mocker.AsyncMock,
    )
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)

    await _process_message("6591234567", "Ok perfect")

    booking_handler.assert_not_awaited()
    send.assert_awaited_once_with(
        "6591234567",
        "You're welcome! The appointment was confirmed in my previous message.",
    )
    assert '{"intent"' not in send.call_args.args[1]


@pytest.mark.asyncio
async def test_consultant_expertise_with_child_condition_does_not_trigger_handover(mocker):
    from core.history import InMemoryHistory
    from core.main import _process_message

    history = InMemoryHistory()
    mocker.patch("core.main.HISTORY", history)
    mocker.patch("core.main.CONFIG", {"modules": {"booking": True}})
    mocker.patch(
        "core.main._handle_whatsapp_attendance_confirmation",
        new_callable=mocker.AsyncMock,
        return_value=False,
    )
    mocker.patch(
        "core.main.get_ai_response",
        return_value=(
            "Both of our consultants are highly experienced in paediatric "
            "physiotherapy. Muscular torticollis is one of the conditions our "
            "clinic supports.\n\n"
            "I can't assess your child's head tilt over chat, so a consultant "
            "would need to review it at the appointment.\n\n"
            "Before I summarise the booking, could you confirm the patient's name?\n"
            '{"intent": "handover", "reason": "clinical"}'
        ),
    )
    pause = mocker.patch(
        "core.main._pause_for_handover",
        new_callable=mocker.AsyncMock,
    )
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)

    await _process_message(
        "6591234567",
        "12 Nov 2026. Parent's name is Thomas Shen. Which consultant has more "
        "experience in head tilting? That's what my child has.",
    )

    pause.assert_not_awaited()
    send.assert_awaited_once()
    response = send.call_args.args[1]
    assert "Muscular torticollis" in response
    assert "confirm the patient's name" in response
    assert "can't assess" not in response
    assert "consultant would need to review" not in response
    assert "team will get back to you" not in response


@pytest.mark.asyncio
async def test_consultant_expertise_plus_treatment_advice_still_hands_over(mocker):
    from core.history import InMemoryHistory
    from core.main import _process_message

    history = InMemoryHistory()
    mocker.patch("core.main.HISTORY", history)
    mocker.patch("core.main.CONFIG", {"modules": {"booking": True}})
    mocker.patch(
        "core.main._handle_whatsapp_attendance_confirmation",
        new_callable=mocker.AsyncMock,
        return_value=False,
    )
    mocker.patch(
        "core.main.get_ai_response",
        return_value=(
            "A physiotherapist would need to assess your child before recommending "
            "treatment.\n"
            '{"intent": "handover", "reason": "clinical"}'
        ),
    )
    pause = mocker.patch(
        "core.main._pause_for_handover",
        new_callable=mocker.AsyncMock,
    )
    mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)

    await _process_message(
        "6591234567",
        "Which consultant has more experience in spasticity, and what treatment "
        "should my child receive?",
    )

    pause.assert_awaited_once_with("whatsapp", "6591234567", "clinical")


@pytest.mark.asyncio
async def test_staff_assistance_reply_without_intent_still_pauses_dashboard(mocker):
    from core.history import InMemoryHistory
    from core.main import _process_message
    from core.handover import HANDOVER_PLACEHOLDER

    history = InMemoryHistory()
    mocker.patch("core.main.HISTORY", history)
    mocker.patch("core.main.CONFIG", {"modules": {"booking": True}})
    mocker.patch(
        "core.main._handle_whatsapp_attendance_confirmation",
        new_callable=mocker.AsyncMock,
        return_value=False,
    )
    mocker.patch(
        "core.main.get_ai_response",
        return_value="Our administrative team will assist you with this booking.",
    )
    pause = mocker.patch(
        "core.main._pause_for_handover",
        new_callable=mocker.AsyncMock,
        return_value=True,
    )
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)

    await _process_message(
        "6591234567",
        "Alright. In that case can I make a booking on 21 Dec 2pm as well",
    )

    pause.assert_awaited_once_with("whatsapp", "6591234567", "admin")
    send.assert_awaited_once()
    assert HANDOVER_PLACEHOLDER in send.call_args.args[1]
    assert "administrative team will assist" not in send.call_args.args[1]


@pytest.mark.asyncio
async def test_booking_intent_requires_confirmation_prompt_and_explicit_reply(mocker):
    from core.main import _process_message

    history = mocker.MagicMock()
    history.get.return_value = [
        {"role": "assistant", "content": "The requested time is available."}
    ]
    mocker.patch("core.main.HISTORY", history)
    mocker.patch("core.main.CONFIG", {"modules": {"booking": True}})
    mocker.patch(
        "core.main._handle_whatsapp_attendance_confirmation",
        new_callable=mocker.AsyncMock,
        return_value=False,
    )
    mocker.patch(
        "core.main.get_ai_response",
        return_value='{"intent": "booking_confirmed", "service": "Initial evaluation"}',
    )
    booking_handler = mocker.patch(
        "core.main._handle_booking_intent",
        new_callable=mocker.AsyncMock,
    )
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)

    await _process_message("6591234567", "Yes")

    booking_handler.assert_not_awaited()
    assert "without first showing you the details" in send.call_args.args[1]
    assert '{"intent"' not in send.call_args.args[1]


@pytest.mark.asyncio
async def test_consultation_booking_request_does_not_handover_or_pause_sally(mocker):
    from core.history import InMemoryHistory
    from core.main import _process_message

    history = InMemoryHistory()
    mocker.patch("core.main.HISTORY", history)
    mocker.patch("core.main.CONFIG", {"modules": {"booking": True}})
    mocker.patch(
        "core.main._handle_whatsapp_attendance_confirmation",
        new_callable=mocker.AsyncMock,
        return_value=False,
    )
    mocker.patch(
        "core.main.get_ai_response",
        return_value=(
            "I can't assess your son's head-turning concern over chat. "
            "Please share the details needed to book an appointment.\n"
            '{"intent": "handover", "reason": "clinical"}'
        ),
    )
    pause = mocker.patch(
        "core.main._pause_for_handover",
        new_callable=mocker.AsyncMock,
    )
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)

    await _process_message(
        "6591234567",
        "We would like to consult Sarah and were wondering if you do house visits.",
    )

    pause.assert_not_awaited()
    send.assert_awaited_once_with(
        "6591234567",
        "I can't assess your son's head-turning concern over chat. "
        "Please share the details needed to book an appointment.",
    )


@pytest.mark.asyncio
async def test_booking_request_passes_recent_patient_suggestions_to_ai(mocker):
    from core.main import _process_message

    history = mocker.MagicMock()
    history.get.return_value = []
    mocker.patch("core.main.HISTORY", history)
    mocker.patch("core.main.CONFIG", {
        "modules": {"booking": True},
        "booking": {
            "services": [
                {"name": "Initial evaluation"},
                {"name": "Follow-up intervention"},
            ],
        },
    })
    mocker.patch(
        "core.main._handle_whatsapp_attendance_confirmation",
        new_callable=mocker.AsyncMock,
        return_value=False,
    )
    past_lookup = mocker.patch("core.main._find_past_events_by_phone", return_value=[{
        "patient_name": "Jane Child",
        "parent_name": "Alex Parent",
        "service": "Initial evaluation",
        "patient_age_group": "Child (0-12)",
        "referral_name": "Dr Tan",
        "booking_phone": "+6591234567",
    }])
    ai = mocker.patch("core.main.get_ai_response", return_value="What date and time work for you?")
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)

    await _process_message("6591234567", "I'd like to book another appointment.")

    past_lookup.assert_called_once_with("6591234567")
    context = ai.call_args.kwargs["returning_patient_context"]
    assert "Jane Child" in context
    assert "Child (0-12)" in context
    assert "Follow-up intervention" in context
    send.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("message", "previous"),
    [
        ("We've been here before.", []),
        ("We're returning patients.", []),
        (
            "Let's do 12 noon then",
            [
                {"role": "user", "content": "I'd like another appointment."},
                *[
                    {"role": role, "content": content}
                    for role, content in (
                        ("assistant", "Which consultant?"),
                        ("user", "Sarah."),
                        ("assistant", "Which day?"),
                        ("user", "Tuesday."),
                        ("assistant", "I'll check."),
                        ("user", "Thank you."),
                    )
                ],
                {"role": "assistant", "content": "These times are available: 12:00."},
            ],
        ),
    ],
)
async def test_returning_hints_and_booking_continuations_search_automatically(
    mocker, message, previous,
):
    from core.main import _process_message

    history = mocker.MagicMock()
    history.get.return_value = previous
    mocker.patch("core.main.HISTORY", history)
    mocker.patch("core.main.CONFIG", {
        "modules": {"booking": True},
        "booking": {"services": [{"name": "Follow-up intervention"}]},
    })
    mocker.patch(
        "core.main._handle_whatsapp_attendance_confirmation",
        new_callable=mocker.AsyncMock,
        return_value=False,
    )
    lookup = mocker.patch("core.main._find_past_events_by_phone", return_value=[
        {
            "patient_name": "Jane Child",
            "parent_name": "Alex Parent",
            "service": "Initial evaluation",
            "patient_age_group": "Child (0-12)",
        },
        {"patient_name": "Sam Child", "parent_name": "Alex Parent"},
    ])
    ai = mocker.patch("core.main.get_ai_response", return_value="How can I help?")
    mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)

    await _process_message("6591234567", message)

    lookup.assert_called_once_with("6591234567")
    context = ai.call_args.kwargs["returning_patient_context"]
    assert "Jane Child" in context
    assert "Sam Child" in context
    assert "Alex Parent" in context
    assert "Child (0-12)" in context
    assert "Follow-up intervention" in context
    assert "multiple candidates" in context


@pytest.mark.parametrize("message", [
    "Hello",
    "We have never been here before.",
    "We have not been here before.",
])
def test_unrelated_or_new_patient_messages_do_not_trigger_returning_lookup(message):
    from core.main import _returning_patient_lookup_needed

    assert not _returning_patient_lookup_needed(message, [])


@pytest.mark.asyncio
@pytest.mark.parametrize("lookup_error", [False, True])
async def test_returning_hint_handles_missing_or_unavailable_history(mocker, lookup_error):
    from core.main import _process_message

    history = mocker.MagicMock()
    history.get.return_value = []
    mocker.patch("core.main.HISTORY", history)
    mocker.patch("core.main.CONFIG", {
        "modules": {"booking": True},
        "booking": {"services": [{"name": "Follow-up intervention"}]},
    })
    mocker.patch(
        "core.main._handle_whatsapp_attendance_confirmation",
        new_callable=mocker.AsyncMock,
        return_value=False,
    )
    mocker.patch(
        "core.main._find_past_events_by_phone",
        side_effect=RuntimeError("calendar unavailable") if lookup_error else None,
        return_value=[],
    )
    ai = mocker.patch("core.main.get_ai_response", return_value="How can I help?")
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)

    await _process_message("6591234567", "We've been here before.")

    if lookup_error:
        ai.assert_not_called()
        assert "couldn't retrieve" in send.await_args.args[1]
    else:
        assert "returning_patient_context" not in ai.call_args.kwargs
        send.assert_awaited_once_with("6591234567", "How can I help?")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("patients", "answer", "expected"),
    [
        (
            ["Jane Child"],
            "Would you like a follow-up for the same patient as today's initial evaluation?",
            "Would you like a follow-up for Jane Child?",
        ),
        (
            ["Jane Child", "Sam Child"],
            "Would you like a follow-up for the same patient as today's initial evaluation?",
            "Would you like a follow-up for the same patient as today's initial evaluation?",
        ),
        (
            [],
            "Would you like a follow-up for the same patient?",
            "Would you like a follow-up for the same patient?",
        ),
        (
            ["Jane Child", "Jane Child"],
            "Is this for the same patient?",
            "Is this for Jane Child?",
        ),
        (
            ["Jane Child"],
            "Would you like to book for Jane Child?",
            "Would you like to book for Jane Child?",
        ),
    ],
)
async def test_returning_booking_suggests_unambiguous_patient_name(
    mocker, patients, answer, expected,
):
    from core.main import _process_message

    history = mocker.MagicMock()
    history.get.return_value = []
    mocker.patch("core.main.HISTORY", history)
    mocker.patch("core.main.CONFIG", {
        "modules": {"booking": True},
        "booking": {"services": [{"name": "Follow-up intervention"}]},
    })
    mocker.patch(
        "core.main._handle_whatsapp_attendance_confirmation",
        new_callable=mocker.AsyncMock,
        return_value=False,
    )
    mocker.patch(
        "core.main._find_past_events_by_phone",
        return_value=[{"patient_name": name} for name in patients],
    )
    mocker.patch("core.main.get_ai_response", return_value=answer)
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)

    await _process_message("6591234567", "Can I book another appointment?")

    send.assert_awaited_once_with("6591234567", expected)


@pytest.mark.asyncio
async def test_whatsapp_availability_range_intent_returns_calendar_results(mocker):
    mocker.patch("core.main._booking_details_provided", return_value=True)
    from core.main import _process_message

    history = mocker.MagicMock()
    history.get.return_value = []
    mocker.patch("core.main.HISTORY", history)
    mocker.patch("core.main.CONFIG", {"modules": {"booking": True}})
    mocker.patch(
        "core.main._handle_whatsapp_attendance_confirmation",
        new_callable=mocker.AsyncMock,
        return_value=False,
    )
    intent = {
        "intent": "availability_range_check",
        "service": "Initial evaluation",
        "start_date": "2026-11-23",
        "end_date": "2026-11-29",
    }
    mocker.patch(
        "core.main.get_ai_response",
        return_value=(
            'I am checking. {"intent": "availability_range_check", '
            '"service": "Initial evaluation", "start_date": "2026-11-23", '
            '"end_date": "2026-11-29"}'
        ),
    )
    range_check = mocker.patch(
        "core.main.check_availability_range",
        return_value="These times are currently available.",
    )
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)

    await _process_message("6591234567", "Any availability the week of November 23?")

    range_check.assert_called_once()
    assert range_check.call_args.args[:2] == ({"modules": {"booking": True}}, intent)
    send.assert_awaited_once_with("6591234567", "These times are currently available.")


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["available", "no_openings", "calendar_error"])
async def test_whatsapp_suggested_times_come_from_calendar(mocker, outcome):
    mocker.patch("core.main._booking_details_provided", return_value=True)
    from datetime import date, time
    from types import SimpleNamespace
    from core.main import _process_message
    from modules.booking.calendar import Slot

    monday = date(2027, 1, 4)
    config = {
        "client": {"name": "Test", "timezone": "Asia/Singapore"},
        "modules": {"booking": True},
        "booking": {
            "business_hours": {"start": "08:00", "end": "18:00"},
            "services": [{"name": "Initial evaluation", "duration_minutes": 60, "price": 300}],
            "locations": [{"name": "Main clinic", "address": "Test address", "days": ["monday"]}],
        },
    }
    history = mocker.MagicMock()
    history.get.return_value = [
        {"role": "user", "content": "I want an initial evaluation on Monday 4 January 2027."},
        {"role": "assistant", "content": "What time would you prefer?"},
    ]
    mocker.patch("core.main.HISTORY", history)
    mocker.patch("core.main.CONFIG", config)
    mocker.patch(
        "core.main._handle_whatsapp_attendance_confirmation",
        new_callable=mocker.AsyncMock, return_value=False,
    )
    mocker.patch(
        "core.ai.prepare_request",
        side_effect=lambda system, messages, **kwargs: SimpleNamespace(
            system=system, messages=messages, restore=lambda text: text,
        ),
    )
    model = mocker.MagicMock()
    model.messages.create.side_effect = [
        SimpleNamespace(
            content=[SimpleNamespace(type="text", text="How about Monday at 10:00 AM?")],
            stop_reason="end_turn",
        ),
        SimpleNamespace(
            content=[SimpleNamespace(
                type="text",
                text='{"intent":"availability_range_check","service":"Initial evaluation",'
                     '"start_date":"2027-01-04","end_date":"2027-01-04"}',
            )],
            stop_reason="end_turn",
        ),
    ]
    mocker.patch("core.ai.get_client", return_value=model)
    calendar = mocker.MagicMock()
    if outcome == "calendar_error":
        calendar.find_available_slots.side_effect = RuntimeError("calendar unavailable")
    else:
        calendar.find_available_slots.return_value = (
            [Slot(monday, time(14), "Main clinic")] if outcome == "available" else []
        )
    mocker.patch("core.main._get_calendar_client", return_value=calendar)
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)

    await _process_message("6591234567", "Why don't u suggest?")

    assert model.messages.create.call_count == 2
    calendar.find_available_slots.assert_called_once()
    response = send.await_args.args[1]
    assert "10:00" not in response
    if outcome == "available":
        assert "Monday, 04 January at 14:00" in response
        assert "not booked or reserved" in response
    elif outcome == "no_openings":
        assert "couldn't find an available" in response
    else:
        assert "couldn't check availability" in response


@pytest.mark.asyncio
async def test_whatsapp_availability_preserves_morning_after_service_question(mocker):
    mocker.patch("core.main._booking_details_provided", return_value=True)
    from core.main import _process_message

    history = mocker.MagicMock()
    history.get.return_value = [
        {"role": "user", "content": "Any availability in the mornings next week?"},
        {"role": "assistant", "content": "Which service would you like?"},
    ]
    mocker.patch("core.main.HISTORY", history)
    mocker.patch("core.main.CONFIG", {"modules": {"booking": True}})
    mocker.patch(
        "core.main._handle_whatsapp_attendance_confirmation",
        new_callable=mocker.AsyncMock,
        return_value=False,
    )
    mocker.patch(
        "core.main.get_ai_response",
        return_value=(
            '{"intent": "availability_range_check", "service": "Initial evaluation", '
            '"start_date": "2026-12-14", "end_date": "2026-12-20"}'
        ),
    )
    range_check = mocker.patch("core.main.check_availability_range", return_value="Available.")
    mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)

    await _process_message("6591234567", "Initial evaluation")

    assert range_check.call_args.args[1]["time_of_day"] == "morning"


@pytest.mark.asyncio
async def test_whatsapp_combined_availability_search_filters_real_calendar_results(mocker):
    mocker.patch("core.main._booking_details_provided", return_value=True)
    from datetime import date, time, timedelta
    from core.main import _process_message
    from modules.booking.calendar import Slot

    monday = date(2027, 1, 4)
    config = {
        "client": {"timezone": "Asia/Singapore"},
        "modules": {"booking": True},
        "booking": {
            "business_hours": {"start": "08:00", "end": "18:00"},
            "services": [{"name": "Initial evaluation", "duration_minutes": 60}],
            "locations": [{"name": "Main clinic", "days": ["monday", "tuesday"]}],
        },
    }
    history = mocker.MagicMock()
    history.get.return_value = []
    mocker.patch("core.main.HISTORY", history)
    mocker.patch("core.main.CONFIG", config)
    mocker.patch(
        "core.main._handle_whatsapp_attendance_confirmation",
        new_callable=mocker.AsyncMock, return_value=False,
    )
    mocker.patch(
        "core.main.get_ai_response",
        return_value=(
            '{"intent":"availability_range_check","service":"Initial evaluation",'
            '"start_date":"2027-01-04","end_date":"2027-01-05",'
            '"alternatives":[{"exact_time":"10:00"},'
            '{"weekdays":["tuesday"],"exact_time":"14:00"}]}'
        ),
    )
    calendar = mocker.MagicMock()
    calendar.find_available_slots.return_value = [
        Slot(monday, time(10), "Main clinic"),
        Slot(monday, time(14), "Main clinic"),
        Slot(monday + timedelta(days=1), time(14), "Main clinic"),
    ]
    mocker.patch("core.main._get_calendar_client", return_value=calendar)
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)

    await _process_message("6591234567", "Next five appointments at 10am or 2pm on Tuesdays")

    response = send.await_args.args[1]
    assert "Monday, 04 January at 10:00" in response
    assert "Tuesday, 05 January at 14:00" in response
    assert "Monday, 04 January at 14:00" not in response


@pytest.mark.asyncio
async def test_whatsapp_range_availability_uses_requested_time_not_rejected_time(mocker):
    mocker.patch("core.main._booking_details_provided", return_value=True)
    from core.main import _process_message

    history = mocker.MagicMock()
    history.get.return_value = []
    mocker.patch("core.main.HISTORY", history)
    mocker.patch("core.main.CONFIG", {"modules": {"booking": True}})
    mocker.patch(
        "core.main._handle_whatsapp_attendance_confirmation",
        new_callable=mocker.AsyncMock,
        return_value=False,
    )
    mocker.patch(
        "core.main.get_ai_response",
        return_value=(
            '{"intent": "availability_range_check", "service": "Initial evaluation", '
            '"start_date": "2026-12-14", "end_date": "2026-12-27"}'
        ),
    )
    range_check = mocker.patch("core.main.check_availability_range", return_value="Available.")
    mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)

    await _process_message(
        "6591234567",
        "8am is too early. Any 10am appointments? Give me a list of 10am appointments.",
    )

    assert range_check.call_args.args[1]["exact_time"] == "10:00"


@pytest.mark.asyncio
async def test_yes_does_not_confirm_booking_or_reminder_after_booking_summary(mocker, isolated_pending_bookings):
    from core.main import _process_message

    history = mocker.MagicMock()
    history.get.return_value = [{
        "role": "assistant",
        "content": (
            "Please confirm these booking details:\n"
            "- Service: Initial evaluation\n- Date: 2026-11-23\n- Time: 10:00\n"
            "- Patient: Jane\n- Patient DOB: 2020-05-03\n- Parent: Alex\n"
            "- Referral: None\n- Patient resides in Singapore: Yes"
        ),
    }]
    mocker.patch("core.main.HISTORY", history)
    isolated_pending_bookings.put("whatsapp:6591234567", booking_details())
    mocker.patch("core.main.CONFIG", {"modules": {"booking": True}})
    attendance_confirmation = mocker.patch(
        "core.main._handle_whatsapp_attendance_confirmation",
        new_callable=mocker.AsyncMock,
    )
    mocker.patch(
        "core.main.get_ai_response",
        return_value='{"intent": "booking_confirmed", "service": "Initial evaluation"}',
    )
    booking_handler = mocker.patch(
        "core.main._handle_booking_intent",
        new_callable=mocker.AsyncMock,
    )
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)

    await _process_message("6591234567", "Yes")

    attendance_confirmation.assert_not_awaited()
    booking_handler.assert_not_awaited()
    assert "reply CONFIRM only" in send.call_args.args[1]


@pytest.mark.asyncio
async def test_yes_to_booking_information_question_does_not_confirm_reminder(mocker):
    from core.main import _process_message

    history = mocker.MagicMock()
    history.get.return_value = [{
        "role": "assistant", "content": "Does the patient reside in Singapore?",
    }]
    mocker.patch("core.main.HISTORY", history)
    mocker.patch("core.main.CONFIG", {"modules": {"booking": True}})
    attendance = mocker.patch(
        "core.main._handle_whatsapp_attendance_confirmation",
        new_callable=mocker.AsyncMock,
    )
    ai = mocker.patch("core.main.get_ai_response", return_value="Thank you.")
    mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    await _process_message("6591234567", "YES")
    attendance.assert_not_awaited()
    ai.assert_called_once()


@pytest.mark.asyncio
async def test_whatsapp_yes_confirms_appointment_from_recent_reminder(mocker):
    from datetime import datetime, timedelta
    import pytz

    from core.main import _handle_whatsapp_attendance_confirmation

    timezone = pytz.timezone("Asia/Singapore")
    start = datetime.now(timezone) + timedelta(days=3)
    event = {
        "id": "appointment-1",
        "calendar_id": "sarah@calendar",
        "patient_name": "Jane Example",
        "date": start.strftime("%A %B %d, %Y"),
        "time": start.strftime("%H:%M"),
        "start_datetime": start.isoformat(),
        "reminder_sent_for": start.date().isoformat(),
        "attendance_confirmed_for": None,
    }
    mocker.patch("core.main._find_upcoming_events_by_phone", return_value=[event])
    calendar = mocker.MagicMock()
    mocker.patch("core.main._calendar_client_for_event", return_value=calendar)
    mocker.patch("core.main.HISTORY.add")
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)

    handled = await _handle_whatsapp_attendance_confirmation("6591234567", "YES")

    assert handled
    calendar.mark_event_attendance_confirmed.assert_called_once_with("appointment-1")
    response = send.call_args.args[1]
    assert "Attendance is confirmed" in response
    assert "maximum of two adults" in response
    assert "runs on time" in response
    assert "10 minutes early" in response
    assert "5 minutes early" in response


@pytest.mark.asyncio
async def test_whatsapp_yes_after_confirmation_deadline_does_not_confirm(mocker):
    from datetime import datetime, timedelta
    import pytz

    from core.main import _handle_whatsapp_attendance_confirmation

    start = datetime.now(pytz.UTC) + timedelta(hours=30)
    event = {
        "id": "appointment-1",
        "calendar_id": "sarah@calendar",
        "start_datetime": start.isoformat(),
        "reminder_sent_for": start.astimezone(
            pytz.timezone("Asia/Singapore")
        ).date().isoformat(),
        "reminder_sent_at": (datetime.now(pytz.UTC) - timedelta(hours=4)).isoformat(),
        "attendance_confirmed_for": None,
    }
    mocker.patch("core.main._find_upcoming_events_by_phone", return_value=[event])
    calendar = mocker.MagicMock()
    mocker.patch("core.main._calendar_client_for_event", return_value=calendar)
    mocker.patch("core.main.HISTORY.add")
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)

    handled = await _handle_whatsapp_attendance_confirmation("6591234567", "YES")

    assert handled
    calendar.mark_event_attendance_confirmed.assert_not_called()
    assert "36-hour confirmation deadline has passed" in send.call_args.args[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("deadline_passed", [False, True])
async def test_whatsapp_yes_uses_clinic_date_for_utc_appointments(mocker, deadline_passed):
    from datetime import datetime, timedelta
    import pytz

    from core.main import _handle_whatsapp_attendance_confirmation

    now = datetime.now(pytz.UTC)
    start = now.replace(hour=18, minute=0, second=0, microsecond=0)
    if start <= now:
        start += timedelta(days=1)
    if not deadline_passed:
        start += timedelta(days=3)
    singapore = pytz.timezone("Asia/Singapore")
    event = {
        "id": "appointment-1",
        "calendar_id": "sarah@calendar",
        "start_datetime": start.isoformat(),
        "reminder_sent_for": start.astimezone(singapore).date().isoformat(),
        "attendance_confirmed_for": None,
    }
    mocker.patch("core.main.CONFIG", {"client": {"timezone": "Asia/Singapore"}})
    mocker.patch("core.main._find_upcoming_events_by_phone", return_value=[event])
    calendar = mocker.MagicMock()
    mocker.patch("core.main._calendar_client_for_event", return_value=calendar)
    mocker.patch("core.main.HISTORY.add")
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)

    assert await _handle_whatsapp_attendance_confirmation("6591234567", "YES")

    if deadline_passed:
        calendar.mark_event_attendance_confirmed.assert_not_called()
        assert "36-hour confirmation deadline has passed" in send.call_args.args[1]
    else:
        calendar.mark_event_attendance_confirmed.assert_called_once_with("appointment-1")
        assert "Attendance is confirmed" in send.call_args.args[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("reply_text", ["YES!", "yes please", "CONFIRM"])
async def test_whatsapp_reminder_requires_exact_yes(mocker, reply_text):
    from core.main import _handle_whatsapp_attendance_confirmation

    event = {
        "id": "appointment-1", "start_datetime": "2026-11-10T09:00:00+08:00",
        "reminder_sent_for": "2026-11-10",
    }
    mocker.patch("core.main._find_upcoming_events_by_phone", return_value=[event])
    calendar = mocker.patch("core.main._calendar_client_for_event")
    mocker.patch("core.main.HISTORY.add")
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    handled = await _handle_whatsapp_attendance_confirmation("6591234567", reply_text)

    assert handled
    calendar.assert_not_called()
    assert "reply YES only" in send.call_args.args[1]


@pytest.mark.asyncio
async def test_whatsapp_reminder_question_gets_keyword_guidance_and_normal_answer(mocker):
    from core.history import InMemoryHistory
    from core.main import _process_message

    history = InMemoryHistory()
    mocker.patch("core.main.HISTORY", history)
    mocker.patch("core.main.CONFIG", {"modules": {"booking": True}})
    mocker.patch("core.main._find_upcoming_events_by_phone", return_value=[{
        "id": "appointment-1", "start_datetime": "2026-11-10T09:00:00+08:00",
        "reminder_sent_for": "2026-11-10",
    }])
    mocker.patch("core.main.get_ai_response", return_value="The clinic is on Main Street.")
    calendar = mocker.patch("core.main._calendar_client_for_event")
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)

    await _process_message("6591234567", "Where is the clinic?")

    assert send.await_count == 2
    assert "reply YES only" in send.await_args_list[0].args[1]
    assert "Main Street" in send.await_args_list[1].args[1]
    calendar.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("reply_text", ["okay", "CONFIRM!", "yes please"])
async def test_whatsapp_booking_rejects_non_exact_then_accepts_confirm(mocker, reply_text, isolated_pending_bookings):
    from core.history import InMemoryHistory
    from core.main import _process_message

    history = InMemoryHistory()
    history.add("6591234567", "assistant", (
        "Please confirm these booking details:\n"
        "- Service: Initial evaluation\n- Date: 2026-11-23\n- Time: 10:00\n"
        "- Patient: Jane\n- Patient DOB: 2020-05-03\n- Parent: Alex\n"
        "- Referral: None\n- Patient resides in Singapore: Yes"
    ))
    mocker.patch("core.main.HISTORY", history)
    isolated_pending_bookings.put("whatsapp:6591234567", booking_details())
    mocker.patch("core.main.CONFIG", {"modules": {"booking": True}})
    mocker.patch("core.main.get_ai_response", return_value='{"intent": "booking_confirmed"}')
    attendance = mocker.patch(
        "core.main._handle_whatsapp_attendance_confirmation", new_callable=mocker.AsyncMock,
    )
    booking = mocker.patch("core.main._handle_booking_intent", new_callable=mocker.AsyncMock)
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)

    await _process_message("6591234567", reply_text)
    assert "reply CONFIRM only" in send.await_args.args[1]
    booking.assert_not_awaited()
    attendance.assert_not_awaited()
    await _process_message("6591234567", "CONFIRM")
    booking.assert_awaited_once()


@pytest.mark.asyncio
async def test_whatsapp_booking_correction_gets_guidance_and_normal_answer(mocker, isolated_pending_bookings):
    from core.history import InMemoryHistory
    from core.main import _process_message

    history = InMemoryHistory()
    history.add("6591234567", "assistant", (
        "Please confirm these booking details:\n"
        "- Service: Initial evaluation\n- Date: 2026-11-23\n- Time: 10:00\n"
        "- Patient: Jane\n- Patient DOB: 2020-05-03\n- Parent: Alex\n"
        "- Referral: None\n- Patient resides in Singapore: Yes"
    ))
    mocker.patch("core.main.HISTORY", history)
    isolated_pending_bookings.put("whatsapp:6591234567", booking_details())
    mocker.patch("core.main.CONFIG", {"modules": {"booking": True}})
    mocker.patch("core.main._get_pending_modification", return_value={"id": "existing"})
    ai = mocker.patch("core.main.get_ai_response", return_value="What time would you prefer?")
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    booking = mocker.patch("core.main._handle_booking_intent", new_callable=mocker.AsyncMock)
    await _process_message("6591234567", "Could we change the time?")
    assert send.await_count == 2
    assert "no longer awaiting confirmation" in send.await_args_list[0].args[1]
    assert send.await_args_list[1].args[1] == "What time would you prefer?"
    ai.assert_called_once()
    booking.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(("dob", "accepted"), [("2026-10-10", True), ("2026-11-25", False)])
async def test_whatsapp_booking_draft_validates_dob_against_clinic_date(
    mocker, monkeypatch, isolated_pending_bookings, dob, accepted,
):
    from datetime import date
    from core.history import InMemoryHistory
    from core.main import _process_message

    def clinic_today(timezone):
        assert timezone == "Asia/Singapore"
        return date(2026, 11, 24)

    monkeypatch.setattr("core.patient_dates.clinic_today", clinic_today)
    mocker.patch("core.main.HISTORY", InMemoryHistory())
    mocker.patch("core.main.CONFIG", {
        "modules": {"booking": True}, "client": {"timezone": "Asia/Singapore"}, "booking": {},
    })
    mocker.patch("core.main._get_pending_modification", return_value=None)
    mocker.patch("core.main._handle_whatsapp_attendance_confirmation", new_callable=mocker.AsyncMock, return_value=False)
    mocker.patch("core.main.get_ai_response", return_value=json.dumps({
        "intent": "booking_draft", **booking_details(child_dob=dob),
    }))
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    await _process_message("6591234567", "Here are my booking details")
    pending = isolated_pending_bookings.get("whatsapp:6591234567")
    assert (pending is not None) == accepted
    if accepted:
        assert f"Patient DOB: {dob}" in send.await_args.args[1]
    else:
        assert "date of birth is in the future" in send.await_args.args[1]


@pytest.mark.asyncio
async def test_whatsapp_new_booking_prompts_for_sender_or_alternate_contact(
    mocker, isolated_pending_bookings,
):
    from core.history import InMemoryHistory
    from core.main import _process_message

    mocker.patch("core.main.HISTORY", InMemoryHistory())
    mocker.patch("core.main.CONFIG", {
        "modules": {"booking": True}, "client": {"timezone": "Asia/Singapore"}, "booking": {},
    })
    mocker.patch("core.main._get_pending_modification", return_value=None)
    mocker.patch(
        "core.main._handle_whatsapp_attendance_confirmation",
        new_callable=mocker.AsyncMock,
        return_value=False,
    )
    ai = mocker.patch("core.main.get_ai_response", return_value=json.dumps({
        "intent": "booking_draft", **booking_details(booking_phone=""),
    }))
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)

    await _process_message("6591234567", "Here are my booking details")

    assert isolated_pending_bookings.get("whatsapp:6591234567") is None
    assert "WhatsApp number (+6591234567)" in send.await_args.args[1]
    assert "another number" in send.await_args.args[1]
    assert ai.call_args.kwargs["whatsapp_phone"] == "6591234567"


@pytest.mark.asyncio
@pytest.mark.parametrize("approve", [True, False])
async def test_whatsapp_initial_general_observation_requires_separate_approval(
    mocker, isolated_pending_bookings, approve,
):
    from core.history import InMemoryHistory
    from core.main import _process_message

    history = InMemoryHistory()
    history.add("6591234567", "user", (
        "I'd like an appointment for my daughter. She enjoys playing with blocks. "
        "She is not yet crawling."
    ))
    mocker.patch("core.main.HISTORY", history)
    mocker.patch("core.main.CONFIG", {"modules": {"booking": True}, "booking": {}})
    mocker.patch("core.main._get_pending_modification", return_value=None)
    mocker.patch("core.main._handle_whatsapp_attendance_confirmation", new_callable=mocker.AsyncMock, return_value=False)
    mocker.patch("core.main.get_ai_response", return_value=json.dumps({
        "intent": "booking_draft", **booking_details(),
    }))
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    booking = mocker.patch("core.main._handle_booking_intent", new_callable=mocker.AsyncMock)
    await _process_message("6591234567", "Here are the rest of the booking details")
    summary = send.await_args.args[1]
    assert "Proposed note for consultant (not yet approved): She enjoys playing with blocks" in summary
    assert "not yet crawling" not in summary
    await _process_message("6591234567", "CONFIRM")
    booking.assert_not_awaited()
    await _process_message("6591234567", "APPROVE NOTE" if approve else "REMOVE NOTE")
    booking.assert_not_awaited()
    await _process_message("6591234567", "CONFIRM")
    if approve:
        assert booking.await_args.args[1]["observations"] == "She enjoys playing with blocks"
    else:
        assert "observations" not in booking.await_args.args[1]


@pytest.mark.asyncio
async def test_whatsapp_note_is_reviewed_before_confirmation(mocker, isolated_pending_bookings):
    from core.history import InMemoryHistory
    from core.main import _process_message

    mocker.patch("core.main.HISTORY", InMemoryHistory())
    mocker.patch("core.main.CONFIG", {"modules": {"booking": True}})
    isolated_pending_bookings.put("whatsapp:6591234567", booking_details())
    ai = mocker.patch("core.main.get_ai_response")
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    booking = mocker.patch("core.main._handle_booking_intent", new_callable=mocker.AsyncMock)
    await _process_message("6591234567", "NOTE: She enjoys playing with blocks")
    assert "- Proposed note for consultant (not yet approved): She enjoys playing with blocks" in send.await_args.args[1]
    booking.assert_not_awaited()
    ai.assert_not_called()
    await _process_message("6591234567", "CONFIRM")
    booking.assert_not_awaited()
    await _process_message("6591234567", "APPROVE NOTE")
    booking.assert_not_awaited()
    await _process_message("6591234567", "CONFIRM")
    assert booking.await_args.args[1]["observations"] == "She enjoys playing with blocks"


@pytest.mark.asyncio
async def test_whatsapp_note_survives_updated_draft_for_same_patient(mocker, isolated_pending_bookings):
    from core.history import InMemoryHistory
    from core.main import _process_message

    mocker.patch("core.main.HISTORY", InMemoryHistory())
    mocker.patch("core.main.CONFIG", {"modules": {"booking": True}, "booking": {}})
    mocker.patch("core.main._get_pending_modification", return_value=None)
    isolated_pending_bookings.put("whatsapp:6591234567", booking_details())
    isolated_pending_bookings.set_observations("whatsapp:6591234567", "Enjoys playing")
    isolated_pending_bookings.approve_observations("whatsapp:6591234567")
    mocker.patch("core.main.get_ai_response", return_value=json.dumps({
        "intent": "booking_draft", **booking_details(time="12:00", observations="fabricated"),
    }))
    mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    booking = mocker.patch("core.main._handle_booking_intent", new_callable=mocker.AsyncMock)
    await _process_message("6591234567", "Could we change the time to 12:00?")
    await _process_message("6591234567", "CONFIRM")
    assert booking.await_args.args[1]["observations"] == "Enjoys playing"
    assert booking.await_args.args[1]["time"] == "12:00"


@pytest.mark.asyncio
async def test_payment_flow_preserves_optional_observations(mocker):
    from datetime import date, time
    from core.main import _handle_payment_flow
    from modules.booking.calendar import Slot

    payment = mocker.MagicMock()
    payment.create_preference.return_value = {"payment_url": "https://example.test"}
    mocker.patch("core.main._get_mp_client", return_value=payment)
    save = mocker.patch("core.main._save_pending_payment")
    mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    mocker.patch("core.main.HISTORY")
    calendar = mocker.MagicMock()
    intent = {
        "parent_name": "Alex", "child_name": "Jane", "referral_name": "None",
        "observations": "Enjoys playing",
    }
    await _handle_payment_flow(
        "6591234567", intent, "Checking", {"name": "Evaluation", "price": 100, "duration_minutes": 60},
        {"name": "Main", "address": "Street"},
        Slot(date=date(2027, 3, 15), start_time=time(10), location="Main"),
        calendar, "Child (0-12)",
    )
    assert save.call_args.args[1]["observations"] == "Enjoys playing"


@pytest.mark.asyncio
async def test_whatsapp_saved_summary_survives_question_and_books_saved_values(mocker, isolated_pending_bookings):
    from core.history import InMemoryHistory
    from core.main import _process_message

    history = InMemoryHistory()
    mocker.patch("core.main.HISTORY", history)
    mocker.patch("core.main.CONFIG", {"modules": {"booking": True}})
    mocker.patch("core.main._get_pending_modification", return_value=None)
    mocker.patch("core.main._handle_whatsapp_attendance_confirmation", new_callable=mocker.AsyncMock, return_value=False)
    ai = mocker.patch("core.main.get_ai_response", side_effect=[
        json.dumps({"intent": "booking_draft", **booking_details()}),
        "The clinic is on Main Street.",
        "Which booking would you like to confirm?",
    ])
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    booking = mocker.patch("core.main._handle_booking_intent", new_callable=mocker.AsyncMock)

    await _process_message("6591234567", "Here are my details")
    assert "- Time: 10:00" in send.await_args.args[1]
    await _process_message("6591234567", "Where is the clinic?")
    assert "Main Street" in send.await_args.args[1]
    await _process_message("6591234567", "CONFIRM")
    assert booking.await_args.args[1]["time"] == "10:00"
    assert ai.call_count == 2
    await _process_message("6591234567", "CONFIRM")
    booking.assert_awaited_once()
    # The saved summary is gone: the AI is asked to rebuild it, and with no draft the patient is told so.
    assert ai.call_count == 3
    assert "no active booking summary" in send.await_args.args[1]


@pytest.mark.asyncio
async def test_whatsapp_change_invalidates_old_summary_until_new_draft(mocker, isolated_pending_bookings):
    from core.history import InMemoryHistory
    from core.main import _process_message

    mocker.patch("core.main.HISTORY", InMemoryHistory())
    mocker.patch("core.main.CONFIG", {"modules": {"booking": True}})
    mocker.patch("core.main._get_pending_modification", return_value=None)
    isolated_pending_bookings.put("whatsapp:6591234567", booking_details())
    mocker.patch("core.main.get_ai_response", return_value="What time would you prefer?")
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    booking = mocker.patch("core.main._handle_booking_intent", new_callable=mocker.AsyncMock)
    await _process_message("6591234567", "Could we change the time?")
    await _process_message("6591234567", "CONFIRM")
    booking.assert_not_awaited()
    assert "no active booking summary" in send.await_args.args[1]


@pytest.mark.asyncio
async def test_whatsapp_new_draft_requires_confirmation_and_preserves_reschedule(mocker, isolated_pending_bookings):
    from core.history import InMemoryHistory
    from core.main import _process_message

    mocker.patch("core.main.HISTORY", InMemoryHistory())
    mocker.patch("core.main.CONFIG", {
        "client": {"timezone": "Asia/Singapore"},
        "modules": {"booking": True},
        "booking": {},
    })
    mocker.patch("core.main._get_pending_modification", return_value=None)
    mocker.patch("core.main._delete_pending_modification")
    from datetime import datetime, timedelta
    import pytz
    modification = {
        "id": "old",
        "patient_name": "Jane",
        "booking_phone": "+6281234567890",
        "date": "2026-11-20",
        "time": "11:00",
        "start_datetime": (
            datetime.now(pytz.timezone("Asia/Singapore")) + timedelta(days=3)
        ).isoformat(),
    }
    isolated_pending_bookings.put("whatsapp:6591234567", booking_details(), modification)
    mocker.patch("core.main.get_ai_response", return_value=json.dumps({
        "intent": "booking_draft", **booking_details(time="12:00"),
    }))
    mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    booking = mocker.patch("core.main._handle_booking_intent", new_callable=mocker.AsyncMock)
    await _process_message("6591234567", "Could we change the time to 12:00?")
    booking.assert_not_awaited()
    assert "- Time: 12:00" in isolated_pending_bookings.get("whatsapp:6591234567").summary
    assert (
        isolated_pending_bookings.get("whatsapp:6591234567").details["booking_phone"]
        == "+6281234567890"
    )
    await _process_message("6591234567", "CONFIRM")
    assert booking.await_args.args[1]["time"] == "12:00"
    assert booking.await_args.kwargs["pending_modification"] == modification


@pytest.mark.asyncio
async def test_whatsapp_cancel_pending_does_not_cancel_existing_event(mocker, isolated_pending_bookings):
    from core.history import InMemoryHistory
    from core.main import _process_message

    mocker.patch("core.main.HISTORY", InMemoryHistory())
    mocker.patch("core.main._delete_pending_modification")
    isolated_pending_bookings.put("whatsapp:6591234567", booking_details())
    ai = mocker.patch("core.main.get_ai_response")
    booking = mocker.patch("core.main._handle_booking_intent", new_callable=mocker.AsyncMock)
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    await _process_message("6591234567", "Cancel this booking")
    assert isolated_pending_bookings.get("whatsapp:6591234567") is None
    assert "no appointment was booked" in send.await_args.args[1]
    booking.assert_not_awaited()
    ai.assert_not_called()


@pytest.mark.asyncio
async def test_whatsapp_reminder_lookup_failure_is_reported(mocker):
    from core.main import _handle_whatsapp_attendance_confirmation
    mocker.patch("core.main._find_upcoming_events_by_phone", side_effect=RuntimeError("unavailable"))
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    assert await _handle_whatsapp_attendance_confirmation("6591234567", "YES")
    assert "couldn't check" in send.await_args.args[1]
    assert "hasn't been confirmed" in send.await_args.args[1]


@pytest.mark.asyncio
async def test_whatsapp_past_visit_question_looks_up_calendar_by_sender_number(mocker):
    from core.history import InMemoryHistory
    from core.main import _process_message

    mocker.patch("core.main.HISTORY", InMemoryHistory())
    mocker.patch("core.main.CONFIG", {"modules": {"booking": True}})
    mocker.patch("core.main.PENDING_BOOKINGS", mocker.MagicMock())
    mocker.patch("core.main.PENDING_BOOKINGS.get", return_value=None)
    mocker.patch("core.main._get_pending_cancellation", return_value=[])
    mocker.patch("core.main._get_pending_modification", return_value=None)
    mocker.patch(
        "core.main._handle_whatsapp_attendance_confirmation",
        new_callable=mocker.AsyncMock,
        return_value=False,
    )
    mocker.patch("core.main._find_past_events_by_phone", return_value=[{
        "summary": "Initial evaluation - Child (Parent)",
        "date": "Monday November 2, 2026",
        "time": "09:00",
        "location": "Clinic",
        "consultant": "Sarah",
        "start_datetime": "2026-11-02T09:00:00+08:00",
    }])
    ai = mocker.patch("core.main.get_ai_response")
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)

    await _process_message(
        "6591234567",
        "When did my son visit in November 2026?",
    )

    send.assert_awaited_once_with(
        "6591234567",
        "I found 1 past appointment in November 2026 within the previous six months:\n"
        "1. Initial evaluation - Child (Parent): Monday November 2, 2026 at 09:00 "
        "with Sarah at Clinic",
    )
    ai.assert_not_called()


@pytest.mark.asyncio
async def test_whatsapp_monthly_past_lookup_asks_for_year_then_counts_matching_visits(mocker):
    from core.history import InMemoryHistory
    from core.main import _process_message

    mocker.patch("core.main.HISTORY", InMemoryHistory())
    mocker.patch("core.main.CONFIG", {
        "modules": {"booking": True},
        "client": {"timezone": "Asia/Singapore"},
    })
    mocker.patch("core.main.PENDING_BOOKINGS", mocker.MagicMock())
    mocker.patch("core.main._get_pending_payment_redis", return_value=None)
    mocker.patch("core.main._pending_month_lookups", {})
    mocker.patch("core.main.PENDING_BOOKINGS.get", return_value=None)
    mocker.patch("core.main._get_pending_cancellation", return_value=[])
    mocker.patch("core.main._get_pending_modification", return_value=None)
    mocker.patch(
        "core.main._handle_whatsapp_attendance_confirmation",
        new_callable=mocker.AsyncMock,
        return_value=False,
    )
    mocker.patch("core.main._find_past_events_by_phone", return_value=[
        {
            "id": "november-visit",
            "summary": "Initial evaluation",
            "date": "Monday November 2, 2026",
            "time": "09:00",
            "location": "Clinic",
            "start_datetime": "2026-11-02T09:00:00+08:00",
        },
        {
            "id": "october-visit",
            "summary": "Follow-up",
            "date": "Friday October 30, 2026",
            "time": "10:00",
            "location": "Clinic",
            "start_datetime": "2026-10-30T10:00:00+08:00",
        },
    ])
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)

    await _process_message("6591234567", "How many visits did my son have in November?")

    assert send.await_args.args[1] == "Which year do you mean for November?"

    await _process_message("6591234567", "2026")

    assert send.await_args.args[1] == (
        "I found 1 past appointment in November 2026 within the previous six months:\n"
        "1. Initial evaluation: Monday November 2, 2026 at 09:00 at Clinic"
    )


@pytest.mark.asyncio
async def test_whatsapp_monthly_future_lookup_counts_and_lists_matching_visits(mocker):
    from core.history import InMemoryHistory
    from core.main import _process_message

    mocker.patch("core.main.HISTORY", InMemoryHistory())
    mocker.patch("core.main.CONFIG", {
        "modules": {"booking": True},
        "client": {"timezone": "Asia/Singapore"},
    })
    mocker.patch("core.main.PENDING_BOOKINGS", mocker.MagicMock())
    mocker.patch("core.main._get_pending_payment_redis", return_value=None)
    mocker.patch("core.main._pending_month_lookups", {})
    mocker.patch("core.main.PENDING_BOOKINGS.get", return_value=None)
    mocker.patch("core.main._get_pending_cancellation", return_value=[])
    mocker.patch("core.main._get_pending_modification", return_value=None)
    mocker.patch(
        "core.main._handle_whatsapp_attendance_confirmation",
        new_callable=mocker.AsyncMock,
        return_value=False,
    )
    mocker.patch("core.main._find_upcoming_events_by_phone", return_value=[
        {
            "id": "january-visit-1",
            "summary": "Initial evaluation",
            "date": "Monday January 4, 2027",
            "time": "09:00",
            "start_datetime": "2027-01-04T09:00:00+08:00",
        },
        {
            "id": "january-visit-2",
            "summary": "Follow-up",
            "date": "Monday January 18, 2027",
            "time": "10:00",
            "start_datetime": "2027-01-18T10:00:00+08:00",
        },
        {
            "id": "february-visit",
            "summary": "Follow-up",
            "date": "Monday February 1, 2027",
            "time": "11:00",
            "start_datetime": "2027-02-01T11:00:00+08:00",
        },
    ])
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)

    await _process_message(
        "6591234567",
        "How many upcoming appointments do I have in January 2027?",
    )

    assert send.await_args.args[1] == (
        "I found 2 upcoming appointments in January 2027 within the next six months:\n"
        "1. Initial evaluation: Monday January 4, 2027 at 09:00\n"
        "2. Follow-up: Monday January 18, 2027 at 10:00"
    )


@pytest.mark.asyncio
async def test_whatsapp_yes_does_not_confirm_when_multiple_reminders_are_pending(mocker):
    from datetime import datetime, timedelta
    import pytz

    from core.main import _handle_whatsapp_attendance_confirmation

    timezone = pytz.timezone("Asia/Singapore")
    now = datetime.now(timezone)
    starts = [now + timedelta(days=index + 2) for index in range(2)]
    events = [
        {
            "id": f"appointment-{index}",
            "start_datetime": starts[index].isoformat(),
            "date": f"Upcoming appointment {index + 1}",
            "time": "09:00",
            "patient_name": "Jane Example",
            "reminder_sent_for": starts[index].date().isoformat(),
        }
        for index in range(2)
    ]
    mocker.patch("core.main._find_upcoming_events_by_phone", return_value=events)
    calendar = mocker.MagicMock()
    mocker.patch("core.main._calendar_client_for_event", return_value=calendar)
    mocker.patch("core.main.HISTORY.add")
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)

    handled = await _handle_whatsapp_attendance_confirmation("6591234567", "yes")

    assert handled
    calendar.mark_event_attendance_confirmed.assert_not_called()
    assert "more than one appointment" in send.call_args.args[1]


@pytest.mark.asyncio
async def test_booking_intent_uses_patient_selected_consultant_calendar(mocker):
    from core.main import _handle_booking_intent

    mocker.patch("core.main.CONFIG", {
        "client": {"timezone": "Asia/Singapore"},
        "modules": {"booking": True, "payments": False},
        "booking": {
            "cancellation_policy": "The cancellation policy applies.",
            "consultants": [
                {"name": "Consultant One", "calendar_id": "one@calendar"},
                {"name": "Consultant Two", "calendar_id": "two@calendar"},
            ],
            "business_hours": {"start": "08:00", "end": "18:00"},
            "services": [{"name": "Initial evaluation", "duration_minutes": 60, "price": 300}],
            "locations": [{
                "name": "Clinic",
                "address": "Clinic address",
                "days": ["monday", "tuesday", "wednesday", "thursday", "friday"],
            }],
        },
    })
    mocker.patch("core.main.HISTORY.add")
    mocker.patch("core.main._get_pending_modification", return_value=None)
    mock_send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    calendar_one = mocker.MagicMock()
    calendar_one.has_upcoming_appointment_for_patient.return_value = False
    calendar_two = mocker.MagicMock()
    calendar_two.is_slot_available.return_value = True
    calendar_two.has_upcoming_appointment_for_patient.return_value = False
    get_calendar = mocker.patch(
        "core.main._get_calendar_client",
        side_effect=lambda name=None: {
            "Consultant One": calendar_one,
            "Consultant Two": calendar_two,
        }[name],
    )

    await _handle_booking_intent(
        "6591234567",
        {
            "intent": "booking_confirmed",
            "consultant": "Consultant Two",
            "service": "Initial evaluation",
            "location": "Clinic",
            "date": "2027-03-15",
            "time": "10:00",
            "child_name": "Child Example",
            "child_dob": "2020-05-03",
            "parent_name": "Parent Example",
            "referral_name": "None",
            "patient_resides_in_singapore": "yes",
        },
        "Checking the appointment.",
    )

    get_calendar.assert_any_call("Consultant Two")
    calendar_one.create_event.assert_not_called()
    calendar_two.create_event.assert_called_once()
    confirmation = mock_send.call_args.args[1]
    assert "Appointment confirmed" in confirmation
    assert "Child Example" in confirmation
    assert "The cancellation policy applies." in confirmation
    assert "maximum of two adults" in confirmation
    assert "10 minutes early" in confirmation
    assert "5 minutes early" in confirmation


@pytest.mark.asyncio
async def test_booking_intent_allocates_available_consultant_without_preference(mocker):
    from datetime import datetime, timedelta

    import pytz

    from core.main import _handle_booking_intent

    timezone = pytz.timezone("Asia/Singapore")
    today = datetime.now(timezone).date()
    days_until_monday = (0 - today.weekday()) % 7 or 7
    booking_date = today + timedelta(days=days_until_monday)
    mocker.patch("core.main.CONFIG", {
        "client": {"timezone": "Asia/Singapore"},
        "modules": {"booking": True, "payments": False},
        "booking": {
            "consultants": [
                {"name": "Consultant Sarah", "calendar_id": "sarah@calendar"},
                {"name": "Consultant Serena", "calendar_id": "serena@calendar"},
            ],
            "business_hours": {"start": "08:00", "end": "18:00"},
            "services": [{"name": "Initial evaluation", "duration_minutes": 60, "price": 300}],
            "locations": [{
                "name": "Clinic",
                "address": "Clinic address",
                "days": ["monday", "tuesday", "wednesday", "thursday", "friday"],
            }],
        },
    })
    mocker.patch("core.main.HISTORY.add")
    mocker.patch("core.main.HISTORY.get", return_value=[])
    mocker.patch("core.main._get_pending_modification", return_value=None)
    mocker.patch("core.main._patient_has_upcoming_appointment", return_value=False)
    mock_send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    calendar_sarah = mocker.MagicMock()
    calendar_sarah.is_slot_available.return_value = True
    calendar_serena = mocker.MagicMock()
    calendar_serena.is_slot_available.return_value = True
    get_calendar = mocker.patch(
        "core.main._get_calendar_client",
        side_effect=lambda name=None: {
            "Consultant Sarah": calendar_sarah,
            "Consultant Serena": calendar_serena,
        }[name],
    )
    mocker.patch(
        "core.main.allocate_consultant",
        return_value={"name": "Consultant Serena", "calendar_id": "serena@calendar"},
    )

    await _handle_booking_intent(
        "6591234567",
        {
            "intent": "booking_confirmed",
            "service": "Initial evaluation",
            "location": "Clinic",
            "date": booking_date.isoformat(),
            "time": "10:00",
            "child_name": "Child Example",
            "child_dob": "2020-05-03",
            "parent_name": "Parent Example",
            "referral_name": "None",
            "patient_resides_in_singapore": "yes",
        },
        "Checking the appointment.",
    )

    get_calendar.assert_any_call("Consultant Sarah")
    get_calendar.assert_any_call("Consultant Serena")
    calendar_sarah.create_event.assert_not_called()
    calendar_serena.create_event.assert_called_once()
    assert "Appointment confirmed" in mock_send.call_args.args[1]
    assert "with Consultant Serena" in mock_send.call_args.args[1]


@pytest.mark.asyncio
async def test_booking_intent_rejects_consultant_reserved_time(mocker):
    from datetime import datetime, timedelta

    import pytz

    from core.main import _handle_booking_intent

    timezone = pytz.timezone("Asia/Singapore")
    today = datetime.now(timezone).date()
    days_until_monday = (0 - today.weekday()) % 7 or 7
    booking_date = today + timedelta(days=days_until_monday)
    mocker.patch("core.main.CONFIG", {
        "client": {"timezone": "Asia/Singapore"},
        "modules": {"booking": True, "payments": False},
        "booking": {
            "consultants": [
                {"name": "Consultant Sarah", "calendar_id": "sarah@calendar"},
                {"name": "Consultant Serena", "calendar_id": "serena@calendar"},
            ],
            "business_hours": {"start": "08:00", "end": "18:00"},
            "services": [{"name": "Initial evaluation", "duration_minutes": 60, "price": 300}],
            "locations": [{
                "name": "Clinic",
                "address": "Clinic address",
                "days": ["monday", "tuesday", "wednesday", "thursday", "friday"],
            }],
        },
    })
    mocker.patch("core.main.HISTORY.add")
    mocker.patch("core.main._get_pending_modification", return_value=None)
    mock_send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    mock_calendar = mocker.MagicMock()
    get_calendar = mocker.patch("core.main._get_calendar_client", return_value=mock_calendar)

    await _handle_booking_intent(
        "6591234567",
        {
            "intent": "booking_confirmed",
            "consultant": "Sarah",
            "service": "Initial evaluation",
            "location": "Clinic",
            "date": booking_date.isoformat(),
            "time": "16:00",
            "child_name": "Child Example",
            "child_dob": "2020-05-03",
            "parent_name": "Parent Example",
            "referral_name": "None",
            "patient_resides_in_singapore": "yes",
        },
        "Checking the appointment.",
    )

    get_calendar.assert_called_once_with("Consultant Sarah")
    mock_calendar.is_slot_available.assert_not_called()
    mock_calendar.create_event.assert_not_called()
    assert mock_send.call_args.args[1] == (
        "That time isn't available with Consultant Sarah. "
        "Please choose another date and time."
    )


@pytest.mark.asyncio
async def test_booking_intent_requires_child_parent_dob_and_referral(mocker):
    from core.main import _handle_booking_intent

    mocker.patch("core.main.CONFIG", {
        "client": {"timezone": "Asia/Singapore"},
        "modules": {"booking": True, "payments": False},
        "booking": {
            "services": [{"name": "Initial evaluation", "duration_minutes": 60, "price": 300}],
            "locations": [{"name": "Clinic", "address": "Clinic address", "days": ["monday"]}],
        },
    })
    mocker.patch("core.main.HISTORY.add")
    pause = mocker.patch(
        "core.main._pause_for_handover",
        new_callable=mocker.AsyncMock,
        return_value=True,
    )
    mock_send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    mock_calendar = mocker.MagicMock()
    mocker.patch("core.main._get_calendar_client", return_value=mock_calendar)

    await _handle_booking_intent(
        "6591234567",
        {
            "intent": "booking_confirmed",
            "service": "Initial evaluation",
            "location": "Clinic",
            "date": "2027-03-15",
            "time": "10:00",
            "child_name": "Child Example",
            "parent_name": "Parent Example",
        },
        "Checking the appointment.",
    )

    mock_calendar.create_event.assert_not_called()
    assert "referring person's name" in mock_send.call_args.args[1]


@pytest.mark.asyncio
async def test_booking_intent_uses_confirmed_age_group_without_dob(mocker):
    from core.main import _handle_booking_intent

    mocker.patch("core.main.CONFIG", {
        "client": {"name": "Test", "timezone": "Asia/Singapore"},
        "modules": {"booking": True, "payments": False},
        "booking": {
            "business_hours": {"start": "08:00", "end": "18:00"},
            "services": [{"name": "Follow-up intervention", "duration_minutes": 60, "price": 280}],
            "locations": [{"name": "Clinic", "address": "Clinic address", "days": ["monday"]}],
        },
    })
    mocker.patch("core.main.HISTORY.add")
    mocker.patch("core.main._patient_has_upcoming_appointment", return_value=False)
    mocker.patch(
        "core.main._save_confirmed_contact_label",
        new_callable=mocker.AsyncMock,
    )
    mock_send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    mock_calendar = mocker.MagicMock()
    mock_calendar.is_slot_available.return_value = True
    mocker.patch("core.main._get_calendar_client", return_value=mock_calendar)

    await _handle_booking_intent(
        "6591234567",
        {
            "intent": "booking_draft",
            "service": "Follow-up intervention",
            "location": "Clinic",
            "date": "2027-03-15",
            "time": "10:00",
            "child_name": "Child Example",
            "patient_age_group": "Child (0-12)",
            "parent_name": "Parent Example",
            "referral_name": "None",
            "patient_resides_in_singapore": "yes",
            "booking_phone": "+6591234567",
        },
        "Checking the appointment.",
    )

    mock_calendar.create_event.assert_called_once()
    assert mock_calendar.create_event.call_args.kwargs["patient_age_group"] == "Child (0-12)"
    assert "child_dob" not in mock_calendar.create_event.call_args.kwargs
    mock_send.assert_awaited_once()


@pytest.mark.asyncio
async def test_follow_up_booking_is_made_without_dob_or_age_group(mocker):
    from core.main import _handle_booking_intent

    mocker.patch("core.main.CONFIG", {
        "client": {"name": "Test", "timezone": "Asia/Singapore"},
        "modules": {"booking": True, "payments": False},
        "booking": {
            "business_hours": {"start": "08:00", "end": "18:00"},
            "services": [{"name": "Follow-up intervention", "duration_minutes": 60, "price": 280}],
            "locations": [{"name": "Clinic", "address": "Clinic address", "days": ["monday"]}],
        },
    })
    mocker.patch("core.main.HISTORY.add")
    mocker.patch("core.main._patient_has_upcoming_appointment", return_value=False)
    mocker.patch(
        "core.main._save_confirmed_contact_label",
        new_callable=mocker.AsyncMock,
    )
    mock_send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    mock_calendar = mocker.MagicMock()
    mock_calendar.is_slot_available.return_value = True
    mocker.patch("core.main._get_calendar_client", return_value=mock_calendar)

    await _handle_booking_intent(
        "6591234567",
        {
            "intent": "booking_draft",
            "service": "Follow-up intervention",
            "location": "Clinic",
            "date": "2027-03-15",
            "time": "10:00",
            "child_name": "Child Example",
            "parent_name": "Parent Example",
            "referral_name": "None",
            "patient_resides_in_singapore": "yes",
            "booking_phone": "+6591234567",
        },
        "Checking the appointment.",
    )

    mock_calendar.create_event.assert_called_once()
    assert mock_calendar.create_event.call_args.kwargs["patient_age_group"] == ""
    assert "child_dob" not in mock_calendar.create_event.call_args.kwargs
    mock_send.assert_awaited_once()


@pytest.mark.asyncio
async def test_booking_intent_routes_non_singapore_resident_to_admin(mocker):
    from core.main import _handle_booking_intent

    mocker.patch("core.main.CONFIG", {
        "client": {"timezone": "Asia/Singapore"},
        "modules": {"booking": True, "payments": False},
        "booking": {
            "business_hours": {"start": "08:00", "end": "18:00"},
            "services": [{"name": "Initial evaluation", "duration_minutes": 60, "price": 300}],
            "locations": [{"name": "Clinic", "address": "Clinic address", "days": ["monday"]}],
        },
    })
    mocker.patch("core.main.HISTORY.add")
    pause = mocker.patch(
        "core.main._pause_for_handover",
        new_callable=mocker.AsyncMock,
        return_value=True,
    )
    mock_send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    mock_calendar = mocker.MagicMock()
    mocker.patch("core.main._get_calendar_client", return_value=mock_calendar)

    await _handle_booking_intent(
        "6591234567",
        {
            "intent": "booking_confirmed",
            "service": "Initial evaluation",
            "location": "Clinic",
            "date": "2027-03-15",
            "time": "10:00",
            "child_name": "Child Example",
            "child_dob": "2020-05-03",
            "parent_name": "Parent Example",
            "referral_name": "None",
            "patient_resides_in_singapore": "no",
        },
        "Checking the appointment.",
    )

    mock_calendar.create_event.assert_not_called()
    assert mock_send.call_args.args[1] == (
        "This booking needs review by our administrative team. "
        "Please leave any additional details here."
    )
    pause.assert_awaited_once_with("whatsapp", "6591234567", "admin")


@pytest.mark.asyncio
async def test_booking_intent_routes_second_appointment_to_admin(mocker):
    from core.main import _handle_booking_intent

    mocker.patch("core.main.CONFIG", {
        "client": {"timezone": "Asia/Singapore"},
        "modules": {"booking": True, "payments": True},
        "booking": {
            "business_hours": {"start": "08:00", "end": "18:00"},
            "services": [{"name": "Initial evaluation", "duration_minutes": 60, "price": 300}],
            "locations": [{"name": "Clinic", "address": "Clinic address", "days": ["monday"]}],
        },
    })
    mocker.patch("core.main.HISTORY.add")
    pause = mocker.patch(
        "core.main._pause_for_handover",
        new_callable=mocker.AsyncMock,
        return_value=True,
    )
    mock_send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    mock_calendar = mocker.MagicMock()
    mock_calendar.is_slot_available.return_value = True
    mock_calendar.has_upcoming_appointment_for_patient.return_value = True
    mocker.patch("core.main._get_calendar_client", return_value=mock_calendar)

    await _handle_booking_intent(
        "6591234567",
        {
            "intent": "booking_confirmed",
            "service": "Initial evaluation",
            "location": "Clinic",
            "date": "2027-03-15",
            "time": "10:00",
            "child_name": "Child Example",
            "child_dob": "2020-05-03",
            "parent_name": "Parent Example",
            "referral_name": "None",
            "patient_resides_in_singapore": "yes",
        },
        "Checking the appointment.",
    )

    mock_calendar.create_event.assert_not_called()
    assert mock_send.call_args.args[1] == (
        "This booking needs review by our administrative team. "
        "Please leave any additional details here."
    )
    pause.assert_awaited_once_with("whatsapp", "6591234567", "admin")


@pytest.mark.asyncio
async def test_booking_intent_cannot_bypass_saturday_reschedule_handoff(mocker):
    from core.main import _handle_booking_intent

    mocker.patch("core.main.CONFIG", {
        "client": {"timezone": "Asia/Singapore"},
        "modules": {"booking": True, "payments": False},
        "booking": {
            "business_hours": {"start": "08:00", "end": "18:00"},
            "services": [{"name": "Initial evaluation", "duration_minutes": 60, "price": 300}],
            "locations": [{"name": "Clinic", "address": "Clinic address", "days": ["monday"]}],
        },
    })
    mocker.patch("core.main.HISTORY.add")
    mocker.patch("core.main.HISTORY.get", return_value=[])
    mocker.patch("core.main._get_pending_modification", return_value=None)
    mocker.patch("core.main._conversation_suggests_modification", return_value=True)
    mocker.patch(
        "core.main._pause_for_handover",
        new_callable=mocker.AsyncMock,
        return_value=True,
    )
    mock_send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    mock_calendar = mocker.MagicMock()
    mock_calendar.is_slot_available.return_value = True
    mock_calendar.find_upcoming_events_by_phone.return_value = [{
        "id": "saturday-event",
        "date": "Saturday November 7, 2026",
    }]
    mocker.patch("core.main._get_calendar_client", return_value=mock_calendar)

    await _handle_booking_intent(
        "6591234567",
        {
            "intent": "booking_confirmed",
            "service": "Initial evaluation",
            "location": "Clinic",
            "date": "2027-03-15",
            "time": "10:00",
            "child_name": "Child Example",
            "child_dob": "2020-05-03",
            "parent_name": "Parent Example",
            "referral_name": "None",
            "patient_resides_in_singapore": "yes",
        },
        "Checking the appointment.",
    )

    mock_calendar.delete_event.assert_not_called()
    mock_calendar.create_event.assert_not_called()
    assert "Saturday appointments are prepaid at SGD 300" in mock_send.call_args.args[1]
    assert HANDOVER_PLACEHOLDER in mock_send.call_args.args[1]


@pytest.mark.asyncio
async def test_modification_request_states_weekday_policy(mocker):
    from core.main import _handle_modification_request
    from datetime import datetime, timedelta
    import pytz

    mocker.patch("core.main.CONFIG", {
        "client": {"timezone": "Asia/Singapore"},
        "modules": {"booking": True},
        "booking": {"calendar_id": "test@calendar"},
    })
    mocker.patch("core.main.HISTORY.add")
    mock_calendar = mocker.patch("core.main._get_calendar_client").return_value
    mock_calendar.find_upcoming_events_by_phone.return_value = [{
        "id": "weekday-event",
        "summary": "Initial evaluation",
        "date": "Monday November 9, 2026",
        "time": "10:00",
        "start_datetime": (
            datetime.now(pytz.timezone("Asia/Singapore")) + timedelta(days=3)
        ).isoformat(),
        "location": "",
    }]
    save_pending = mocker.patch("core.main._save_pending_modification")
    mock_send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)

    await _handle_modification_request("6591234567", "I can help with that.")

    assert "more than 36 hours before the appointment" in mock_send.call_args.args[1]
    assert "updated booking details" in mock_send.call_args.args[1]
    save_pending.assert_called_once_with("6591234567", mock_calendar.find_upcoming_events_by_phone.return_value[0])


@pytest.mark.asyncio
async def test_modification_within_36_hours_requires_mc_before_rescheduling(mocker):
    from core.main import _handle_modification_request
    from datetime import datetime, timedelta
    import pytz

    mocker.patch("core.main.CONFIG", {
        "client": {"timezone": "Asia/Singapore"},
        "modules": {"booking": True},
        "booking": {"calendar_id": "test@calendar"},
    })
    mocker.patch("core.main.HISTORY.add")
    mock_calendar = mocker.patch("core.main._get_calendar_client").return_value
    event = {
        "id": "weekday-event",
        "summary": "Initial evaluation",
        "date": "Wednesday November 25, 2026",
        "time": "10:00",
        "start_datetime": (
            datetime.now(pytz.timezone("Asia/Singapore")) + timedelta(hours=24)
        ).isoformat(),
        "location": "",
    }
    mock_calendar.find_upcoming_events_by_phone.return_value = [event]
    save_pending = mocker.patch("core.main._save_pending_modification")
    mock_send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)

    await _handle_modification_request("6591234567", "I can help with that.")

    assert "valid medical certificate (MC)" in mock_send.call_args.args[1]
    assert "reply YES or NO" in mock_send.call_args.args[1]
    save_pending.assert_called_once()
    assert event["awaiting_mc_confirmation"] is True


@pytest.mark.asyncio
async def test_no_mc_starts_cancel_and_rebook_flow(mocker):
    from core.main import _handle_rescheduling_mc_response

    event = {
        "id": "weekday-event",
        "awaiting_mc_confirmation": True,
    }
    mocker.patch("core.main._get_pending_modification", return_value=event)
    delete_pending = mocker.patch("core.main._delete_pending_modification")
    cancellation = mocker.patch(
        "core.main._handle_cancellation_request",
        new_callable=mocker.AsyncMock,
    )

    await _handle_rescheduling_mc_response(
        "6591234567",
        {"has_valid_mc": False},
    )

    delete_pending.assert_called_once_with("6591234567")
    assert "new booking from scratch" in cancellation.await_args.args[1]
    assert "all booking details again" in cancellation.await_args.args[1]


@pytest.mark.asyncio
async def test_modification_request_routes_saturday_to_admin(mocker):
    from core.main import _handle_modification_request

    mocker.patch("core.main.CONFIG", {
        "modules": {"booking": True},
        "booking": {"calendar_id": "test@calendar"},
    })
    mocker.patch("core.main.HISTORY.add")
    mock_calendar = mocker.patch("core.main._get_calendar_client").return_value
    mock_calendar.find_upcoming_events_by_phone.return_value = [{
        "id": "saturday-event",
        "summary": "Follow-up intervention",
        "date": "Saturday November 7, 2026",
        "time": "10:00",
        "location": "",
    }]
    save_pending = mocker.patch("core.main._save_pending_modification")
    pause = mocker.patch(
        "core.main._pause_for_handover",
        new_callable=mocker.AsyncMock,
        return_value=True,
    )
    mock_send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)

    await _handle_modification_request("6591234567", "I can help with that.")

    response = mock_send.call_args.args[1]
    assert "prepaid at SGD 300" in response
    assert HANDOVER_PLACEHOLDER in response
    assert "administrative team" not in response
    pause.assert_awaited_once_with("whatsapp", "6591234567", "admin")
    save_pending.assert_not_called()


@pytest.mark.asyncio
async def test_rescheduling_handoff_clears_pending_state_and_asks_patient_to_contact_clinic(mocker):
    from core.main import _handle_rescheduling_handoff

    mocker.patch("core.main.HISTORY.add")
    delete_modification = mocker.patch("core.main._delete_pending_modification")
    delete_cancellation = mocker.patch("core.main._delete_pending_cancellation")
    pause = mocker.patch(
        "core.main._pause_for_handover",
        new_callable=mocker.AsyncMock,
        return_value=True,
    )
    mock_send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)

    await _handle_rescheduling_handoff("6591234567")

    delete_modification.assert_called_once_with("6591234567")
    delete_cancellation.assert_called_once_with("6591234567")
    assert HANDOVER_PLACEHOLDER in mock_send.call_args.args[1]
    pause.assert_awaited_once_with("whatsapp", "6591234567", "admin")


def test_provider_retry_of_the_same_message_is_processed_once(mocker, monkeypatch):
    monkeypatch.setattr("core.main.validate_webhook_signature", lambda *args: True)
    monkeypatch.setattr("core.main._sally_should_reply", mocker.AsyncMock(return_value=True))
    process = mocker.AsyncMock(return_value=None)
    monkeypatch.setattr("core.main._process_message", process)

    first = client.post("/webhook", content=_whatsapp_text_body())
    retry = client.post("/webhook", content=_whatsapp_text_body())

    assert first.status_code == 200 and retry.status_code == 200
    assert process.await_count == 1


def test_different_messages_are_each_processed(mocker, monkeypatch):
    monkeypatch.setattr("core.main.validate_webhook_signature", lambda *args: True)
    monkeypatch.setattr("core.main._sally_should_reply", mocker.AsyncMock(return_value=True))
    process = mocker.AsyncMock(return_value=None)
    monkeypatch.setattr("core.main._process_message", process)
    other = json.loads(_whatsapp_text_body())
    other["entry"][0]["changes"][0]["value"]["messages"][0]["id"] = "wamid.other-message"

    client.post("/webhook", content=_whatsapp_text_body())
    client.post("/webhook", content=json.dumps(other))

    assert process.await_count == 2


def test_failed_processing_lets_the_provider_retry_through(mocker, monkeypatch):
    monkeypatch.setattr("core.main.validate_webhook_signature", lambda *args: True)
    monkeypatch.setattr("core.main._sally_should_reply", mocker.AsyncMock(return_value=True))
    process = mocker.AsyncMock(side_effect=[RuntimeError("boom"), None])
    monkeypatch.setattr("core.main._process_message", process)
    failing_client = TestClient(app, raise_server_exceptions=False)

    first = failing_client.post("/webhook", content=_whatsapp_text_body())
    retry = failing_client.post("/webhook", content=_whatsapp_text_body())

    # The reply runs after the 200 is sent, so a failure is logged and not retried
    # by the provider; the message id is forgotten so a later redelivery still works.
    assert first.status_code == 200
    assert retry.status_code == 200
    assert process.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("intent_name", ["availability_range_check", "availability_check"])
async def test_whatsapp_no_calendar_check_before_booking_details(mocker, intent_name):
    from core.main import _BOOKING_DETAILS_REQUIRED, _process_message

    history = mocker.MagicMock()
    history.get.return_value = []
    mocker.patch("core.main.HISTORY", history)
    mocker.patch("core.main.CONFIG", {"modules": {"booking": True}})
    mocker.patch(
        "core.main._handle_whatsapp_attendance_confirmation",
        new_callable=mocker.AsyncMock,
        return_value=False,
    )
    mocker.patch(
        "core.main.get_ai_response",
        return_value='I am checking. {"intent": "%s", "service": "Initial evaluation"}' % intent_name,
    )
    range_check = mocker.patch("core.main.check_availability_range")
    slot_check = mocker.patch("core.main.check_slot_availability")
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)

    await _process_message("6591234567", "When is Sarah next free?")

    range_check.assert_not_called()
    slot_check.assert_not_called()
    send.assert_awaited_once_with("6591234567", _BOOKING_DETAILS_REQUIRED)


def test_booking_details_provided_needs_two_names_and_a_date_of_birth():
    from core.main import _booking_details_provided

    person_a = "<PII_PERSON_" + "a" * 32 + ">"
    person_b = "<PII_PERSON_" + "b" * 32 + ">"
    dob = "<PII_DOB_" + "c" * 32 + ">"
    assert not _booking_details_provided([], "When is Sarah next free?")
    assert not _booking_details_provided([{"role": "user", "content": f"{person_a} {dob}"}], "")
    assert not _booking_details_provided([{"role": "user", "content": f"{person_a} {person_b}"}], "")
    assert _booking_details_provided([{"role": "user", "content": f"{person_a} {dob}"}], f"I am {person_b}")


def _whatsapp_text_body_sent(seconds_ago: int):
    payload = json.loads(_whatsapp_text_body())
    message = payload["entry"][0]["changes"][0]["value"]["messages"][0]
    message["timestamp"] = str(int(time.time()) - seconds_ago)
    return json.dumps(payload)


def test_whatsapp_reply_is_scheduled_after_the_response(mocker, monkeypatch):
    from fastapi import BackgroundTasks
    from core.main import _receive_whatsapp_message

    monkeypatch.setattr("core.main._dashboard_store", None)
    monkeypatch.setattr("core.main._sally_should_reply", mocker.AsyncMock(return_value=True))
    answer = mocker.patch("core.main._answer_whatsapp_message", new_callable=mocker.AsyncMock)
    tasks = BackgroundTasks()
    message = json.loads(_whatsapp_text_body())["entry"][0]["changes"][0]["value"]["messages"][0]

    asyncio.run(_receive_whatsapp_message({}, message, tasks))

    assert len(tasks.tasks) == 1
    answer.assert_not_awaited()


def test_whatsapp_message_older_than_ten_minutes_is_saved_not_answered(mocker, monkeypatch):
    monkeypatch.setattr("core.main.validate_webhook_signature", lambda *args: True)
    monkeypatch.setattr("core.main._dashboard_store", None)
    monkeypatch.setattr("core.main._sally_should_reply", mocker.AsyncMock(return_value=True))
    process = mocker.AsyncMock(return_value=None)
    monkeypatch.setattr("core.main._process_message", process)
    history = mocker.MagicMock()
    monkeypatch.setattr("core.main.HISTORY", history)

    response = client.post("/webhook", content=_whatsapp_text_body_sent(11 * 60))

    assert response.status_code == 200
    process.assert_not_awaited()
    history.add.assert_called_once_with(
        "15551234567", "user", "I need help from a consultant", message_id="wamid.test-message"
    )


def test_whatsapp_recent_message_is_answered(mocker, monkeypatch):
    monkeypatch.setattr("core.main.validate_webhook_signature", lambda *args: True)
    monkeypatch.setattr("core.main._dashboard_store", None)
    monkeypatch.setattr("core.main._sally_should_reply", mocker.AsyncMock(return_value=True))
    process = mocker.AsyncMock(return_value=None)
    monkeypatch.setattr("core.main._process_message", process)

    response = client.post("/webhook", content=_whatsapp_text_body_sent(60))

    assert response.status_code == 200
    process.assert_awaited_once()


def test_message_dedupe_lasts_a_week():
    from core.main import MESSAGE_DEDUPE_TTL

    assert MESSAGE_DEDUPE_TTL == 7 * 24 * 60 * 60


def test_modification_already_shown_only_after_appointment_displayed(mocker):
    from core.main import _modification_already_shown

    get = mocker.patch("core.main._get_pending_modification")
    get.return_value = {"appointment_shown": True}
    assert _modification_already_shown("65") is True
    get.return_value = {"appointment_shown": True, "awaiting_mc_confirmation": True}
    assert _modification_already_shown("65") is False
    get.return_value = {}
    assert _modification_already_shown("65") is False
    get.return_value = None
    assert _modification_already_shown("65") is False


@pytest.mark.asyncio
async def test_modification_request_marks_appointment_shown(mocker):
    from core.main import _start_modification_for_event

    mocker.patch("core.main.HISTORY.add")
    mocker.patch("core.main._modification_requires_mc", return_value=False)
    save = mocker.patch("core.main._save_pending_modification")
    mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    event = {"summary": "S", "date": "Monday", "time": "16:00"}
    await _start_modification_for_event("65", event, "ok")
    assert save.call_args.args[1]["appointment_shown"] is True


@pytest.mark.asyncio
async def test_pending_reschedule_state_is_passed_to_model(mocker):
    import core.main as m

    captured = {}

    def fake_ai(*a, **kw):
        captured.update(kw)
        return "Which hour would you like?"

    mocker.patch("core.main.get_ai_response", side_effect=fake_ai)
    mocker.patch("core.main._get_pending_modification",
                 return_value={"appointment_shown": True, "summary": "S"})
    mocker.patch("core.main.HISTORY.add")
    mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    handler = m._process_message
    await handler("6591234567", "11 January 4:30pm")
    assert "pending_reschedule_context" in captured


def test_requested_slot_validates_and_flags_half_hours():
    from core.main import _requested_slot, _requested_slot_text

    assert _requested_slot({"requested_date": "2027-01-12", "requested_time": "15:00"}) == {
        "requested_date": "2027-01-12", "requested_time": "15:00"}
    assert _requested_slot({"requested_date": "tomorrow", "requested_time": "3pm"}) == {}
    event = {"requested_date": "2027-01-11", "requested_time": "16:30"}
    text = _requested_slot_text(event)
    assert "only on the hour" in text and "requested_time" not in event
    on_hour = {"requested_date": "2027-01-12", "requested_time": "15:00"}
    assert "2027-01-12 at 15:00" in _requested_slot_text(on_hour)
    assert _requested_slot_text({}) == ""


@pytest.mark.asyncio
async def test_modification_request_keeps_date_given_in_first_message(mocker):
    from core.main import _start_modification_for_event

    mocker.patch("core.main.HISTORY.add")
    mocker.patch("core.main._modification_requires_mc", return_value=False)
    mocker.patch("core.main._save_pending_modification")
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    event = {"summary": "S", "date": "Monday", "time": "16:00"}
    await _start_modification_for_event(
        "65", event, "ok",
        requested_slot={"requested_date": "2027-01-12", "requested_time": "15:00"},
    )
    assert "You asked for 2027-01-12 at 15:00" in send.call_args.args[1]
    assert "What new date and time" not in send.call_args.args[1]


@pytest.mark.asyncio
async def test_repeated_lookup_is_retried_once_for_a_booking_draft(mocker):
    import core.main as m

    calls = []

    def fake_ai(*a, **kw):
        calls.append(kw)
        if len(calls) == 1:
            return 'Sure.\n{"intent": "modification_request"}'
        return "Which hour would you like?"

    mocker.patch("core.main.get_ai_response", side_effect=fake_ai)
    mocker.patch("core.main._get_pending_modification",
                 return_value={"appointment_shown": True, "summary": "S"})
    lookup = mocker.patch("core.main._handle_modification_request", new_callable=mocker.AsyncMock)
    mocker.patch("core.main.HISTORY.add")
    send = mocker.patch("core.main.WA.send_text", new_callable=mocker.AsyncMock)
    await m._process_message("6591234567", "11 January 4:30pm")
    assert len(calls) == 2
    assert "wrongly repeated" in calls[1]["pending_reschedule_context"]
    lookup.assert_not_called()
    assert send.call_args.args[1] == "Which hour would you like?"
