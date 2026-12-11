import json
import os
import pytest
from unittest.mock import AsyncMock, MagicMock

os.environ.setdefault("ANTHROPIC_API_KEY", "test")
os.environ.setdefault("WHATSAPP_ACCESS_TOKEN", "test")
os.environ.setdefault("WHATSAPP_PHONE_NUMBER_ID", "123")
os.environ.setdefault("WHATSAPP_VERIFY_TOKEN", "mytoken")
os.environ.setdefault("WHATSAPP_APP_SECRET", "appsecret")
os.environ.setdefault("INTERNAL_SECRET", "internalsecret")
os.environ.setdefault("MP_ACCESS_TOKEN", "TEST-token")
os.environ.setdefault("MP_WEBHOOK_SECRET", "mpwebhooksecret")
os.environ.setdefault("GOOGLE_CALENDAR_ID", "test@calendar")
os.environ.setdefault("GOOGLE_CALENDAR_OWNER_EMAIL", "test@test.com")

from fastapi.testclient import TestClient
from core.main import app

client = TestClient(app)


def test_payment_webhook_approved(mocker):
    """When payment is approved, calendar event is created and user is notified."""
    pending = {
        "phone": "5491112345678",
        "service": "Dental Cleaning",
        "date": "2026-03-16",
        "time": "10:00",
        "location": "Downtown Office",
        "user_name": "Jane Smith",
        "child_name": "Jane Child",
        "parent_name": "Jane Smith",
        "referral_name": "None",
        "patient_age_group": "Child (0-12)",
        "observations": "Enjoys playing",
        "price": 150,
        "duration_minutes": 60,
        "location_address": "456 Oak Avenue, Springfield",
    }
    mock_redis = MagicMock()
    mock_redis.get.return_value = json.dumps(pending)
    mocker.patch("core.main._get_pending_payment_redis", return_value=mock_redis)

    mock_mp = MagicMock()
    mock_mp.get_payment.return_value = {
        "status": "approved",
        "id": "pay_123",
        "external_reference": "5491112345678",
    }
    mocker.patch("core.main._get_mp_client", return_value=mock_mp)

    mock_calendar = MagicMock()
    mocker.patch("core.main._get_calendar_client", return_value=mock_calendar)

    mock_send = mocker.patch("core.main.WA.send_text", new_callable=AsyncMock)

    body = json.dumps({"action": "payment.updated", "data": {"id": "pay_123"}}).encode()
    resp = client.post("/payments/webhook", content=body,
        headers={"X-Signature": "ts=123,v1=skip", "Content-Type": "application/json"})

    assert resp.status_code == 200
    mock_calendar.create_event.assert_called_once()
    event_args = mock_calendar.create_event.call_args.kwargs
    assert event_args["referral_name"] == "None"
    assert event_args["patient_age_group"] == "Child (0-12)"
    assert event_args["observations"] == "Enjoys playing"
    assert event_args["duration_minutes"] == 60
    assert "location_address" not in event_args
    mock_send.assert_called_once()
    confirmation = mock_send.call_args[0][1]
    assert "confirmed" in confirmation.lower()
    assert "Jane Child" in confirmation
    assert "Cancellations/reschedulements policy:" in confirmation
    assert "maximum of two adults" in confirmation
    assert "10 minutes early" in confirmation
    assert "5 minutes early" in confirmation


def test_payment_webhook_rejected(mocker):
    """When payment is rejected, user is notified and slot is released."""
    pending = {
        "phone": "5491112345678",
        "service": "Dental Cleaning",
        "date": "2026-03-16",
        "time": "10:00",
        "location": "Downtown Office",
        "user_name": "Jane Smith",
        "child_name": "Jane Child",
        "parent_name": "Jane Smith",
        "referral_name": "None",
        "patient_age_group": "Child (0-12)",
        "price": 150,
        "duration_minutes": 60,
        "location_address": "456 Oak Avenue, Springfield",
    }
    mock_redis = MagicMock()
    mock_redis.get.return_value = json.dumps(pending)
    mocker.patch("core.main._get_pending_payment_redis", return_value=mock_redis)

    mock_mp = MagicMock()
    mock_mp.get_payment.return_value = {
        "status": "rejected",
        "id": "pay_456",
        "external_reference": "5491112345678",
    }
    mocker.patch("core.main._get_mp_client", return_value=mock_mp)

    mock_calendar = MagicMock()
    mocker.patch("core.main._get_calendar_client", return_value=mock_calendar)
    mock_send = mocker.patch("core.main.WA.send_text", new_callable=AsyncMock)

    body = json.dumps({"action": "payment.updated", "data": {"id": "pay_456"}}).encode()
    resp = client.post("/payments/webhook", content=body,
        headers={"X-Signature": "ts=123,v1=skip", "Content-Type": "application/json"})

    assert resp.status_code == 200
    mock_calendar.create_event.assert_not_called()
    mock_calendar.release_slot.assert_called_once()
    mock_send.assert_called_once()


def test_payment_webhook_unknown_action(mocker):
    """Non-payment actions are ignored."""
    body = json.dumps({"action": "merchant_order.updated", "data": {"id": "123"}}).encode()
    resp = client.post("/payments/webhook", content=body,
        headers={"X-Signature": "ts=123,v1=skip", "Content-Type": "application/json"})
    assert resp.status_code == 200
