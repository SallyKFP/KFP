import hashlib
import hmac
import json
import pytest
from core.whatsapp import (
    DialogClient,
    validate_360dialog_webhook_signature,
    validate_webhook_signature,
    WhatsAppClient,
)

SECRET = "test_app_secret"
BODY = b'{"test": "data"}'


@pytest.mark.asyncio
async def test_client_send_raises_on_api_failure(httpx_mock):
    import httpx

    httpx_mock.add_response(url="https://graph.facebook.com/v22.0/123/messages", status_code=400)
    client = WhatsAppClient(phone_number_id="123", access_token="token")
    with pytest.raises(httpx.HTTPStatusError):
        await client.send_text("54911111111", "hello")


def _make_sig(body: bytes, secret: str) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()

def test_valid_signature():
    sig = _make_sig(BODY, SECRET)
    assert validate_webhook_signature(BODY, sig, SECRET) is True

def test_invalid_signature():
    assert validate_webhook_signature(BODY, "sha256=invalid", SECRET) is False

def test_missing_sha256_prefix():
    assert validate_webhook_signature(BODY, "invalidsig", SECRET) is False

@pytest.mark.asyncio
async def test_client_send_calls_api(httpx_mock):
    from core.whatsapp import WhatsAppClient
    httpx_mock.add_response(url="https://graph.facebook.com/v22.0/123/messages", json={"messages": [{"id": "msg_id"}]})
    client = WhatsAppClient(phone_number_id="123", access_token="token")
    await client.send_text("54911111111", "hola")
    # No exception = pass
    request = httpx_mock.get_request()
    assert request.headers["Authorization"] == "Bearer token"


@pytest.mark.asyncio
async def test_meta_client_sends_template_with_body_parameters(httpx_mock):
    endpoint = "https://graph.facebook.com/v22.0/123/messages"
    httpx_mock.add_response(url=endpoint, json={"messages": [{"id": "msg_id"}]})
    client = WhatsAppClient(phone_number_id="123", access_token="token")

    await client.send_template(
        "6591234567",
        "physio_appointment_reminder",
        "en",
        ["Jane", "Consultant Sarah", "Thursday, 19 March 2026, 10:00"],
    )

    request = httpx_mock.get_request()
    payload = json.loads(request.content)
    assert payload["type"] == "template"
    assert payload["template"]["name"] == "physio_appointment_reminder"
    assert payload["template"]["language"] == {"code": "en"}
    parameters = payload["template"]["components"][0]["parameters"]
    assert [parameter["text"] for parameter in parameters] == [
        "Jane",
        "Consultant Sarah",
        "Thursday, 19 March 2026, 10:00",
    ]


@pytest.mark.asyncio
async def test_360dialog_client_sends_with_channel_api_key(httpx_mock):
    httpx_mock.add_response(
        url="https://waba-v2.360dialog.io/messages",
        json={"messages": [{"id": "msg_id"}]},
    )
    client = DialogClient(
        api_key="channel-key",
        messaging_api_url="https://waba-v2.360dialog.io",
    )
    await client.send_text("6591234567", "hello")

    request = httpx_mock.get_request()
    assert request.headers["D360-API-KEY"] == "channel-key"
    assert request.headers.get("Authorization") is None
    assert json.loads(request.content)["to"] == "6591234567"


@pytest.mark.asyncio
async def test_360dialog_client_sends_template(httpx_mock):
    endpoint = "https://waba-v2.360dialog.io/messages"
    httpx_mock.add_response(url=endpoint, json={"messages": [{"id": "msg_id"}]})
    client = DialogClient("channel-key", "https://waba-v2.360dialog.io")

    await client.send_template(
        "6591234567",
        "physio_appointment_reminder",
        "en",
        ["Jane", "Consultant Sarah", "Thursday, 19 March 2026, 10:00"],
    )

    request = httpx_mock.get_request()
    payload = json.loads(request.content)
    assert request.headers["D360-API-KEY"] == "channel-key"
    assert payload["type"] == "template"
    assert payload["template"]["name"] == "physio_appointment_reminder"
    parameters = payload["template"]["components"][0]["parameters"]
    assert [parameter["text"] for parameter in parameters] == [
        "Jane",
        "Consultant Sarah",
        "Thursday, 19 March 2026, 10:00",
    ]


@pytest.mark.asyncio
async def test_360dialog_client_accepts_messages_endpoint_url(httpx_mock):
    endpoint = "https://waba-v2.360dialog.io/messages"
    httpx_mock.add_response(url=endpoint, json={"messages": [{"id": "msg_id"}]})
    client = DialogClient(api_key="channel-key", messaging_api_url=endpoint)

    await client.send_text("6591234567", "hello")

    assert str(httpx_mock.get_request().url) == endpoint


def test_valid_360dialog_webhook_signature():
    signature = hmac.new(SECRET.encode(), BODY, hashlib.sha256).hexdigest()
    assert validate_360dialog_webhook_signature(BODY, signature, SECRET) is True


def test_invalid_360dialog_webhook_signature():
    assert validate_360dialog_webhook_signature(BODY, "invalid", SECRET) is False


def test_failure_reason_is_static_category_without_provider_text(caplog):
    import logging
    import httpx
    from core.whatsapp import _log_failure_reason

    response = httpx.Response(
        400,
        json={"error": {"code": 132001, "message": "Template Zqv does not exist for +6281234567890"}},
    )
    with caplog.at_level(logging.ERROR):
        _log_failure_reason(response)
    assert "template name or language not found" in caplog.text
    assert "Zqv" not in caplog.text and "6281234567890" not in caplog.text


def test_failure_reason_handles_non_json(caplog):
    import logging
    import httpx
    from core.whatsapp import _log_failure_reason

    with caplog.at_level(logging.ERROR):
        _log_failure_reason(httpx.Response(502, text="<html>bad gateway</html>"))
    assert "provider server error" in caplog.text


def test_failure_reason_distinguishes_unknown_code_from_unknown_format(caplog):
    import logging
    import httpx
    from core.whatsapp import _log_failure_reason

    with caplog.at_level(logging.ERROR):
        _log_failure_reason(httpx.Response(400, json={"error": {"code": 999999}}))
        _log_failure_reason(httpx.Response(400, json={"meta": {"http_code": 400}}))
        _log_failure_reason(httpx.Response(400, json={"error": {"code": 131009}}))
    assert "provider error code not recognised" in caplog.text
    assert "unexpected format" in caplog.text
    assert "invalid or missing parameter" in caplog.text
