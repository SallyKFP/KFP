import hashlib
import hmac
import logging
import httpx
from core.phone import normalize_phone

logger = logging.getLogger(__name__)

WA_API_VERSION = "v22.0"
WA_API_BASE = f"https://graph.facebook.com/{WA_API_VERSION}"


def validate_webhook_signature(body: bytes, signature: str, app_secret: str) -> bool:
    """Validate Meta webhook HMAC-SHA256 signature."""
    if not signature.startswith("sha256="):
        return False
    expected = "sha256=" + hmac.new(app_secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature)


def validate_360dialog_webhook_signature(
    body: bytes, signature: str, platform_secret: str
) -> bool:
    """Validate a 360dialog webhook HMAC-SHA256 signature."""
    if not signature:
        return False
    expected = hmac.new(platform_secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature)


def _error_summary(response: httpx.Response) -> str:
    """Status plus provider error fields only; never the request body or recipient."""
    summary = {"status": response.status_code}
    try:
        data = response.json()
    except ValueError:
        return str(summary)
    if not isinstance(data, dict):
        return str(summary)
    error = data.get("error")
    meta = data.get("meta")
    if isinstance(error, dict):
        for key in ("type", "code", "error_subcode", "message", "fbtrace_id"):
            if key in error:
                summary[key] = str(error[key])[:300]
        details = error.get("error_data")
        if isinstance(details, dict) and "details" in details:
            summary["details"] = str(details["details"])[:300]
    elif isinstance(meta, dict):
        for key in ("http_code", "developer_message", "360dialog_trace_id"):
            if key in meta:
                summary[key] = str(meta[key])[:300]
    return str(summary)


def _template_payload(
    to: str,
    name: str,
    language_code: str,
    body_parameters: list[str],
) -> dict:
    return {
        "messaging_product": "whatsapp",
        "recipient_type": "individual",
        "to": to,
        "type": "template",
        "template": {
            "name": name,
            "language": {"code": language_code},
            "components": [
                {
                    "type": "body",
                    "parameters": [
                        {"type": "text", "text": parameter}
                        for parameter in body_parameters
                    ],
                }
            ],
        },
    }


class WhatsAppClient:
    def __init__(self, phone_number_id: str, access_token: str):
        self._phone_number_id = phone_number_id
        self._token = access_token
        self._client = httpx.AsyncClient(timeout=30)

    @property
    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self._token}"}

    async def send_text(self, to: str, text: str) -> None:
        to = normalize_phone(to)
        url = f"{WA_API_BASE}/{self._phone_number_id}/messages"
        payload = {
            "messaging_product": "whatsapp",
            "to": to,
            "type": "text",
            "text": {"body": text},
        }
        resp = await self._client.post(url, json=payload, headers=self._headers)
        if not resp.is_success:
            logger.error('WhatsApp message delivery failed: %s', _error_summary(resp))
            resp.raise_for_status()

    async def send_template(
        self,
        to: str,
        name: str,
        language_code: str,
        body_parameters: list[str],
    ) -> None:
        to = normalize_phone(to)
        url = f"{WA_API_BASE}/{self._phone_number_id}/messages"
        response = await self._client.post(
            url,
            json=_template_payload(to, name, language_code, body_parameters),
            headers=self._headers,
        )
        if not response.is_success:
            logger.error("WhatsApp template delivery failed: %s", _error_summary(response))
            response.raise_for_status()


class DialogClient:
    def __init__(self, api_key: str, messaging_api_url: str):
        self._api_key = api_key
        url = messaging_api_url.rstrip("/")
        self._messages_url = url if url.endswith("/messages") else f"{url}/messages"
        self._client = httpx.AsyncClient(timeout=30)

    async def send_text(self, to: str, text: str) -> None:
        to = normalize_phone(to)
        payload = {
            "messaging_product": "whatsapp",
            "to": to,
            "type": "text",
            "text": {"body": text},
        }
        response = await self._client.post(
            self._messages_url,
            json=payload,
            headers={"D360-API-KEY": self._api_key},
        )
        if not response.is_success:
            logger.error('360dialog message delivery failed: %s', _error_summary(response))
            response.raise_for_status()

    async def send_template(
        self,
        to: str,
        name: str,
        language_code: str,
        body_parameters: list[str],
    ) -> None:
        to = normalize_phone(to)
        response = await self._client.post(
            self._messages_url,
            json=_template_payload(to, name, language_code, body_parameters),
            headers={"D360-API-KEY": self._api_key},
        )
        if not response.is_success:
            logger.error("360dialog template delivery failed: %s", _error_summary(response))
            response.raise_for_status()


class DialogSandboxClient:
    """360dialog sandbox text messages, restricted to one test recipient."""

    def __init__(self, api_key: str, recipient: str):
        self._api_key = api_key
        self._recipient = recipient
        self._client = httpx.AsyncClient(timeout=30)

    async def send_text(self, to: str, text: str) -> None:
        if to != self._recipient:
            raise ValueError("The recipient does not match the configured sandbox recipient.")
        response = await self._client.post(
            "https://waba-sandbox.360dialog.io/v1/messages",
            headers={"D360-API-KEY": self._api_key},
            json={
                "messaging_product": "whatsapp",
                "to": to,
                "type": "text",
                "text": {"body": text},
            },
        )
        response.raise_for_status()

    async def aclose(self) -> None:
        await self._client.aclose()
