"""Conversation history contains sanitized text; identifying values live in the map."""

import hashlib
import json
import logging
import os
import threading
import time

from core.privacy import (
    TTL_SECONDS,
    PrivacyError,
    SanitizedText,
    refresh_known_identifiers,
    sanitize_message,
)

MAX_MESSAGES = 20
logger = logging.getLogger(__name__)


class _PrivateHistory:
    def __init__(self, *, channel="whatsapp", config=None, knowledge=""):
        self.channel = channel
        self.config = config or {}
        self.knowledge = knowledge

    def _scope(self, contact: str) -> str:
        return f"{self.channel}:{contact}"

    def _sanitize(self, contact, role, content, previous):
        return sanitize_message(content, role=role, scope=self._scope(contact), previous=previous,
                                config=self.config, knowledge=self.knowledge)

    def _append(self, contact, role, content, messages):
        safe = self._sanitize(contact, role, content, messages)
        messages = refresh_known_identifiers([*messages, {"role": role, "content": safe}],
                                            scope=self._scope(contact))
        return safe, messages


class InMemoryHistory(_PrivateHistory):
    def __init__(self, max_messages=MAX_MESSAGES, *, channel="whatsapp", config=None,
                 knowledge="", clock=time.monotonic):
        super().__init__(channel=channel, config=config, knowledge=knowledge)
        self._store = {}
        self._expiry = {}
        self._max = max_messages
        self._clock = clock
        self._lock = threading.RLock()

    def add(self, phone: str, role: str, content: str) -> SanitizedText | None:
        with self._lock:
            try:
                safe, messages = self._append(phone, role, content, self.get(phone))
                self._store[phone] = messages[-self._max:]
                self._expiry[phone] = self._clock() + TTL_SECONDS
                return safe
            except PrivacyError:
                if role != "assistant":
                    raise
                # Local acknowledgements can still be delivered, but their raw
                # text must never be retained if sanitization is unavailable.
                logger.error("Assistant message not retained: privacy processing unavailable")
                return None

    def get(self, phone: str) -> list[dict]:
        with self._lock:
            if self._expiry.get(phone, 0) <= self._clock():
                self._store.pop(phone, None)
                self._expiry.pop(phone, None)
            return [dict(message) for message in self._store.get(phone, [])]


class RedisHistory(_PrivateHistory):
    def __init__(self, redis_url: str, max_messages=MAX_MESSAGES, ttl_seconds=TTL_SECONDS,
                 *, channel="whatsapp", config=None, knowledge=""):
        super().__init__(channel=channel, config=config, knowledge=knowledge)
        import redis
        self._redis = redis.from_url(redis_url, decode_responses=True,
                                     socket_connect_timeout=3, socket_timeout=3)
        self._max = max_messages
        self._ttl = min(ttl_seconds, TTL_SECONDS)

    def _key(self, phone: str) -> str:
        # A separate version excludes legacy, unsanitized history from this pipeline.
        digest = hashlib.sha256(self._scope(phone).encode()).hexdigest()
        return f"history:v2:{digest}"

    def add(self, phone: str, role: str, content: str) -> SanitizedText | None:
        key = self._key(phone)
        try:
            # Always acquire the history lock before the privacy-map lock.
            with self._redis.lock(key + ":lock", timeout=60, blocking_timeout=10):
                safe, messages = self._append(phone, role, content, self.get(phone))
                self._redis.setex(key, self._ttl, json.dumps(messages[-self._max:], ensure_ascii=False))
                return safe
        except Exception:
            if role == "assistant":
                logger.error("Assistant message not retained: privacy processing unavailable")
                return None
            raise PrivacyError() from None

    def get(self, phone: str) -> list[dict]:
        try:
            raw = self._redis.get(self._key(phone))
            messages = json.loads(raw) if raw else []
            if not isinstance(messages, list):
                raise PrivacyError()
            for message in messages:
                if (message["role"] not in {"user", "assistant"}
                        or not isinstance(message["content"], str)):
                    raise PrivacyError()
            return [{"role": message["role"], "content": SanitizedText(
                message["content"], self._scope(phone),
            )} for message in messages]
        except Exception:
            raise PrivacyError() from None


def get_history(*, channel="whatsapp", config=None, knowledge="") -> InMemoryHistory | RedisHistory:
    redis_url = os.environ.get("REDIS_URL")
    if redis_url:
        try:
            history = RedisHistory(redis_url, channel=channel, config=config, knowledge=knowledge)
            history._redis.ping()
            return history
        except Exception:
            pass
    return InMemoryHistory(channel=channel, config=config, knowledge=knowledge)
