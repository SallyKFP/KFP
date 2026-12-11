"""Conversation history contains sanitized text; identifying values live in the map."""

import hashlib
import json
import logging
import os
import threading
import time
from abc import ABC, abstractmethod

from core.privacy import (
    TTL_SECONDS,
    PrivacyError,
    SanitizedText,
    refresh_known_identifiers,
    sanitize_message,
)

MAX_MESSAGES = 50
logger = logging.getLogger(__name__)


class MessageRevoked(Exception):
    """A message was deleted before it could be processed."""


class _PrivateHistory(ABC):
    def __init__(self, *, channel="whatsapp", config=None, knowledge=""):
        self.channel = channel
        self.config = config or {}
        self.knowledge = knowledge

    def _scope(self, contact: str) -> str:
        return f"{self.channel}:{contact}"

    @abstractmethod
    def add(
        self, phone: str, role: str, content: str, *, message_id: str | None = None
    ) -> SanitizedText | None:
        raise NotImplementedError

    def add_handover(
        self, phone: str, role: str, content: str, *, message_id: str
    ) -> SanitizedText | None:
        return self.add(phone, role, content, message_id=message_id)

    def _sanitize(self, contact, role, content, previous):
        return sanitize_message(content, role=role, scope=self._scope(contact), previous=previous,
                                config=self.config, knowledge=self.knowledge)

    def _message_key(self, contact: str, message_id: str) -> str:
        digest = hashlib.sha256(
            (self._scope(contact) + "\0" + message_id).encode()
        ).hexdigest()
        return f"history:revoked:{digest}"

    def _append(self, contact, role, content, messages, message_id=None):
        safe = self._sanitize(contact, role, content, messages)
        records = [*messages, {"role": role, "content": safe}]
        refreshed = refresh_known_identifiers(records, scope=self._scope(contact))
        for original, updated in zip(records, refreshed):
            if "message_id" in original:
                updated["message_id"] = original["message_id"]
        if message_id:
            refreshed[-1]["message_id"] = message_id
        return safe, refreshed


class InMemoryHistory(_PrivateHistory):
    def __init__(self, max_messages=MAX_MESSAGES, *, channel="whatsapp", config=None,
                 knowledge="", clock=time.monotonic, shared_store_unavailable=False):
        super().__init__(channel=channel, config=config, knowledge=knowledge)
        self._store = {}
        self._expiry = {}
        self._revoked = {}
        self._max = max_messages
        self._clock = clock
        self._shared_store_unavailable = shared_store_unavailable
        self._lock = threading.RLock()

    def add_handover(
        self, phone: str, role: str, content: str, *, message_id: str
    ) -> SanitizedText | None:
        if self._shared_store_unavailable:
            raise PrivacyError()
        return self.add(phone, role, content, message_id=message_id)

    def add(self, phone: str, role: str, content: str, *, message_id: str | None = None) -> SanitizedText | None:
        with self._lock:
            try:
                if role == "staff" and self._shared_store_unavailable:
                    raise PrivacyError()
                if message_id and self._revoked.get(self._message_key(phone, message_id), 0) > self._clock():
                    raise MessageRevoked()
                self.get(phone)
                if message_id:
                    existing = next(
                        (item for item in self._store.get(phone, [])
                         if item.get("message_id") == message_id), None,
                    )
                    if existing:
                        return existing["content"]
                safe, messages = self._append(
                    phone, role, content, self._store.get(phone, []), message_id,
                )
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
            return [{"role": message["role"], "content": message["content"]}
                    for message in self._store.get(phone, [])]

    def revoke(self, phone: str, message_id: str) -> None:
        if self._shared_store_unavailable:
            raise PrivacyError()
        with self._lock:
            now = self._clock()
            self._revoked = {key: expiry for key, expiry in self._revoked.items() if expiry > now}
            self._revoked[self._message_key(phone, message_id)] = now + TTL_SECONDS
            self.get(phone)
            if phone in self._store:
                self._store[phone] = [
                    record for record in self._store[phone]
                    if record.get("message_id") != message_id
                ]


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

    def add(self, phone: str, role: str, content: str, *, message_id: str | None = None) -> SanitizedText | None:
        key = self._key(phone)
        try:
            # Always acquire the history lock before the privacy-map lock.
            with self._redis.lock(key + ":lock", timeout=60, blocking_timeout=10):
                if message_id and self._redis.get(self._message_key(phone, message_id)):
                    raise MessageRevoked()
                records = self._get_records(phone)
                if message_id:
                    existing = next(
                        (item for item in records if item.get("message_id") == message_id), None,
                    )
                    if existing:
                        return existing["content"]
                safe, messages = self._append(
                    phone, role, content, records, message_id,
                )
                self._redis.setex(key, self._ttl, json.dumps(messages[-self._max:], ensure_ascii=False))
                return safe
        except MessageRevoked:
            raise
        except Exception:
            if role == "assistant":
                logger.error("Assistant message not retained: privacy processing unavailable")
                return None
            raise PrivacyError() from None

    def _get_records(self, phone: str) -> list[dict]:
        raw = self._redis.get(self._key(phone))
        messages = json.loads(raw) if raw else []
        if not isinstance(messages, list):
            raise PrivacyError()
        for message in messages:
            if (message["role"] not in {"user", "assistant", "staff"}
                    or not isinstance(message["content"], str)
                    or ("message_id" in message and not isinstance(message["message_id"], str))):
                raise PrivacyError()
        identified = [message for message in messages if message.get("message_id")]
        revoked = self._redis.mget([
            self._message_key(phone, message["message_id"]) for message in identified
        ]) if identified else []
        revoked_ids = {message["message_id"] for message, marker in zip(identified, revoked) if marker}
        return [{**message, "content": SanitizedText(message["content"], self._scope(phone))}
                for message in messages if message.get("message_id") not in revoked_ids]

    def get(self, phone: str) -> list[dict]:
        try:
            return [{"role": message["role"], "content": message["content"]}
                    for message in self._get_records(phone)]
        except Exception:
            raise PrivacyError() from None

    def revoke(self, phone: str, message_id: str) -> None:
        key = self._key(phone)
        try:
            with self._redis.lock(key + ":lock", timeout=60, blocking_timeout=10):
                self._redis.setex(self._message_key(phone, message_id), TTL_SECONDS, "1")
                messages = self._get_records(phone)
                ttl = self._redis.ttl(key)
                if ttl == -1:
                    raise PrivacyError()
                if ttl > 0:
                    self._redis.setex(key, ttl, json.dumps(messages, ensure_ascii=False))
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
            logger.error("Configured Redis history is unavailable")
            return InMemoryHistory(
                channel=channel, config=config, knowledge=knowledge,
                shared_store_unavailable=True,
            )
    return InMemoryHistory(channel=channel, config=config, knowledge=knowledge)
