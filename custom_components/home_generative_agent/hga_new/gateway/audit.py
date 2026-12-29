"""Audit trail for every gateway decision, with secrets redacted."""

from __future__ import annotations

import logging
import re
from collections import deque
from typing import TYPE_CHECKING, Any

from homeassistant.helpers.storage import Store

from ..types import utcnow  # noqa: TID252

_LOGGER = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.core import HomeAssistant

STORAGE_KEY = "home_generative_agent.hga_new_audit"
STORAGE_VERSION = 1
_SECRET_KEY = re.compile(
    r"(api[_-]?key|token|password|passwd|passcode|secret|authorization|credential)",
    re.IGNORECASE,
)
# Whole words in a key that mean "a code that unlocks something": ``code``,
# ``alarm_code``, ``pin``, ``user_pin``, ``otp``. Keys that merely end in these
# (``zipcode``, ``alarmcode``) count too; over-hiding a status code is cheap,
# leaking an alarm code is not.
_SECRET_WORDS = frozenset(
    {"code", "pin", "pass", "pwd", "otp", "cvv", "kod", "sifra", "\u0161ifra"}
)
_SECRET_SUFFIXES = ("code", "pin", "passcode")
_KEY_SPLIT = re.compile(r"[^0-9a-z\u0161\u0111\u010d\u0107\u017e]+")
_BEARER = re.compile(r"(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{8,}")
# "pin 1234", "PIN je 1234", "password: 1234" (the word alone is enough) ...
_TEXT_STRONG = re.compile(
    r"(?P<lead>\b(?:pin|passcode|password|lozinka|\u0161ifra|sifra)\b"
    r"[\"']?\s*(?:is\b|je\b|[:=-])?\s*[\"']?)(?P<val>\d{3,10})\b",
    re.IGNORECASE,
)
# ... but "code 404" or "Error code: 429" is a status, not a secret: a bare
# ``code`` needs a separator and at least four digits (alarm codes are 4+).
_TEXT_WEAK = re.compile(
    r"(?P<lead>\b(?:code|kod)\b[\"']?\s*(?:is\b|je\b|[:=])\s*[\"']?)"
    r"(?P<val>\d{4,10})\b",
    re.IGNORECASE,
)
REDACTED = "**redacted**"


def _secret_key(key: str) -> bool:
    lower = key.lower()
    if _SECRET_KEY.search(lower):
        return True
    return bool(
        set(_KEY_SPLIT.split(lower)) & _SECRET_WORDS or lower.endswith(_SECRET_SUFFIXES)
    )


def redact_text(text: str) -> str:
    """Hide bearer tokens and PIN / code digits that a sentence gives away."""
    text = _BEARER.sub(r"\1 " + REDACTED, text)
    text = _TEXT_STRONG.sub(lambda m: m["lead"] + REDACTED, text)
    return _TEXT_WEAK.sub(lambda m: m["lead"] + REDACTED, text)


def redact(value: Any) -> Any:
    """Return ``value`` with secret-looking keys, codes and bearer tokens hidden."""
    if isinstance(value, dict):
        return {
            k: (REDACTED if _secret_key(str(k)) else redact(v))
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact(v) for v in value]
    if isinstance(value, str):
        return redact_text(value)
    return value


SAVE_DELAY_S = 30  # the whole log is written each time: not after every record


class AuditLog:
    """Keep the latest records in memory and persist them in HA storage."""

    def __init__(self, hass: HomeAssistant | None, max_records: int = 3000) -> None:
        """``hass=None`` keeps records in memory only (tests, dry use)."""
        self._records: deque[dict[str, Any]] = deque(maxlen=max_records)
        self.listeners: list[Callable[[dict[str, Any]], None]] = []
        self._save_waiting = False
        self._store: Store | None = (
            Store(hass, STORAGE_VERSION, STORAGE_KEY) if hass is not None else None
        )

    async def async_load(self) -> None:
        """Load persisted records."""
        if self._store is None:
            return
        data = await self._store.async_load()
        if isinstance(data, dict):
            for rec in data.get("records", []):
                self._records.append(rec)

    def record(self, event: str, **fields: Any) -> dict[str, Any]:
        """Add one record (redacted) and schedule a save."""
        rec = {"ts": utcnow().isoformat(), "event": event, **redact(fields)}
        self._records.append(rec)
        if self._store is not None:
            self._save_soon()
        for listener in list(self.listeners):
            try:
                listener(rec)
            except Exception:
                _LOGGER.debug("audit listener failed", exc_info=True)
        return rec

    def _save_soon(self) -> None:
        """
        Write once within the delay.

        Asking again while a write is waiting would put it off, and with a
        record every few seconds the log would only be written at the stop.
        """
        if self._store is None or self._save_waiting:
            return
        self._save_waiting = True
        self._store.async_delay_save(self._to_save, SAVE_DELAY_S)

    def _to_save(self) -> dict[str, Any]:
        self._save_waiting = False
        return {"records": list(self._records)}

    def count(self, event: str, *, kind: str) -> None:
        """Add to this hour's record of a routine event instead of a new one."""
        hour = utcnow().isoformat()[:13]
        for rec in reversed(self._records):
            if rec["ts"][:13] != hour:
                break
            if rec["event"] == event and rec.get("kind") == kind:
                rec["count"] = int(rec.get("count") or 1) + 1
                return
        self.record(event, kind=kind, count=1)

    def records(
        self, *, task_id: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        """Return the newest records, optionally for one task."""
        rows = [
            r for r in self._records if task_id is None or r.get("task_id") == task_id
        ]
        return rows[-limit:]
