"""Audit trail for every gateway decision, with secrets redacted."""

from __future__ import annotations

import re
from collections import deque
from typing import TYPE_CHECKING, Any

from homeassistant.helpers.storage import Store

from ..types import utcnow  # noqa: TID252

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

STORAGE_KEY = "home_generative_agent.hga_new_audit"
STORAGE_VERSION = 1
_SECRET_KEY = re.compile(
    r"(api[_-]?key|token|password|passwd|secret|authorization)", re.IGNORECASE
)
_BEARER = re.compile(r"(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{8,}")
REDACTED = "**redacted**"


def redact(value: Any) -> Any:
    """Return ``value`` with secret-looking keys and bearer tokens replaced."""
    if isinstance(value, dict):
        return {
            k: (REDACTED if _SECRET_KEY.search(str(k)) else redact(v))
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact(v) for v in value]
    if isinstance(value, str):
        return _BEARER.sub(r"\1 " + REDACTED, value)
    return value


class AuditLog:
    """Keep the latest records in memory and persist them in HA storage."""

    def __init__(self, hass: HomeAssistant | None, max_records: int = 2000) -> None:
        """``hass=None`` keeps records in memory only (tests, dry use)."""
        self._records: deque[dict[str, Any]] = deque(maxlen=max_records)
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
            self._store.async_delay_save(lambda: {"records": list(self._records)}, 10)
        return rec

    def records(
        self, *, task_id: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        """Return the newest records, optionally for one task."""
        rows = [
            r for r in self._records if task_id is None or r.get("task_id") == task_id
        ]
        return rows[-limit:]
