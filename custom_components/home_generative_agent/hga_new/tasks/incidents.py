"""
Incidents: something went wrong, said once, counted, closed when it is over.

An incident is keyed (``worker:2``, ``probe:environment``): a problem that
keeps happening is one open incident with a count, not a hundred. Critical
ones are announced through ``notify`` (a persistent notification that goes
through the gateway). Resolved incidents stay in the history; the error log
keeps the latest errors as they happened, bounded.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from ..gateway.audit import AuditLog  # noqa: TID252

SEVERITIES = ("info", "warning", "critical")
MAX_HISTORY = 200


@dataclass(slots=True)
class Incident:
    """One problem."""

    key: str
    title: str
    severity: str
    detail: str = ""
    count: int = 1
    opened: float = 0.0
    last_seen: float = 0.0
    resolved: float | None = None
    notified: bool = False

    @property
    def open(self) -> bool:
        """Return whether the incident is still open."""
        return self.resolved is None

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dict."""
        return asdict(self) | {"open": self.open}


@dataclass(slots=True)
class IncidentManager:
    """Opens, counts and closes incidents; keeps the error log."""

    audit: AuditLog
    notify: Callable[[Incident], Awaitable[None]] | None = None
    clock: Callable[[], float] = time.time
    incidents: dict[str, Incident] = field(default_factory=dict)
    history: deque[Incident] = field(default_factory=lambda: deque(maxlen=MAX_HISTORY))
    errors: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=100))

    def log_error(self, source: str, error: str) -> None:
        """Add one error to the bounded log (no incident)."""
        self.errors.append({"at": self.clock(), "source": source, "error": error[:300]})

    async def open(
        self, key: str, title: str, *, severity: str = "warning", detail: str = ""
    ) -> Incident:
        """Open an incident, or count another occurrence of an open one."""
        if severity not in SEVERITIES:
            severity = "warning"
        now = self.clock()
        inc = self.incidents.get(key)
        if inc is not None and inc.open:
            inc.count += 1
            inc.last_seen = now
            inc.detail = detail[:300] or inc.detail
            return inc
        inc = Incident(key, title, severity, detail[:300], 1, now, now)
        self.incidents[key] = inc
        self.log_error(key, f"{title}: {detail}")
        self.audit.record("incident_opened", key=key, title=title, severity=severity)
        if severity == "critical" and self.notify is not None:
            try:
                await self.notify(inc)
                inc.notified = True
            except Exception:  # noqa: BLE001
                self.log_error("incident.notify", f"could not announce {key}")
        return inc

    def resolve(self, key: str) -> bool:
        """Close an open incident; return whether there was one."""
        inc = self.incidents.get(key)
        if inc is None or not inc.open:
            return False
        inc.resolved = self.clock()
        self.history.append(inc)
        self.audit.record("incident_resolved", key=key)
        return True

    def open_incidents(self) -> list[Incident]:
        """Return the open incidents, worst first."""
        rank = {s: i for i, s in enumerate(reversed(SEVERITIES))}
        return sorted(
            (i for i in self.incidents.values() if i.open),
            key=lambda i: (rank[i.severity], i.opened),
        )

    def status(self) -> dict[str, Any]:
        """Return a summary for health and metrics."""
        open_ = self.open_incidents()
        return {
            "open": len(open_),
            "critical": sum(i.severity == "critical" for i in open_),
            "resolved_total": len(self.history),
            "incidents": [i.as_dict() for i in open_],
            "recent_errors": list(self.errors)[-10:],
        }
