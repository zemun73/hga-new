"""
Planner: what will probably be needed soon, prepared as advice.

It never changes anything. Each proposal says what it expects and when, which
readings it rests on, what it is missing (data, fresh sensors, ownership) and
what approval it would need before anyone could act on it. When the situation
changes, a proposal that no longer holds is retired and says why, so a plan is
never left standing on yesterday's trend. Acting stays with the environment
engine, the climate module and the Tool Gateway.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..devices import dev  # noqa: TID252

if TYPE_CHECKING:
    from collections.abc import Callable

    from .trends import TrendTracker

HEAT_BELOW = 22.0  # the indoor temperature the user wants to stay above
HEAT_HORIZON_H = 3.0
HEAT_MIN_FALL = 0.3  # degrees an hour: slower than this is not a trend
AIR_DANGEROUS = 100.0
AIR_HORIZON_H = 2.0
AIR_MIN_RISE = 20.0  # micrograms an hour
MAX_AGE_S = 1800.0
MIN_POINTS = 6


@dataclass(slots=True)
class PlanProposal:
    """One piece of advice about what is coming."""

    id: str
    kind: str
    summary: str
    eta_min: int | None
    basis: list[str] = field(default_factory=list)
    needs: list[str] = field(default_factory=list)  # approvals before anyone acts
    blocked_by: list[str] = field(default_factory=list)  # data/permission gaps
    state: str = "open"  # open | retired
    created: float = 0.0
    retired_reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        """Return the proposal as plain data."""
        return {
            "id": self.id,
            "kind": self.kind,
            "summary": self.summary,
            "eta_min": self.eta_min,
            "basis": self.basis,
            "needs": self.needs,
            "blocked_by": self.blocked_by,
            "state": self.state,
            "retired_reason": self.retired_reason,
        }


class Planner:
    """Turn trends into advance proposals."""

    def __init__(
        self,
        trends: TrendTracker,
        *,
        keys: dict[str, str],
        owns: Callable[[str], bool | None] = lambda _flag: None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """``keys`` maps ``indoor_temp`` / ``pm25`` to names in the tracker."""
        self._t = trends
        self._keys = keys
        self._owns = owns
        self._clock = clock
        self.proposals: dict[str, PlanProposal] = {}
        self.listeners: list[Callable[[PlanProposal], object]] = []
        self.stats = {"proposed": 0, "retired": 0}  # since restart

    # -- helpers -----------------------------------------------------------

    def _gaps(self, key: str, label: str) -> list[str]:
        out: list[str] = []
        age = self._t.age_s(key)
        if age is None:
            out.append(f"nema merenja: {label}")
        elif age > MAX_AGE_S:
            out.append(f"{label}: merenje staro {age / 60:.0f} min")
        if self._t.slope_per_hour(key, min_points=MIN_POINTS) is None:
            out.append(f"{label}: nema dovoljno merenja za trend")
        return out

    def _put(self, p: PlanProposal) -> None:
        old = self.proposals.get(p.id)
        if old is not None and old.state == "open":
            p.created = old.created
        else:
            p.created = self._clock()
            self.stats["proposed"] += 1
            for cb in self.listeners:
                cb(p)
        self.proposals[p.id] = p

    def _retire(self, pid: str, why: str) -> None:
        p = self.proposals.get(pid)
        if p is not None and p.state == "open":
            p.state = "retired"
            p.retired_reason = why
            self.stats["retired"] += 1

    # -- evaluation --------------------------------------------------------

    def evaluate(self) -> list[PlanProposal]:
        """Recompute every proposal from the current trends; return the open ones."""
        self._heating()
        self._air()
        return [p for p in self.proposals.values() if p.state == "open"]

    def _heating(self) -> None:
        key = self._keys.get("indoor_temp")
        if not key:
            return
        pid = "heating-soon"
        gaps = self._gaps(key, "unutrašnja temperatura")
        last = self._t.latest(key)
        slope = self._t.slope_per_hour(key, min_points=MIN_POINTS)
        if gaps or last is None or slope is None:
            self._retire(pid, "; ".join(gaps) or "nema podataka")
            return
        temp = last[1]
        if slope > -HEAT_MIN_FALL or temp <= HEAT_BELOW:
            self._retire(pid, "temperatura više ne pada prema pragu")
            return
        hours = (temp - HEAT_BELOW) / -slope
        if hours > HEAT_HORIZON_H:
            self._retire(pid, "prag je predaleko")
            return
        blocked: list[str] = []
        if self._owns(dev("input_boolean.hga_preuzima_klimu")) is not True:
            blocked.append("mozak ne upravlja klimom (samo savetuje)")
        self._put(
            PlanProposal(
                id=pid,
                kind="heating",
                summary=(
                    f"Temperatura {temp:.1f} °C pada {-slope:.1f} °C na sat; "
                    f"za oko {hours * 60:.0f} min biće ispod {HEAT_BELOW:.0f} °C."
                ),
                eta_min=round(hours * 60),
                basis=[f"nagib {slope:+.2f} °C/h", f"poslednje merenje {temp:.1f} °C"],
                needs=["odobrenje korisnika za promenu produkcione regulacije klime"],
                blocked_by=blocked,
            )
        )

    def _air(self) -> None:
        key = self._keys.get("pm25")
        if not key:
            return
        pid = "air-worsening"
        gaps = self._gaps(key, "PM2.5")
        last = self._t.latest(key)
        slope = self._t.slope_per_hour(key, min_points=MIN_POINTS)
        if gaps or last is None or slope is None:
            self._retire(pid, "; ".join(gaps) or "nema podataka")
            return
        pm = last[1]
        if slope < AIR_MIN_RISE or pm >= AIR_DANGEROUS:
            self._retire(pid, "vazduh više ne pogoršava prema pragu")
            return
        hours = (AIR_DANGEROUS - pm) / slope
        if hours > AIR_HORIZON_H:
            self._retire(pid, "prag je predaleko")
            return
        blocked: list[str] = []
        if self._owns(dev("input_boolean.hga_preuzima_preciscivac")) is not True:
            blocked.append("mozak ne upravlja prečišćivačem (samo savetuje)")
        self._put(
            PlanProposal(
                id=pid,
                kind="air",
                summary=(
                    f"PM2.5 {pm:.0f} raste {slope:.0f} na sat; za oko "
                    f"{hours * 60:.0f} min dostiže {AIR_DANGEROUS:.0f}."
                ),
                eta_min=round(hours * 60),
                basis=[f"nagib {slope:+.0f} µg/m³ na sat", f"poslednje {pm:.0f}"],
                needs=[
                    "prečišćivač na veću brzinu pre praga (vlasništvo ili odobrenje)"
                ],
                blocked_by=blocked,
            )
        )

    def status(self) -> dict[str, Any]:
        """Return the proposals and how much data there is."""
        return {
            "proposals": [p.as_dict() for p in self.proposals.values()],
            "samples": {k: self._t.count(k) for k in self._t.names()},
        }
