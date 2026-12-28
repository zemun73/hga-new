"""
Smoke in the room: a sudden rise of the dust while somebody is at home.

A pure state machine, no Home Assistant. It says when to run the purifier hard
before the reading is high, and when a short airing helps: only while the air
outside is clearly cleaner, not at night, and not for every rise.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .policy import AirPolicy

_REARM_S = 1500.0  # the same smoke is one event
_AIR_S = 600.0  # an airing this long is enough
_AIR_MIN_S = 300.0


@dataclass(slots=True)
class Airing:
    """One suggestion about the window."""

    open: bool
    pm: float
    outdoor: float


class SmokeWatch:
    """Notices smoke in the readings and remembers what it suggested."""

    def __init__(self) -> None:
        """Start with no readings."""
        self._samples: deque[tuple[float, float]] = deque()
        self.last_at: float | None = None
        self._told_at: float | None = None
        self._airing_since: float | None = None

    def feed(self, now: float, pm: float, policy: AirPolicy) -> bool:
        """Take one reading; return True when smoke has just begun."""
        self._samples.append((now, pm))
        while self._samples and now - self._samples[0][0] > policy.smoke_window_s:
            self._samples.popleft()
        rise = pm - min(v for _, v in self._samples)
        if rise < policy.smoke_rise or (
            self.last_at is not None and now - self.last_at < _REARM_S
        ):
            return False
        self.last_at = now
        return True

    def boosting(self, now: float, policy: AirPolicy) -> bool:
        """Return whether the purifier should run hard because of smoke."""
        return self.last_at is not None and now - self.last_at < policy.smoke_boost_s

    def airing(
        self,
        now: float,
        pm: float,
        outdoor: float | None,
        policy: AirPolicy,
        *,
        quiet: bool,
    ) -> Airing | None:
        """Return a suggestion to open or close the window, or None."""
        if self._airing_since is not None:
            open_for = now - self._airing_since
            clean = outdoor is not None and pm <= max(1.2 * outdoor, 35.0)
            if open_for < _AIR_S and not (clean and open_for >= _AIR_MIN_S):
                return None
            self._airing_since = None
            return Airing(open=False, pm=pm, outdoor=outdoor or 0.0)
        if (
            quiet
            or outdoor is None
            or not self.boosting(now, policy)
            or pm < policy.airing_above
            or outdoor > pm / 2
            or (
                self._told_at is not None
                and now - self._told_at < policy.airing_repeat_s
            )
        ):
            return None
        self._told_at = self._airing_since = now
        return Airing(open=True, pm=pm, outdoor=outdoor)


__all__ = ["Airing", "SmokeWatch"]
