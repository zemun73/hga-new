"""
Did it turn out well? Nano leads an area only while its choices do no harm.

Where Nano goes against the rule, the choice is judged later by what happened:
the air got clearly worse, or the user undid it by hand. Too many bad outcomes
among the last ones and the rules lead that area for some hours; then Nano gets
a new chance with a clean slate. Standard library only.
"""

from __future__ import annotations

from collections import deque
from typing import Any

WINDOW = 5  # the last outcomes that count
BAD_LIMIT = 3  # this many bad ones among them: the rules take over
PAUSE_S = 6 * 3600.0
JUDGE_AFTER_S = 1800.0
PM_RISE = 15.0  # µg/m³ more than at the choice...
PM_BAD = 35.0  # ...and above this: the air got worse


class OutcomeGuard:
    """Tallies and outcomes of Nano's choices in one area."""

    def __init__(self) -> None:
        """Start with a clean slate."""
        self.agree = 0
        self.differ = 0
        self.good = 0
        self.bad = 0
        self.pauses = 0
        self.paused_until = 0.0
        self._recent: deque[bool] = deque(maxlen=WINDOW)
        self._trials: dict[str, tuple[float, float | None]] = {}

    def paused(self, now: float) -> bool:
        """Return whether the rules lead because Nano did badly."""
        return now < self.paused_until

    def compare(self, *, same: bool) -> None:
        """Count one answer of Nano against what the rule would do."""
        if same:
            self.agree += 1
        else:
            self.differ += 1

    def start(self, device: str, now: float, pm: float | None = None) -> None:
        """Begin watching a choice that went against the rule."""
        self._trials.setdefault(device, (now, pm))

    def undone(self, device: str, now: float) -> bool:
        """Note that the user reversed the choice; return True if it paused Nano."""
        if self._trials.pop(device, None) is None:
            return False
        return self._judge(good=False, now=now)

    def forget(self) -> None:
        """Drop the choices being watched: something else changed the air."""
        self._trials.clear()

    def review(self, now: float, pm: float | None = None) -> bool:
        """Judge the choices that are old enough; return True if it paused Nano."""
        paused = False
        for device, (at, before) in list(self._trials.items()):
            if now - at < JUDGE_AFTER_S:
                continue
            if before is not None and pm is None:
                continue  # judged once the sensor is back
            del self._trials[device]
            worse = (
                before is not None
                and pm is not None
                and pm >= PM_BAD
                and pm - before >= PM_RISE
            )
            paused = self._judge(good=not worse, now=now) or paused
        return paused

    def _judge(self, *, good: bool, now: float) -> bool:
        if good:
            self.good += 1
        else:
            self.bad += 1
        self._recent.append(good)
        if self._recent.count(False) < BAD_LIMIT:
            return False
        self._recent.clear()
        self._trials.clear()
        self.pauses += 1
        self.paused_until = now + PAUSE_S
        return True

    def as_dict(self, now: float) -> dict[str, Any]:
        """Return a JSON-safe summary."""
        return {
            "agree": self.agree,
            "differ": self.differ,
            "good": self.good,
            "bad": self.bad,
            "pauses": self.pauses,
            "paused": self.paused(now),
        }


__all__ = ["OutcomeGuard"]
