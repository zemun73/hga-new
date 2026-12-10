"""Short history of numeric readings and the slope of each, no model."""

from __future__ import annotations

import time
from collections import deque
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable


class TrendTracker:
    """Keep the last readings of named values and say how fast they change."""

    def __init__(
        self,
        *,
        window_s: float = 7200.0,
        max_points: int = 240,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """Bound the history by age and by count."""
        self.window_s = window_s
        self.max_points = max_points
        self._clock = clock
        self._series: dict[str, deque[tuple[float, float]]] = {}

    def add(self, key: str, value: float, ts: float | None = None) -> None:
        """Record one reading (a repeated timestamp is ignored)."""
        now = self._clock() if ts is None else ts
        series = self._series.setdefault(key, deque(maxlen=self.max_points))
        if series and series[-1][0] >= now:
            return
        series.append((now, float(value)))
        while series and now - series[0][0] > self.window_s:
            series.popleft()

    def count(self, key: str) -> int:
        """Return how many readings are kept for ``key``."""
        return len(self._series.get(key, ()))

    def latest(self, key: str) -> tuple[float, float] | None:
        """Return ``(timestamp, value)`` of the newest reading."""
        series = self._series.get(key)
        return series[-1] if series else None

    def age_s(self, key: str) -> float | None:
        """Return how old the newest reading is."""
        last = self.latest(key)
        return None if last is None else self._clock() - last[0]

    def slope_per_hour(
        self, key: str, *, min_points: int = 6, min_span_s: float = 900.0
    ) -> float | None:
        """
        Return the least-squares slope per hour, or ``None`` if it is not known.

        Not enough readings, or readings that cover too short a time, are
        "not known", never a guess.
        """
        series = self._series.get(key)
        if not series or len(series) < min_points:
            return None
        if series[-1][0] - series[0][0] < min_span_s:
            return None
        n = len(series)
        mean_t = sum(t for t, _ in series) / n
        mean_v = sum(v for _, v in series) / n
        den = sum((t - mean_t) ** 2 for t, _ in series)
        if den == 0:
            return None
        num = sum((t - mean_t) * (v - mean_v) for t, v in series)
        return num / den * 3600.0

    def names(self) -> list[str]:
        """Return the names that have readings."""
        return sorted(self._series)
