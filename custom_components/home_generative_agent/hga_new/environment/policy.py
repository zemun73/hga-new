"""
Air-quality policy: pure functions, no Home Assistant, fully testable.

Purifier speed from indoor PM2.5 (the house rules HGA already used):

- PM2.5 below 10 µg/m³ for at least 10 minutes -> off
- 10 to < 25 -> 33 %
- 25 to < 50 -> 66 %
- 50 and above -> 100 %

Going *down* a band needs the reading to be ``hysteresis`` below the band's
lower edge, so a value wobbling around 25 does not flip 33/66 every minute.
An unknown reading never leads to a change.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

# (lower edge µg/m³, purifier %), highest first
DEFAULT_BANDS: tuple[tuple[float, int], ...] = ((50.0, 100), (25.0, 66), (10.0, 33))
OFF_BELOW = 10.0
OFF_AFTER_S = 600.0
HYSTERESIS = 3.0
RISE_ALERT = 30.0  # µg/m³ within RISE_WINDOW_S
RISE_WINDOW_S = 600.0


@dataclass(frozen=True, slots=True)
class AirPolicy:
    """Thresholds; every value can be changed in one place."""

    bands: tuple[tuple[float, int], ...] = DEFAULT_BANDS
    off_below: float = OFF_BELOW
    off_after_s: float = OFF_AFTER_S
    hysteresis: float = HYSTERESIS
    humidity_min: float = 40.0
    humidity_max: float = 45.0
    temperature_min: float = 22.0
    temperature_max: float = 23.0
    outdoor_ventilation_max: float = 25.0
    humidity_target: float = 45.0
    humidity_hysteresis: float = 2.0
    temperature_target: float = 22.0
    temperature_hysteresis: float = 0.5
    cooling_above: float = 26.0


def band_speed(pm: float, policy: AirPolicy) -> int:
    """Return the purifier % for ``pm`` with no hysteresis (0 below bands)."""
    for edge, pct in policy.bands:
        if pm >= edge:
            return pct
    return 0


def target_speed(
    pm: float,
    current_pct: int | None,
    *,
    below_off_for_s: float,
    policy: AirPolicy,
) -> int:
    """
    Return the purifier % to aim for.

    ``current_pct`` is the purifier's speed now (``None`` or 0 when off).
    ``below_off_for_s`` is how long the reading has stayed below ``off_below``.
    """
    raw = band_speed(pm, policy)
    if raw == 0:
        if below_off_for_s >= policy.off_after_s:
            return 0
        # Below the lowest band, but not long enough: keep the lowest speed
        # if it is running, never turn it on just for this.
        lowest = policy.bands[-1][1]
        return lowest if current_pct else 0
    if current_pct and raw < current_pct:
        # Stepping down: only when clearly below the current band's edge.
        current_edge = next(
            (edge for edge, pct in policy.bands if pct == current_pct), None
        )
        if current_edge is not None and pm > current_edge - policy.hysteresis:
            return current_pct
    return raw


@dataclass(slots=True)
class PmHistory:
    """Readings of the last half hour, for the 'below for N s' and trend."""

    samples: deque[tuple[float, float]] = field(default_factory=deque)
    below_since: float | None = None

    def add(self, ts: float, pm: float, policy: AirPolicy) -> None:
        """Record a reading taken at monotonic time ``ts``."""
        self.samples.append((ts, pm))
        while self.samples and ts - self.samples[0][0] > 1800:  # noqa: PLR2004
            self.samples.popleft()
        if pm < policy.off_below:
            if self.below_since is None:
                self.below_since = ts
        else:
            self.below_since = None

    def below_for(self, now: float) -> float:
        """Seconds the reading has stayed below the off threshold."""
        return 0.0 if self.below_since is None else now - self.below_since

    def rise(self, now: float) -> float | None:
        """Change over the last RISE_WINDOW_S, or None with too little data."""
        window = [pm for ts, pm in self.samples if now - ts <= RISE_WINDOW_S]
        if len(window) < 2:  # noqa: PLR2004
            return None
        return window[-1] - min(window[:-1])


def category(pm: float) -> str:
    """Air-quality category key for indoor PM2.5 (WHO-style bands)."""
    if pm < 10:  # noqa: PLR2004
        return "good"
    if pm < 25:  # noqa: PLR2004
        return "fair"
    if pm < 50:  # noqa: PLR2004
        return "poor"
    if pm < 100:  # noqa: PLR2004
        return "very_poor"
    return "hazardous"


def humidifier_should_run(
    humidity: float | None,
    is_on: bool,  # noqa: FBT001
    policy: AirPolicy,
) -> bool | None:
    """
    Return True (run), False (stop) or None (no decision: unknown reading).

    On below ``humidity_min``; off from ``humidity_max + hysteresis``; in
    between the humidifier keeps doing what it does.
    """
    if humidity is None:
        return None
    if humidity < policy.humidity_min:
        return True
    if humidity >= policy.humidity_max + policy.humidity_hysteresis:
        return False
    return is_on


def climate_target(
    temperature: float | None, hvac_mode: str | None, policy: AirPolicy
) -> str | None:
    """
    Return the HVAC mode to aim for: ``heat``, ``cool``, ``off``, or None.

    None means no decision (unknown temperature or the current mode is
    already right). Heat below ``temperature_min - hysteresis``; stop heating
    above ``temperature_max + hysteresis``; cool only above
    ``cooling_above``; stop cooling below ``temperature_max``.
    """
    if temperature is None:
        return None
    t, p = temperature, policy
    mode = hvac_mode or "off"
    if t < p.temperature_min - p.temperature_hysteresis:
        want = "heat"
    elif t > p.cooling_above:
        want = "cool"
    elif (mode == "heat" and t > p.temperature_max + p.temperature_hysteresis) or (
        mode == "cool" and t < p.temperature_max
    ):
        want = "off"
    else:
        return None
    return None if want == mode else want
