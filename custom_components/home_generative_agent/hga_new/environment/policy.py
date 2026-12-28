"""
House rules for air and climate: pure functions, no Home Assistant.

Reference values come from the automations the central brain replaced
(read from the user's Home Assistant on 2026-12-09):

- "Prečišćavanje vazduha": PM2.5 < 10 off, 10-25 -> 33 %, 25-50 -> 50 %,
  >= 50 -> 75 %, preset Manual. When the purifier is off, it runs at 33 %
  every 30 minutes to get a fresh reading (its PM sensor is inside it).
  Paused while away.
- "Ovlaživač prostora": humidity >= 45 % off; < 30 Level4, 30-34 Level3,
  34-38 Level2, 38-42 Level1; 42-45 unchanged. Paused while away.
- "Klima zima - automatsko grejanje": heat when indoor is below a threshold
  that depends on outdoor temperature (outdoor > 8 -> 22, > 0 -> 22.5,
  > -5 -> 23, else 23.5 °C); stop at indoor >= 24 °C; while away hold
  20 °C. Needs both temperatures.
- "Upozorenje - PM2.5 iznad 35": notify above 35 µg/m³.

``heat_setpoint`` (24 °C) is the setpoint the air conditioner held when the
automation was retired (its "on" scene no longer exists).

Every value is a field of ``AirPolicy``; the ``hga_rules`` action changes
them and HGA NEW remembers the change across restarts.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any

RULES_SOURCE = "automatizacije korisnika, 2026-12-09"


@dataclass(frozen=True, slots=True)
class AirPolicy:
    """All thresholds in one place."""

    # Purifier
    bands: tuple[tuple[float, int], ...] = ((50.0, 75), (25.0, 50), (10.0, 33))
    off_below: float = 10.0
    off_after_s: float = 0.0
    hysteresis: float = 2.0
    probe_interval_s: float = 1800.0
    probe_wait_s: float = 90.0
    # Quiet night, asked by the user: from ``night_from`` to ``night_to`` (local
    # hours) never above ``night_max_pct``, however dirty the air is. 50 runs a
    # three-level purifier on its middle level.
    night_from: int = 22
    night_to: int = 7
    night_max_pct: int = 50
    pm_alert_above: float = 35.0
    pm_alert_rearm_below: float = 30.0
    # Air this bad for longer than one smoke takes to clear goes to the phone...
    pm_danger_above: float = 150.0
    pm_danger_after_s: float = 10800.0
    pm_danger_repeat_s: float = 43200.0
    pm_danger_over_below: float = 100.0  # ...and it is over under this
    # ...and air this bad at once: that is no cigarette.
    pm_extreme_above: float = 500.0
    pm_extreme_after_s: float = 120.0
    # Smoke: a rise this big within the window; the purifier then runs hard.
    smoke_rise: float = 25.0
    smoke_window_s: float = 600.0
    smoke_boost_s: float = 2700.0
    # Suggest a short airing above this, at most this often.
    airing_above: float = 100.0
    airing_repeat_s: float = 10800.0
    # Humidifier. An ultrasonic one turns the minerals of tap water into dust:
    # it stops when the air is this bad and waits until the air is clean again.
    humidifier_pm_stop: float = 75.0
    humidifier_pm_resume: float = 35.0
    humidity_off_at: float = 45.0
    humidity_levels: tuple[tuple[float, str], ...] = (
        (30.0, "Level4"),
        (34.0, "Level3"),
        (38.0, "Level2"),
        (42.0, "Level1"),
    )
    # Climate (winter heating)
    heat_thresholds: tuple[tuple[float, float], ...] = (
        (8.0, 22.0),
        (0.0, 22.5),
        (-5.0, 23.0),
    )
    heat_threshold_coldest: float = 23.5
    heat_off_at: float = 24.0
    heat_setpoint: float = 24.0
    away_temperature: float = 20.0
    # The AC is driven by an IR remote with no feedback: the room sensor is
    # the only proof. No rise within this window after "heat" -> send again.
    # Fan speed while heating (the user's script allowed only medium, high, auto)
    # The user's regulation says heating runs on fan AUTO (high only for BOOST),
    # so the gap logic is off by default: lower these two to switch it on.
    fan_high_gap: float = 99.0  # this far below the setpoint: high
    fan_medium_gap: float = 99.0  # this far below the setpoint: medium
    fan_margin: float = 0.4  # hysteresis so the speed does not flip-flop
    fan_min_interval_s: float = 600.0
    heat_effect_window_s: float = 2700.0
    heat_effect_min_rise: float = 0.3
    # Advice only
    outdoor_ventilation_max: float = 25.0

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dict (tuples become lists)."""
        return asdict(self)

    def with_values(self, values: dict[str, Any]) -> AirPolicy:
        """Return a copy with ``values`` applied; unknown keys are refused."""
        known = {f.name for f in fields(self)}
        clean: dict[str, Any] = {}
        for key, value in values.items():
            if key not in known:
                msg = f"unknown rule {key!r}"
                raise ValueError(msg)
            current = getattr(self, key)
            if isinstance(current, tuple):
                if not isinstance(value, (list, tuple)) or not value:
                    msg = f"rule {key!r} needs a non-empty list of pairs"
                    raise ValueError(msg)
                first = current[0]
                clean[key] = tuple(
                    (float(a), type(first[1])(b))
                    for a, b in value  # type: ignore[misc]
                )
            elif isinstance(current, bool):
                clean[key] = bool(value)
            elif isinstance(current, int):
                clean[key] = int(value)
            else:
                clean[key] = float(value)
        return replace(self, **clean)


# -- purifier ------------------------------------------------------------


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
    Return the purifier % to aim for (0 = off).

    Going *down* a band needs the reading to be ``hysteresis`` below the
    current band's lower edge, so a value wobbling at an edge does not flip
    the speed every minute.
    """
    raw = band_speed(pm, policy)
    if raw == 0:
        if below_off_for_s >= policy.off_after_s:
            return 0
        lowest = policy.bands[-1][1]
        return lowest if current_pct else 0
    if current_pct and raw < current_pct:
        current_edge = next(
            (edge for edge, pct in policy.bands if pct == current_pct), None
        )
        if current_edge is not None and pm > current_edge - policy.hysteresis:
            return current_pct
    return raw


def night_cap(pct: int, hour: int, policy: AirPolicy) -> int:
    """Return ``pct``, limited to the quiet speed during the night hours."""
    start, end = policy.night_from, policy.night_to
    if start == end:  # no night
        return pct
    night = start <= hour < end if start < end else hour >= start or hour < end
    return min(pct, policy.night_max_pct) if night else pct


# -- humidifier ----------------------------------------------------------


def humidifier_plan(
    humidity: float | None,
    is_on: bool,  # noqa: FBT001
    policy: AirPolicy,
) -> tuple[bool | None, str | None]:
    """
    Return (run, fan level).

    ``run`` is None when the reading is unknown; ``level`` is None when the
    level should not change.
    """
    if humidity is None:
        return None, None
    if humidity >= policy.humidity_off_at:
        return False, None
    for edge, level in policy.humidity_levels:
        if humidity < edge:
            return True, level
    return is_on, None  # between the last level edge and the off point


def humidifier_air_blocked(
    pm: float | None,
    blocked: bool,  # noqa: FBT001
    policy: AirPolicy,
) -> bool:
    """Return whether dust keeps the humidifier off (unknown: no change)."""
    if pm is None:
        return blocked
    if blocked:
        return pm >= policy.humidifier_pm_resume
    return pm >= policy.humidifier_pm_stop


# -- climate -------------------------------------------------------------


def heat_threshold(outdoor: float, policy: AirPolicy) -> float:
    """Indoor temperature below which heating starts, for ``outdoor``."""
    for above, threshold in policy.heat_thresholds:
        if outdoor > above:
            return threshold
    return policy.heat_threshold_coldest


def climate_plan(
    indoor: float | None,
    outdoor: float | None,
    *,
    heating: bool,
    away: bool,
    policy: AirPolicy,
) -> str | None:
    """
    Return ``heat``, ``off``, ``away`` (hold ``away_temperature``) or None.

    Like the automation it replaces, it needs both temperatures.
    """
    if indoor is None or outdoor is None:
        return None
    if away:
        return "away"
    if heating and indoor >= policy.heat_off_at:
        return "off"
    if not heating and indoor < heat_threshold(outdoor, policy):
        return "heat"
    return None


FAN_MODES = ("medium", "high", "auto")  # the only speeds the brain may choose


def fan_plan(
    indoor: float | None,
    setpoint: float,
    current: str | None,
    *,
    away: bool,
    policy: AirPolicy,
) -> str | None:
    """
    Return the fan speed to ask for while heating, or None to leave it.

    Cold room: fast; close to the setpoint: quiet (auto). The boundaries move
    by ``fan_margin`` toward the current speed, so it does not flip-flop.
    """
    if indoor is None:
        return None
    if away:
        want = "auto"
    else:
        gap = setpoint - indoor
        m = policy.fan_margin
        high = policy.fan_high_gap - (m if current == "high" else 0.0)
        medium = policy.fan_medium_gap - (m if current in ("high", "medium") else 0.0)
        if gap >= high:
            want = "high"
        elif gap >= medium:
            want = "medium"
        else:
            want = "auto"
    return None if want == current else want


# -- history -------------------------------------------------------------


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

    def rise(self, now: float, window_s: float = 600.0) -> float | None:
        """Change over the last ``window_s``, or None with too little data."""
        window = [pm for ts, pm in self.samples if now - ts <= window_s]
        if len(window) < 2:  # noqa: PLR2004
            return None
        return window[-1] - min(window[:-1])


def category(pm: float) -> str:
    """Air-quality category key for indoor PM2.5."""
    if pm < 10:  # noqa: PLR2004
        return "good"
    if pm < 25:  # noqa: PLR2004
        return "fair"
    if pm < 50:  # noqa: PLR2004
        return "poor"
    if pm < 100:  # noqa: PLR2004
        return "very_poor"
    return "hazardous"


AIR_LABEL_SR = {
    "good": "dobar",
    "fair": "umeren",
    "poor": "loš",
    "very_poor": "veoma loš",
    "hazardous": "opasan",
}


def air_label_sr(key: str | None) -> str:
    """Serbian word for an air-quality category key."""
    return AIR_LABEL_SR.get(key or "", "nepoznat")
