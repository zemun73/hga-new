"""
What makes the air worse? Read out of the recorder's history, no model.

The history is cut into quarter-hour windows. For each device or sign the change
of PM2.5 in windows with it is compared with windows without it, but only where
the rest is alike: somebody was about or not, and the air was about as dirty.
Without that a device blamed for dust may only be a sign that people are home.

Sudden rises are counted apart: when they come, and whether anything known was
starting. An unexplained source is said to be unexplained.

Nothing here acts, and a finding is a comparison, not a proof.
Standard library only.
"""

from __future__ import annotations

import bisect
import statistics
from dataclasses import dataclass, field
from typing import Any

WINDOW_S = 900.0
ACTIVE_S = 3 * 3600.0  # somebody was seen this recently: the home is in use
STALE_S = 6 * 3600.0  # a reading older than this is no reading
BANDS = (50.0, 150.0)  # clean / dusty / bad: dust settles faster when high
MIN_WINDOWS = 4  # with and without, in one comparable group
MIN_EPISODES = 3  # separate times it ran before a finding counts as firm
MIN_DAYS = 2
MIN_EFFECT = 3.0  # µg/m³ per quarter of an hour
SPIKE = 30.0  # a rise this big within a quarter of an hour
SPIKE_GAP_S = 1500.0  # two rises closer than this are one
SPIKE_FEW = 5
_ON_SHARE, _OFF_SHARE = 0.8, 0.2  # a device: nearly all of the window, or none
_SIGN_SHARE = 0.1  # a sign (somebody in the kitchen): a visit is enough
LIFT = 2.0  # this much more often before a rise than otherwise: a trace
_BAD = {"unknown", "unavailable", "none", ""}

History = list[tuple[float, str]]  # (epoch seconds, state), oldest first


@dataclass(slots=True)
class Finding:
    """What one device or sign does to the dust, with what it rests on."""

    name: str
    effect: float | None = None  # µg/m³ per quarter of an hour, on minus off
    error: float | None = None  # two standard errors
    with_n: int = 0
    without_n: int = 0
    episodes: int = 0
    days: int = 0
    verdict: str = "unknown"  # unknown | unclear | raises | lowers | none
    firm: bool = False

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dict."""
        return {
            "name": self.name,
            "effect": None if self.effect is None else round(self.effect, 1),
            "error": None if self.error is None else round(self.error, 1),
            "windows_with": self.with_n,
            "windows_without": self.without_n,
            "episodes": self.episodes,
            "days": self.days,
            "verdict": self.verdict,
            "firm": self.firm,
        }


@dataclass(slots=True)
class Spikes:
    """The sudden rises."""

    total: int = 0
    active: int = 0  # while somebody was about
    hours_active: float = 0.0
    hours_quiet: float = 0.0
    typical_gap_min: int | None = None
    typical_rise: int | None = None
    # What began just before a rise: how often, and how often chance would give.
    starting: dict[str, tuple[int, float]] = field(default_factory=dict)
    last: list[float] = field(default_factory=list)

    @property
    def traces(self) -> list[str]:
        """Return what begins before the rises much more often than otherwise."""
        return [
            name
            for name, (seen, chance) in self.starting.items()
            if seen >= MIN_EPISODES and seen >= self.total / 2 and seen >= LIFT * chance
        ]

    @property
    def unexplained(self) -> bool:
        """Return whether they follow people about and no known device."""
        return (
            self.total >= SPIKE_FEW
            and self.active >= 0.9 * self.total
            and self.hours_quiet >= self.hours_active / 2
            and not self.traces
        )

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dict."""
        return {
            "total": self.total,
            "while_active": self.active,
            "hours_active": round(self.hours_active, 1),
            "hours_quiet": round(self.hours_quiet, 1),
            "typical_gap_min": self.typical_gap_min,
            "typical_rise": self.typical_rise,
            "starting": {
                n: {"seen": seen, "by_chance": round(chance, 1)}
                for n, (seen, chance) in self.starting.items()
            },
            "traces": self.traces,
            "unexplained": self.unexplained,
        }


class Track:
    """The history of one entity, asked by time."""

    def __init__(
        self,
        rows: History,
        on: frozenset[str] | None = None,
        *,
        sign: bool = False,
    ) -> None:
        """Keep the rows; ``on`` are the states that count, ``sign``: a visit does."""
        self.on_share = _SIGN_SHARE if sign else _ON_SHARE
        self.off_share = 0.0 if sign else _OFF_SHARE
        self.rows = sorted(rows)
        self.times = [t for t, _ in self.rows]
        self.on = on or frozenset({"on"})

    def at(self, t: float) -> str | None:
        """Return the state at ``t``, or None before the first row."""
        i = bisect.bisect_right(self.times, t) - 1
        return self.rows[i][1] if i >= 0 else None

    def number(self, t: float) -> float | None:
        """Return the last number known at ``t`` (short outages are bridged)."""
        i = bisect.bisect_right(self.times, t) - 1
        while i >= 0 and t - self.times[i] <= STALE_S:
            state = self.rows[i][1]
            if state.lower() not in _BAD:
                try:
                    return float(state)
                except ValueError:
                    return None
            i -= 1
        return None

    def share(self, start: float, end: float) -> float | None:
        """Return the part of the span it ran; None when mostly not known."""
        running = known = 0.0
        i = max(bisect.bisect_right(self.times, start) - 1, 0)
        while i < len(self.rows) and self.times[i] < end:
            until = self.times[i + 1] if i + 1 < len(self.rows) else end
            span = min(until, end) - max(self.times[i], start)
            state = self.rows[i][1]
            if span > 0 and state.lower() not in _BAD:
                known += span
                running += span if state in self.on else 0.0
            i += 1
        return running / known if known >= (end - start) / 2 else None

    def last_on(self, t: float) -> float | None:
        """Return when it was last running at or before ``t``."""
        i = bisect.bisect_right(self.times, t) - 1
        if i < 0:
            return None
        if self.rows[i][1] in self.on:
            return t
        while i >= 0:
            if self.rows[i][1] in self.on:
                return self.times[i + 1]
            i -= 1
        return None

    def started(self, start: float, end: float) -> bool:
        """Return whether it began to run within the span."""
        i = bisect.bisect_right(self.times, start)
        while i < len(self.rows) and self.times[i] <= end:
            before = self.at(self.times[i] - 0.001)
            if self.rows[i][1] in self.on and before is not None:
                j = i - 1
                while j >= 0 and self.rows[j][1].lower() in _BAD:
                    j -= 1  # back from an outage is not a start
                if j >= 0 and self.rows[j][1] not in self.on:
                    return True
            i += 1
        return False


@dataclass(slots=True)
class _Window:
    start: float
    pm: float
    change: float
    active: bool
    shares: dict[str, float | None]


def _band(pm: float) -> int:
    return bisect.bisect_right(BANDS, pm)


def _is_active(people: list[Track], t: float) -> bool:
    return any(
        (seen := track.last_on(t)) is not None and t - seen <= ACTIVE_S
        for track in people
    )


def _windows(
    pm: Track,
    factors: dict[str, Track],
    people: list[Track],
    purifier: Track | None,
    span: tuple[float, float],
) -> list[_Window]:
    out: list[_Window] = []
    t = span[0] - span[0] % WINDOW_S + WINDOW_S
    while t + WINDOW_S <= span[1]:
        end = t + WINDOW_S
        a, b = pm.number(t), pm.number(end)
        # A purifier that is off does not refresh the dust sensor inside it.
        runs = 1.0 if purifier is None else purifier.share(t, end)
        if a is not None and b is not None and runs is not None and runs >= _ON_SHARE:
            out.append(
                _Window(
                    t,
                    a,
                    b - a,
                    _is_active(people, end),
                    {n: f.share(t, end) for n, f in factors.items()},
                )
            )
        t = end
    return out


def _judge(name: str, track: Track, windows: list[_Window]) -> Finding:
    found = Finding(name)
    cells: dict[tuple[bool, int], tuple[list[float], list[float]]] = {}
    last_on: float | None = None
    days: set[int] = set()
    for w in windows:
        share = w.shares.get(name)
        if share is None:
            continue
        on, off = cells.setdefault((w.active, _band(w.pm)), ([], []))
        if share >= track.on_share:
            on.append(w.change)
            if last_on is None or w.start - last_on > 2 * WINDOW_S:
                found.episodes += 1
            last_on = w.start
            days.add(int(w.start // 86400))
        elif share <= track.off_share:
            off.append(w.change)
    found.days = len(days)
    total = effect = variance = 0.0
    for on, off in cells.values():
        if len(on) < MIN_WINDOWS or len(off) < MIN_WINDOWS:
            continue
        weight = len(on) * len(off) / (len(on) + len(off))
        total += weight
        effect += weight * (statistics.fmean(on) - statistics.fmean(off))
        variance += weight**2 * (
            statistics.variance(on) / len(on) + statistics.variance(off) / len(off)
        )
        found.with_n += len(on)
        found.without_n += len(off)
    if not total:
        return found
    size = found.effect = effect / total
    doubt = found.error = 2 * variance**0.5 / total
    if abs(size) >= max(MIN_EFFECT, doubt):
        found.verdict = "raises" if size > 0 else "lowers"
    elif abs(size) + doubt <= 2 * MIN_EFFECT:
        found.verdict = "none"
    else:
        found.verdict = "unclear"  # the readings vary more than the difference
    found.firm = found.episodes >= MIN_EPISODES and found.days >= MIN_DAYS
    return found


def _spikes(windows: list[_Window], factors: dict[str, Track]) -> Spikes:
    out = Spikes()
    rises: list[float] = []
    # How often each began: at the rises, and otherwise.
    begun: dict[str, list[int]] = {n: [0, 0] for n in factors}
    others = 0
    for w in windows:
        hours = WINDOW_S / 3600
        if w.active:
            out.hours_active += hours
        else:
            out.hours_quiet += hours
        rise = w.change >= SPIKE and not (
            out.last and w.start - out.last[-1] < SPIKE_GAP_S
        )
        if rise or w.active:  # chance is judged among the hours alike
            for name, track in factors.items():
                if track.started(w.start - WINDOW_S, w.start + WINDOW_S):
                    begun[name][0 if rise else 1] += 1
        if not rise:
            others += w.active
            continue
        out.total += 1
        out.active += w.active
        out.last.append(w.start)
        rises.append(w.change)
    out.starting = {
        name: (seen, out.total * otherwise / others if others else 0.0)
        for name, (seen, otherwise) in begun.items()
        if seen
    }
    gaps = [
        (b - a) / 60
        for a, b in zip(out.last, out.last[1:], strict=False)
        if b - a <= ACTIVE_S
    ]
    if len(gaps) >= SPIKE_FEW:
        out.typical_gap_min = round(statistics.median(gaps))
    if rises:
        out.typical_rise = round(statistics.median(rises))
    return out


@dataclass(slots=True)
class Day:
    """How the air was in one span."""

    rises: int
    bad_hours: float


def summarize(pm: Track, start: float, end: float, bad: float = 50.0) -> Day | None:
    """Count the sudden rises and the hours of bad air; None with no readings."""
    windows = _windows(pm, {}, [], None, (start, end))
    if not windows:
        return None
    return Day(
        rises=_spikes(windows, {}).total,
        bad_hours=sum(w.pm >= bad for w in windows) * WINDOW_S / 3600,
    )


def learn(
    pm: Track,
    factors: dict[str, Track],
    people: list[Track],
    purifier: Track | None,
    span: tuple[float, float],
) -> tuple[list[Finding], Spikes]:
    """Return what each factor does to the dust, and the sudden rises."""
    windows = _windows(pm, factors, people, purifier, span)
    return [_judge(n, f, windows) for n, f in factors.items()], _spikes(
        windows, factors
    )


__all__ = ["Day", "Finding", "History", "Spikes", "Track", "learn", "summarize"]
