"""The planner looks ahead from trends and only ever advises."""

# ruff: noqa: S101, D101, FBT001, FBT002
from __future__ import annotations

from custom_components.home_generative_agent.hga_new.planning import (
    Planner,
    TrendTracker,
)

H = 3600.0


class Clock:
    def __init__(self) -> None:
        self.t = 1_000_000.0

    def __call__(self) -> float:
        return self.t


def feed(tr: TrendTracker, clock: Clock, key: str, start: float, per_hour: float):
    for i in range(13):  # an hour of readings, every 5 minutes
        tr.add(key, start + per_hour * i / 12, ts=clock.t - (12 - i) * 300)


def make(clock: Clock, owner: bool | None = True):
    tr = TrendTracker(clock=clock)
    pl = Planner(
        tr,
        keys={"indoor_temp": "t", "pm25": "pm"},
        owns=lambda _f: owner,
        clock=clock,
    )
    return tr, pl


def test_slope_needs_enough_readings_and_time() -> None:
    clock = Clock()
    tr = TrendTracker(clock=clock)
    tr.add("x", 1.0, ts=clock.t - 60)
    tr.add("x", 2.0, ts=clock.t)
    assert tr.slope_per_hour("x") is None  # two points are not a trend
    feed(tr, clock, "y", 20.0, 2.0)
    assert round(tr.slope_per_hour("y"), 2) == 2.0


def test_a_falling_temperature_makes_a_heating_proposal_that_only_advises() -> None:
    clock = Clock()
    tr, pl = make(clock)
    feed(tr, clock, "t", 23.5, -1.0)  # 22.5 now, falling 1 degree an hour
    seen: list[str] = []
    pl.listeners.append(lambda p: seen.append(p.id))
    [p] = pl.evaluate()
    assert p.kind == "heating"
    assert 25 <= p.eta_min <= 35
    assert "odobrenje" in p.needs[0]
    assert p.blocked_by == []
    assert seen == ["heating-soon"]
    pl.evaluate()
    assert seen == ["heating-soon"]  # announced once, not at every evaluation


def test_no_ownership_is_said_not_hidden() -> None:
    clock = Clock()
    tr, pl = make(clock, owner=False)
    feed(tr, clock, "t", 23.5, -1.0)
    [p] = pl.evaluate()
    assert any("samo savetuje" in b for b in p.blocked_by)


def test_missing_or_old_data_makes_no_plan() -> None:
    clock = Clock()
    tr, pl = make(clock)
    assert pl.evaluate() == []
    feed(tr, clock, "t", 23.5, -1.0)
    clock.t += 2 * H  # the readings are two hours old
    assert pl.evaluate() == []


def test_a_proposal_is_retired_when_the_trend_turns() -> None:
    clock = Clock()
    tr, pl = make(clock)
    feed(tr, clock, "t", 23.5, -1.0)
    assert len(pl.evaluate()) == 1
    clock.t += 3 * H  # the old readings left the window
    feed(tr, clock, "t", 22.0, 0.5)  # now it is warming up
    assert pl.evaluate() == []
    assert pl.proposals["heating-soon"].state == "retired"
    assert "više ne pada" in pl.proposals["heating-soon"].retired_reason


def test_rising_pm25_is_predicted_before_it_is_dangerous() -> None:
    clock = Clock()
    tr, pl = make(clock)
    feed(tr, clock, "pm", 30.0, 40.0)  # 70 now, +40 an hour
    [p] = pl.evaluate()
    assert p.kind == "air"
    assert 40 <= p.eta_min <= 50
