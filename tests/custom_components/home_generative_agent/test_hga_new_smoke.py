"""Smoke starts the purifier early, and the window is suggested sparingly."""

from __future__ import annotations

from typing import TYPE_CHECKING

from custom_components.home_generative_agent.hga_new.environment.policy import (
    AirPolicy,
)
from custom_components.home_generative_agent.hga_new.environment.smoke import (
    SmokeWatch,
)
from custom_components.home_generative_agent.hga_new.house_model.causes import (
    Track,
    summarize,
)

from .test_hga_new_environment import Clock, house, make

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

__all__ = ["house"]
P = AirPolicy()


def test_one_smoke_is_one_event() -> None:
    w = SmokeWatch()
    assert not w.feed(0, 12, P)
    assert not w.feed(60, 20, P)
    assert w.feed(120, 40, P)
    assert not w.feed(180, 80, P)
    assert w.boosting(180, P)
    assert not w.boosting(120 + P.smoke_boost_s, P)
    assert not w.feed(4000, 80, P)  # an old low reading does not count
    assert w.feed(4060, 110, P)


def test_airing_opens_once_and_closes() -> None:
    w = SmokeWatch()
    w.feed(0, 100, P)
    w.feed(60, 200, P)
    assert w.airing(60, 200, 150, P, quiet=False) is None  # no better outside
    assert w.airing(60, 200, 60, P, quiet=True) is None
    say = w.airing(60, 200, 60, P, quiet=False)
    assert say
    assert say.open
    assert w.airing(120, 190, 60, P, quiet=False) is None
    done = w.airing(660, 120, 60, P, quiet=False)
    assert done
    assert not done.open
    w.feed(3000, 100, P)
    w.feed(3060, 200, P)
    assert w.airing(3060, 200, 60, P, quiet=False) is None  # told lately


def test_a_day_is_counted() -> None:
    q = 900.0
    rows = [(i * q, "100" if i % 8 == 4 else "20") for i in range(97)]
    day = summarize(Track(rows), 0.0, 96 * q)
    assert day is not None
    assert day.rises == 12
    assert day.bad_hours == 3
    assert summarize(Track([]), 0.0, 96 * q) is None


async def test_smoke_runs_the_purifier_hard_before_the_air_is_bad(
    hass: HomeAssistant, house
) -> None:
    clock = Clock()
    hass.states.async_set("input_boolean.owner", "on")
    hass.states.async_set("sensor.pm25", "12")
    engine, _ = make(hass, clock)
    assert (await engine.async_evaluate()).purifier_target == 33
    clock.t += 180
    hass.states.async_set("sensor.pm25", "38")
    d = await engine.async_evaluate()
    assert d.purifier_target == 75  # the band alone says 50
    assert "smoke_purifier_boost" in d.advice
    assert house


async def test_smoke_at_night_stays_quiet(hass: HomeAssistant, house) -> None:
    clock = Clock()
    hass.states.async_set("input_boolean.owner", "on")
    hass.states.async_set("sensor.pm25", "12")
    engine, _ = make(hass, clock, hour=2)
    await engine.async_evaluate()
    clock.t += 180
    hass.states.async_set("sensor.pm25", "200")
    d = await engine.async_evaluate()
    assert d.purifier_target == P.night_max_pct
    assert not any(c.data.get("notification_id") == "hga_new_airing" for c in house)


async def test_extreme_air_is_told_within_minutes(hass: HomeAssistant, house) -> None:
    clock = Clock()
    hass.states.async_set("sensor.pm25", "650")
    engine, _ = make(hass, clock)

    def told() -> int:
        return sum(
            c.data.get("notification_id") == "hga_new_pm25_extreme" for c in house
        )

    await engine.async_evaluate()
    clock.t += 60
    await engine.async_evaluate()
    assert told() == 0
    clock.t += 60
    await engine.async_evaluate()
    assert told() == 1
    clock.t += 600
    await engine.async_evaluate()
    assert told() == 1
