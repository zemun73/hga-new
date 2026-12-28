"""The shared picture says what it knows, and the learner compares like with like."""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from homeassistant.util import dt as dt_util

from custom_components.home_generative_agent.hga_new.house_model import picture as pic
from custom_components.home_generative_agent.hga_new.house_model.causes import (
    Track,
    learn,
)
from custom_components.home_generative_agent.hga_new.house_model.model import (
    HouseModel,
)

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

Q = 900.0
DAY = 86400.0


def dust(changes: list[float], start: float = 20.0) -> Track:
    """Return a dust history that moves by ``changes`` each quarter of an hour."""
    rows, value = [(0.0, str(start))], start
    for i, change in enumerate(changes, 1):
        value = max(5.0, value + change)
        rows.append((i * Q, str(value)))
    return Track(rows)


def runs(spans: list[tuple[int, int]], n: int) -> list[tuple[float, str]]:
    """Return on/off rows; spans count quarters of an hour."""
    rows = [(0.0, "off")]
    for a, b in spans:
        rows += [(a * Q, "on"), (b * Q, "off")]
    return [r for r in rows if r[0] <= n * Q]


def test_a_device_that_raises_the_dust_is_found() -> None:
    n = 4 * 24 * 3
    spans = [(d * 96 + 20, d * 96 + 30) for d in range(3)]
    on = {q for a, b in spans for q in range(a, b)}
    changes = [6.0 if q in on else (-4.0 if q - 10 in on else 0.2) for q in range(n)]
    found, _ = learn(
        dust(changes), {"h": Track(runs(spans, n))}, [], None, (0.0, n * Q)
    )
    assert found[0].verdict == "raises"
    assert found[0].firm
    assert found[0].effect == pytest.approx(6, abs=3)


def test_a_device_that_only_runs_when_people_are_home_is_not_blamed() -> None:
    """The dust comes with the people; the lamp only comes with them as well."""
    n = 96 * 6
    home = [(d * 96, d * 96 + 48) for d in range(0, 6, 2)]
    lamp = [(a + 8, a + 28) for a, _ in home]
    at_home = {q for a, b in home for q in range(a, b)}
    changes = [(9.0 if q % 2 else -8.0) if q in at_home else 0.0 for q in range(n)]
    found, _ = learn(
        dust(changes, 30),
        {"lamp": Track(runs(lamp, n))},
        [Track(runs(home, n))],
        None,
        (0.0, n * Q),
    )
    assert found[0].verdict in ("none", "unclear")


def test_one_run_is_never_firm_and_no_contrast_is_unknown() -> None:
    n = 96
    changes = [5.0 if 20 <= q < 30 else 0.0 for q in range(n)]
    found, _ = learn(
        dust(changes),
        {"once": Track(runs([(20, 30)], n)), "always": Track([(0.0, "on")])},
        [],
        None,
        (0.0, n * Q),
    )
    assert not found[0].firm
    assert found[1].verdict == "unknown"


def test_rises_that_follow_people_and_no_device_are_unexplained() -> None:
    n = 96 * 2
    changes = [0.0 if q >= 60 else (45.0 if q % 6 == 5 else -9.0) for q in range(n)]
    people = Track([(0.0, "on"), (60 * Q, "off")])
    _, spikes = learn(
        dust(changes, 60), {"h": Track([(0.0, "off")])}, [people], None, (0.0, n * Q)
    )
    assert spikes.total >= 8
    assert spikes.active == spikes.total
    assert spikes.unexplained


def test_what_begins_before_each_rise_is_a_trace() -> None:
    n = 96 * 2
    starts = list(range(10, 90, 12))
    changes = [45.0 if q in starts else (-4.0 if q < 100 else 0.0) for q in range(n)]
    stove = Track(runs([(s, s + 2) for s in starts], n))
    people = Track([(0.0, "on"), (100 * Q, "off")])
    _, spikes = learn(dust(changes, 60), {"stove": stove}, [people], None, (0.0, n * Q))
    assert spikes.traces == ["stove"]
    assert not spikes.unexplained


def test_an_off_purifier_and_outages_teach_nothing() -> None:
    off = Track([(0.0, "off")])
    found, spikes = learn(
        dust([40.0] * 20), {"h": Track([(0.0, "on")])}, [], off, (0.0, 20 * Q)
    )
    assert found[0].effect is None
    assert spikes.total == 0
    back = Track([(0.0, "on"), (100.0, "unavailable"), (200.0, "on")])
    assert not back.started(50.0, 300.0)
    assert Track([(0.0, "unknown")]).share(0.0, 100.0) is None


def env(**kw: str | None) -> SimpleNamespace:
    base = dict.fromkeys(
        (
            "pm25",
            "outdoor_pm25",
            "temperature",
            "humidity",
            "purifier",
            "humidifier",
            "climate",
            "away",
        )
    )
    return SimpleNamespace(**{**base, **kw})


def at(hour: int) -> float:
    return datetime(
        2026, 12, 28, hour, tzinfo=dt_util.get_default_time_zone()
    ).timestamp()


async def test_the_picture_says_unknown_instead_of_guessing(
    hass: HomeAssistant,
) -> None:
    hass.states.async_set("sensor.pm", "unavailable")
    now = [at(14)]
    maker = pic.PictureMaker(hass, env(pm25="sensor.pm"), wall=lambda: now[0])
    out = maker.make()
    assert out.activity == pic.UNKNOWN
    assert out.pm25 is None
    assert "PM2.5" in out.unknown


async def test_the_picture_follows_the_day(hass: HomeAssistant) -> None:
    now = [at(20)]
    hass.states.async_set("input_boolean.away", "off")
    hass.states.async_set(pic.KITCHEN, "on")
    maker = pic.PictureMaker(hass, env(away="input_boolean.away"), wall=lambda: now[0])
    assert maker.make().activity == pic.KITCHEN_USE
    hass.states.async_set(pic.KITCHEN, "off")
    now[0] += 1200
    assert maker.make().activity == pic.QUIET
    hass.states.async_set(pic.TV, "on")
    assert maker.make().activity == pic.TV_ON
    hass.states.async_set(pic.TV, "off")
    now[0] = at(20) + 6 * 3600
    assert maker.make().activity == pic.SLEEP
    now[0] = at(20) + 20 * 3600
    assert maker.make().activity == pic.NOBODY
    hass.states.async_set("input_boolean.away", "on")
    assert maker.make().activity == pic.AWAY


async def test_the_model_learns_from_the_history_and_speaks(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    hass.states.async_set("sensor.pm", "20")
    hass.states.async_set("humidifier.h", "off")
    model = HouseModel(hass, env(pm25="sensor.pm", humidifier="humidifier.h"))
    end = dt_util.utcnow().timestamp()
    t0 = end - 3 * DAY
    spans = [(d * 96 + 20, d * 96 + 30) for d in range(3)]
    on = {q for a, b in spans for q in range(a, b)}
    pm = dust([6.0 if q in on else (-4.0 if q - 10 in on else 0.2) for q in range(288)])
    rows = {"sensor.pm": pm.rows, "humidifier.h": runs(spans, 288)}

    async def history(eid: str, _days: float) -> list[tuple[float, str]]:
        return [(t0 + t, s) for t, s in rows[eid]]

    monkeypatch.setattr(model, "_history", history)
    assert await model.async_learn()
    assert any("ovlaživač diže PM2.5" in line for line in model.lines())
    assert model.as_dict()["learned_at"]
