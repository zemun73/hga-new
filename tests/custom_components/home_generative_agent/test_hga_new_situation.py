"""A sentence about you becomes a conclusion; nothing is ever switched."""

# ruff: noqa: S101
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from custom_components.home_generative_agent.hga_new.situation import (
    SituationAgent,
    classify,
)


def make(env: Any = None, lights: Any = None, on: tuple[str, ...] = ()) -> Any:
    states = [
        SimpleNamespace(state="on", attributes={"friendly_name": n}, entity_id=n)
        for n in on
    ]
    hass = SimpleNamespace(
        states=SimpleNamespace(async_all=lambda _domain: states, get=lambda _e: None)
    )
    return SituationAgent(hass, lambda: env, lambda: lights)  # type: ignore[arg-type]


def room(**kw: Any) -> SimpleNamespace:
    base = {"temperature": 21.0, "humidity": 45.0, "pm25": 10.0, "away": False}
    base.update(kw)
    return SimpleNamespace(**base)


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("Hladno mi je", "cold"),
        ("zebem", "cold"),
        ("Vruće mi je!", "hot"),
        ("smrdi u sobi", "stuffy"),
        ("suvo mi je u grlu", "dry"),
        ("mrak je", "dark"),
        ("blešti mi", "bright"),
        ("jesam li ostavio nešto upaljeno", "left_on"),
        ("odlazim", "leaving"),
        ("kolika je vlažnost vazduha", None),
        ("pusti muziku", None),
    ],
)
def test_sentences_are_classified(text: str, kind: str | None) -> None:
    assert classify(text) == kind


async def test_cold_in_a_cold_room_proposes_heat_but_acts_on_nothing() -> None:
    reply = await make(room(temperature=20.5)).run("hladno mi je")
    assert reply.handled
    assert "stvarno je hladno" in reply.text
    assert reply.data == {"situation": "cold", "acted": False}


async def test_cold_in_a_warm_room_says_the_room_is_fine() -> None:
    reply = await make(room(temperature=24.0)).run("hladno mi je")
    assert "dovoljno toplo" in reply.text


async def test_bad_air_proposes_the_purifier_good_air_does_not() -> None:
    bad = await make(room(pm25=60.0)).run("smrdi")
    good = await make(room(pm25=5.0)).run("smrdi")
    assert "prečišćivač" in bad.text
    assert "nije loš" in good.text


async def test_dry_air_is_checked_against_humidity() -> None:
    dry = await make(room(humidity=30.0)).run("suvo mi je")
    fine = await make(room(humidity=50.0)).run("suvo mi je")
    assert "ovlaživač" in dry.text
    assert "u redu" in fine.text


async def test_dark_and_bright_read_the_light_sensor() -> None:
    lamps_off = SimpleNamespace(lux=2.0, lamps=[{"state": "off"}])
    lamps_on = SimpleNamespace(lux=120.0, lamps=[{"state": "on"}])
    assert "upaliti lampu" in (await make(lights=lamps_off).run("mrak je")).text
    assert "ugasiti lampu" in (await make(lights=lamps_on).run("blešti mi")).text


async def test_away_mode_is_mentioned_and_missing_data_is_not_guessed() -> None:
    away = await make(room(away=True)).run("hladno mi je")
    assert "Odsustvo je uključeno" in away.text
    none = await make(None).run("hladno mi je")
    assert not none.ok


async def test_left_on_lists_the_lights_that_burn() -> None:
    reply = await make(on=("Hodnik", "Kuhinja")).run("jesam li ostavio nešto upaljeno")
    assert "Hodnik, Kuhinja" in reply.text
    none = await make().run("šta je upaljeno")
    assert "Nijedno svetlo ne gori" in none.text


async def test_leaving_proposes_away_mode_only() -> None:
    reply = await make(on=("Hodnik",)).run("odlazim")
    assert "Režim odsustva" in reply.text
    assert reply.data["acted"] is False
