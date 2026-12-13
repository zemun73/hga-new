"""Named lights are answered from their engines; the house summary hears more."""

# ruff: noqa: S101, ANN
from __future__ import annotations

from types import SimpleNamespace

from custom_components.home_generative_agent.hga_new.overview import OverviewAgent
from custom_components.home_generative_agent.hga_new.spots import SpotsAgent


def agent(**engines: object) -> SpotsAgent:
    return SpotsAgent(engines.get)


def test_it_hears_the_named_lights() -> None:
    a = agent()
    assert a.which("A svetlo slika?") == "picture"
    assert a.which("svetlo u hodniku") == "hallway"
    assert a.which("da li gori svetlo u kuhinji") == "kitchen"
    assert a.which("kakav je vazduh") is None
    assert a.which("kuhinja je prljava") is None  # no light word


async def test_the_picture_light_is_answered_with_its_reason() -> None:
    d = SimpleNamespace(state="off", reasons=["niko nije kod kuće"])
    r = await agent(picture=d).run("A svetlo slika?")
    assert "Svetlo slike: ugašeno." in r.text
    assert "niko nije kod kuće" in r.text
    assert r.data["acted"] is False


async def test_the_kitchen_uses_its_bulbs_flag() -> None:
    d = SimpleNamespace(lights_on=True, reasons=[])
    r = await agent(kitchen=d).run("svetlo u kuhinji")
    assert "upaljeno" in r.text


async def test_a_missing_engine_is_said_not_guessed() -> None:
    r = await agent().run("svetlo slike")
    assert r.ok is False


def test_the_summary_hears_situacija_kuci() -> None:
    ov = OverviewAgent(None, lambda: None, lambda: None, dict)  # type: ignore[arg-type]
    assert ov.wants("Situacija kući?")
    assert ov.wants("situacija u kući")
