# ruff: noqa: S101
"""Tests for the spoken light commands (no model involved)."""

from __future__ import annotations

import pytest

from custom_components.home_generative_agent.hga_new.lightcmd import (
    is_command,
    parse_percent,
    targets,
)


@pytest.mark.parametrize(
    ("text", "percent"),
    [
        ("pojačaj svetlo u kuhinji na 60 posto", 60),
        ("svetlo u kuhinji na šezdeset posto", 60),
        ("svetlo kuhinja na pedeset pet posto", 55),
        ("ugasi radno svetlo", None),
    ],
)
def test_commands_are_ours(text: str, percent: int | None) -> None:
    """A plain light command is done by the brain."""
    assert is_command(text)
    assert parse_percent(text) == percent


@pytest.mark.parametrize(
    "text",
    [
        "da li je upaljeno svetlo u kuhinji",
        "kakvo je svetlo u kuhinji",
        "ugasi televizor",
        "otkljucaj ulazna vrata",
        "ugasi muziku i svetlo u kuhinji",
        "upali svetlo u kuhinji za film",
    ],
)
def test_other_sentences_go_on(text: str) -> None:
    """Questions, other devices and mixed sentences are not taken."""
    assert not is_command(text)


def test_targets() -> None:
    """The right lamps are named."""
    assert [g[0] for g in targets("ugasi radno svetlo u kuhinji")] == ["kitchen_work"]
    assert [g[0] for g in targets("pojačaj svetlo u kuhinji")] == ["kitchen"]
    assert [g[0] for g in targets("ugasi svetlo slika")] == ["picture"]


# --- the agent that sends the commands -----------------------------------------

from types import SimpleNamespace  # noqa: E402
from typing import Any  # noqa: E402

from custom_components.home_generative_agent.hga_new.lightcmd import (  # noqa: E402
    LightCommandAgent,
)

_WORK_LAMP = "light.radno_svetlo_kuhinja"
_KITCHEN_LAMPS = (
    "light.wiz_rgbw_tunable_fa41fc",
    "light.wiz_rgbw_tunable_fd57a4",
    "light.wiz_rgbw_tunable_fa593e",
    "light.wiz_rgbw_tunable_fd54fe",
)


class _States:
    def __init__(self, states: dict[str, tuple[str, dict[str, Any]]]) -> None:
        self._states = states

    def get(self, eid: str) -> SimpleNamespace | None:
        item = self._states.get(eid)
        if item is None:
            return None
        return SimpleNamespace(state=item[0], attributes=item[1])


class _Gateway:
    def __init__(self, *, ok: bool = True, detail: str = "") -> None:
        self.calls: list[Any] = []
        self._ok = ok
        self._detail = detail

    async def async_execute(self, _agent: Any, call: Any) -> SimpleNamespace:
        self.calls.append(call)
        return SimpleNamespace(
            ok=self._ok,
            detail=self._detail,
            outcome=SimpleNamespace(value="denied"),
        )


def _agent(
    states: dict[str, tuple[str, dict[str, Any]]], gateway: _Gateway
) -> LightCommandAgent:
    hass = SimpleNamespace(states=_States(states))
    return LightCommandAgent(hass, gateway)  # type: ignore[arg-type]


def test_wants_matches_is_command() -> None:
    """The agent takes exactly the sentences is_command accepts."""
    agent = _agent({}, _Gateway())
    assert agent.wants("ugasi radno svetlo u kuhinji")
    assert not agent.wants("kakvo je svetlo u kuhinji")


async def test_percent_command_sends_brightness() -> None:
    """A named percent goes out as brightness_pct and is spoken back."""
    gw = _Gateway()
    agent = _agent({_WORK_LAMP: ("on", {"brightness": 255})}, gw)
    reply = await agent.run("radno svetlo u kuhinji na 40 posto")
    assert reply.ok
    assert reply.text == "Radno svetlo u kuhinji: 40 posto."
    assert gw.calls[0].data == {"brightness_pct": 40}


async def test_off_command_turns_the_lamp_off() -> None:
    """Ugasi turns the group off and says so."""
    gw = _Gateway()
    agent = _agent({_WORK_LAMP: ("on", {})}, gw)
    reply = await agent.run("ugasi radno svetlo u kuhinji")
    assert reply.text == "Radno svetlo u kuhinji: ugašeno."
    assert gw.calls[0].data == {}


async def test_zero_percent_means_off() -> None:
    """0 posto is the same as off, never a 1 percent glow."""
    gw = _Gateway()
    agent = _agent({_WORK_LAMP: ("on", {})}, gw)
    reply = await agent.run("radno svetlo u kuhinji na 0 posto")
    assert "ugašeno" in reply.text


async def test_picture_light_cannot_dim() -> None:
    """The picture light has no dimming: a percent is just "on"."""
    gw = _Gateway()
    agent = _agent({"light.svetlo_slika": ("off", {})}, gw)
    reply = await agent.run("upali svetlo slika")
    assert reply.text == "Svetlo slika: upaljeno."
    assert gw.calls[0].data == {}


async def test_brighter_steps_up_from_the_current_level() -> None:
    """Pojačaj adds a step to the mean brightness of the lamps that are on."""
    gw = _Gateway()
    states = {lamp: ("on", {"brightness": 128}) for lamp in _KITCHEN_LAMPS}
    states[_KITCHEN_LAMPS[0]] = ("off", {})
    agent = _agent(states, gw)
    reply = await agent.run("pojačaj svetlo u kuhinji")
    assert reply.text == "Svetlo u kuhinji: 70 posto."
    assert gw.calls[0].data == {"brightness_pct": 70}


async def test_dimmer_never_goes_below_minimum() -> None:
    """Smanji from a dim level stops at 1 percent, not 0."""
    gw = _Gateway()
    agent = _agent({_WORK_LAMP: ("on", {"brightness": 5})}, gw)
    reply = await agent.run("smanji radno svetlo u kuhinji")
    assert gw.calls[0].data == {"brightness_pct": 1}
    assert reply.ok


async def test_max_and_min_words() -> None:
    """Maksimum is 100 and minimum is 10."""
    gw = _Gateway()
    agent = _agent({_WORK_LAMP: ("on", {})}, gw)
    await agent.run("radno svetlo u kuhinji maksimalno")
    await agent.run("radno svetlo u kuhinji minimalno")
    assert [c.data for c in gw.calls] == [
        {"brightness_pct": 100},
        {"brightness_pct": 10},
    ]


async def test_unreachable_lamp_is_reported_without_a_call() -> None:
    """An unavailable lamp is named, and nothing is sent."""
    gw = _Gateway()
    agent = _agent({_WORK_LAMP: ("unavailable", {})}, gw)
    reply = await agent.run("ugasi radno svetlo u kuhinji")
    assert not reply.ok
    assert reply.text == "Nije prošlo. Radno svetlo u kuhinji: ne javlja se."
    assert gw.calls == []


async def test_refused_call_is_reported() -> None:
    """A gateway refusal is spoken, with its reason."""
    gw = _Gateway(ok=False, detail="budget")
    agent = _agent({_WORK_LAMP: ("on", {})}, gw)
    reply = await agent.run("ugasi radno svetlo u kuhinji")
    assert not reply.ok
    assert "nije prošlo (budget)" in reply.text
    assert reply.data["failed"]


def test_a_lamp_in_another_room_is_not_the_living_room_lamps() -> None:
    """A lamp in the bedroom goes to the catalog, not to Lampa1-3."""
    for said in (
        "ugasi lampu u spavaćoj sobi",
        "ugasi lampu pored kreveta",
        "ugasi lampe u spavacoj",
        "upali lampu u kupatilu",
    ):
        assert not targets(said), said
        assert not is_command(said), said
    # the living room still answers to lamps, named or not
    assert targets("ugasi lampe")
    assert targets("ugasi lampe u dnevnoj sobi")
    assert targets("ugasi lampu u dnevnoj sobi i spavaćoj")
