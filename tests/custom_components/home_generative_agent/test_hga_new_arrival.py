"""The arrival sentence arms the away-off for today; the Gateway rule is narrow."""

# ruff: noqa: S101, ANN
from __future__ import annotations

from types import SimpleNamespace

from custom_components.home_generative_agent.hga_new.arrival import ArrivalAgent
from custom_components.home_generative_agent.hga_new.gateway.policy import (
    DEFAULT_RULES,
)
from custom_components.home_generative_agent.hga_new.types import PermissionLevel


def test_it_hears_the_arrival_rule() -> None:
    a = ArrivalAgent(lambda: None)
    assert a.wants("da mozak sam isključi odsustvo kad se približim na 10 km danas")
    assert a.wants("Na 10 km od kuce iskljuci sam odsustvo")
    assert not a.wants("da li je odsustvo uključeno")
    assert not a.wants("uključi odsustvo")


async def test_it_arms_and_says_what_will_happen() -> None:
    armed: list[object] = []
    ins = SimpleNamespace(arm=armed.append, distance_km=68.1)
    r = await ArrivalAgent(lambda: ins).run("x")
    assert len(armed) == 1
    assert "do ponoći" in r.text
    assert "68.1 km" in r.text
    assert r.data["armed"] is True


def test_only_turning_off_is_a_controlled_step() -> None:
    assert (
        DEFAULT_RULES["input_boolean.turn_off"].level
        == PermissionLevel.CONTROLLED_EXECUTION
    )
    assert DEFAULT_RULES["input_boolean.*"].level == PermissionLevel.ADMINISTRATIVE
