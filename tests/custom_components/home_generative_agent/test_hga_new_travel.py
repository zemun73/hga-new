"""The away mode by the distance of the phone from home."""

from __future__ import annotations

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from custom_components.home_generative_agent.hga_new.gateway.policy import ToolPolicy
from custom_components.home_generative_agent.hga_new.insight import AWAY_SWITCH
from custom_components.home_generative_agent.hga_new.travel import (
    INDOORS,
    PHONE,
    Travel,
    next_phase,
)
from custom_components.home_generative_agent.hga_new.types import PermissionLevel


class Trip:
    """A phone that is put at a distance, and the switch that follows."""

    def __init__(self, hass, freezer) -> None:
        self.hass, self.freezer = hass, freezer

        async def execute(_ident, call) -> SimpleNamespace:
            state = "on" if call.service == "turn_on" else "off"
            hass.states.async_set(AWAY_SWITCH, state)
            return SimpleNamespace(ok=True)

        self.gw = MagicMock()
        self.gw.async_execute = AsyncMock(side_effect=execute)
        self.said = AsyncMock()
        rt = SimpleNamespace(
            gateway=self.gw, audit=MagicMock(), insight=SimpleNamespace(tell=self.said)
        )
        self.travel = Travel(hass, rt)  # type: ignore[arg-type]
        hass.states.async_set(AWAY_SWITCH, "off")

    def put(self, km: float, accuracy: float = 20) -> None:
        self.hass.states.async_set(
            PHONE,
            "not_home",
            {
                "latitude": self.hass.config.latitude + km / 111.2,
                "longitude": self.hass.config.longitude,
                "gps_accuracy": accuracy,
            },
        )

    async def at(self, km: float, minutes: float = 4) -> str:
        self.put(km)
        for _ in range(int(minutes * 2)):
            self.freezer.tick(timedelta(seconds=30))
            await self.travel.async_check()
        return self.hass.states.get(AWAY_SWITCH).state


async def test_a_long_trip(hass, freezer) -> None:
    trip = Trip(hass, freezer)
    assert [await trip.at(km) for km in (0, 4.5, 6, 30, 41, 70, 45, 39, 20, 6, 0)] == [
        "off", "off", "on", "on", "on", "on", "on", "off", "off", "off", "off",
    ]  # fmt: skip
    assert trip.said.await_count == 2


async def test_a_short_trip_ends_near_home(hass, freezer) -> None:
    trip = Trip(hass, freezer)
    states = [await trip.at(km) for km in (0, 12, 6, 4, 2)]
    assert states == ["off", "on", "on", "on", "off"]


async def test_turning_round_on_the_way_back(hass, freezer) -> None:
    trip = Trip(hass, freezer)
    states = [await trip.at(km) for km in (0, 50, 60, 35, 60)]
    assert states == ["off", "on", "on", "off", "on"]


async def test_a_jump_of_the_phone_is_not_a_trip(hass, freezer) -> None:
    trip = Trip(hass, freezer)
    await trip.at(0)
    assert await trip.at(20, minutes=1) == "off"
    assert await trip.at(0) == "off"
    trip.put(20, accuracy=5000)
    for _ in range(10):
        freezer.tick(timedelta(seconds=30))
        assert not await trip.travel.async_check()


async def test_the_hand_on_the_switch_wins_until_the_next_line(hass, freezer) -> None:
    trip = Trip(hass, freezer)
    await trip.at(0)
    hass.states.async_set(AWAY_SWITCH, "on")
    assert await trip.at(1) == "on"  # switched on at home, before leaving
    await trip.at(10)
    hass.states.async_set(AWAY_SWITCH, "off")
    assert await trip.at(20) == "off"


async def test_somebody_who_stayed_keeps_it_off(hass, freezer) -> None:
    trip = Trip(hass, freezer)
    await trip.at(0)
    hass.states.async_set(INDOORS[0], "on")
    assert await trip.at(10) == "off"
    hass.states.async_set(INDOORS[0], "off")
    assert await trip.at(10, minutes=5) == "off"
    assert await trip.at(10, minutes=8) == "on"


async def test_the_first_reading_switches_nothing(hass, freezer) -> None:
    trip = Trip(hass, freezer)
    assert await trip.at(60) == "off"
    assert trip.travel.phase == "far"


@pytest.mark.parametrize(
    ("phase", "km", "new"),
    [("far", 1, "home"), ("out", 41, "out"), ("out", 43, "far"), ("back", 41, "back")],
)
def test_next_phase(phase: str, km: float, new: str) -> None:
    assert next_phase(phase, km) == new


def test_only_the_away_switch_may_be_switched_on() -> None:
    policy = ToolPolicy()
    policy.allow_step("insight", "input_boolean.turn_on", AWAY_SWITCH)

    def level(agent: str, *ids: str) -> PermissionLevel:
        return policy.rule_for_call(agent, "input_boolean", "turn_on", ids).level

    assert level("insight", AWAY_SWITCH) == PermissionLevel.CONTROLLED_EXECUTION
    for agent, ids in (
        ("insight", ["input_boolean.other"]),
        ("insight", [AWAY_SWITCH, "input_boolean.other"]),
        ("insight", []),
        ("logic", [AWAY_SWITCH]),
    ):
        assert level(agent, *ids) == PermissionLevel.ADMINISTRATIVE
