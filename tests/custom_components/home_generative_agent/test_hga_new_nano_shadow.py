"""Nano beside the light rules: it compares and never switches."""

from types import SimpleNamespace
from typing import Any

from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util

from custom_components.home_generative_agent.hga_new.nano.shadow import (
    NanoShadow,
    judge,
    lux_word,
    rule_command,
    time_word,
)


def test_words_follow_the_rooms_own_thresholds() -> None:
    assert lux_word(30, 40, 200) == "dark"
    assert time_word(19, sun_up=False) == "evening"
    assert rule_command("off", "off") == "keep"


async def test_changes_are_compared_once_and_nothing_is_switched(
    hass: HomeAssistant,
) -> None:
    calls: list[Any] = []
    hass.services.async_register("light", "turn_on", calls.append)
    device = {"kind": "light", "caps": ("onoff",), "state": "off", "lux": "dark"}
    engine = SimpleNamespace(situation=[("light.a", device, "on")])
    asked: list[str] = []

    async def ask(line: str) -> str:
        asked.append(line)
        return "on"

    shadow = NanoShadow(hass, ask, lambda: [engine])
    await shadow.check(dt_util.now())
    await shadow.check(dt_util.now())
    assert len(asked) == 1
    assert shadow.counts == {"agree": 1, "differ": 0, "no_answer": 0}
    assert not calls


async def test_nano_can_only_confirm_or_stop_a_rule() -> None:
    device = {"kind": "light", "caps": ("onoff", "dim"), "state": "off"}

    def says(text: str) -> Any:
        async def ask(_line: str) -> str:
            return text

        return ask

    assert await judge(says("on 30"), device, "on") == (True, 30)
    assert await judge(says("keep"), device, "on") == (False, None)
    assert await judge(says("on 30"), device, "off") == (False, None)
    assert await judge(says("nonsense"), device, "on") is None
    assert await judge(says("on"), {**device, "hold": 1}, "on") == (False, None)
