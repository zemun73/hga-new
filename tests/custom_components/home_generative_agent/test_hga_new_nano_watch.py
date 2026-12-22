"""The Nano watch only reads the house and writes its own journal."""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING, Any

from homeassistant.util import dt as dt_util

from custom_components.home_generative_agent.hga_new.nano.core import NanoBrain
from custom_components.home_generative_agent.hga_new.nano.watch import (
    NANO_URL,
    NanoWatch,
    http_ask,
    limit_event,
)

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant
    from pytest_homeassistant_custom_component.test_util.aiohttp import (
        AiohttpClientMocker,
    )

ANSWER = '{"action": "task", "task": "air_quality", "confidence": 0.9}'


def _watch(hass: HomeAssistant, reply: str | Exception) -> NanoWatch:
    async def ask(_messages: Any, _schema: Any) -> str:
        if isinstance(reply, Exception):
            raise reply
        return reply

    return NanoWatch(hass, NanoBrain(ask), {"pm25": "sensor.pm25"})


def test_limits() -> None:
    assert limit_event("pm25", "sensor.a", "80")["event"] == "above_limit"
    assert limit_event("temperature", "sensor.a", "10")["event"] == "below_limit"
    assert limit_event("pm25", "sensor.a", "12") is None
    assert limit_event("pm25", "sensor.a", "unavailable") is None


async def test_one_record_per_episode_and_no_service_call(
    hass: HomeAssistant,
) -> None:
    calls: list[Any] = []
    hass.bus.async_listen("call_service", calls.append)
    watch = _watch(hass, ANSWER)
    hass.states.async_set("sensor.pm25", "80")
    now = dt_util.now()

    assert await watch.check(now) == 1
    assert await watch.check(now + timedelta(minutes=5)) == 0
    hass.states.async_set("sensor.pm25", "5")
    assert await watch.check(now + timedelta(minutes=10)) == 0
    hass.states.async_set("sensor.pm25", "90")
    assert await watch.check(now + timedelta(minutes=15)) == 1
    await hass.async_block_till_done()

    assert [r["times"] for r in watch.journal] == [1, 2]
    assert watch.journal[0]["nano"] == "task/air_quality"
    assert watch.counts["agree"] == 2
    assert calls == []


async def test_model_down_leaves_rules_only(hass: HomeAssistant) -> None:
    watch = _watch(hass, OSError("refused"))
    hass.states.async_set("sensor.pm25", "80")

    assert await watch.check(dt_util.now()) == 1
    assert watch.journal[0]["nano"] is None
    assert watch.journal[0]["rules"] == "task/air_quality"
    assert watch.counts["no_answer"] == 1


async def test_safety_sensor_is_recorded_without_the_model(
    hass: HomeAssistant,
) -> None:
    watch = _watch(hass, AssertionError("the model must not be asked"))
    stop = watch.async_listen()
    hass.states.async_set("binary_sensor.leak", "off", {"device_class": "moisture"})
    hass.states.async_set("binary_sensor.leak", "on", {"device_class": "moisture"})
    await hass.async_block_till_done()
    stop()

    assert [r["event"] for r in watch.journal] == ["water_leak"]
    assert watch.counts["safety"] == 1


async def test_room_value_is_seen_at_once(hass: HomeAssistant) -> None:
    watch = _watch(hass, ANSWER)
    stop = watch.async_listen()
    hass.states.async_set("sensor.pm25", "80")
    await hass.async_block_till_done()
    hass.states.async_set("sensor.pm25", "81")
    await hass.async_block_till_done()
    stop()

    assert [r["event"] for r in watch.journal] == ["above_limit"]


async def test_the_model_is_asked_with_the_short_line(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    aioclient_mock.post(NANO_URL, json={"content": " escalate"})
    watch = NanoWatch(hass, NanoBrain(http_ask(hass)), {"pm25": "sensor.pm25"})
    hass.states.async_set("sensor.pm25", "184")

    assert await watch.check(dt_util.now()) == 1
    assert watch.journal[0]["nano"] == "escalate/none"
    assert aioclient_mock.mock_calls[0][2]["prompt"] == (
        "above_limit air level=extreme times=1 user=none ->"
    )
