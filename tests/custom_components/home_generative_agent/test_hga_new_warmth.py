"""'Hladno mi je' starts the heating; other sentences do not."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from homeassistant.core import HomeAssistant

from custom_components.home_generative_agent.hga_new.logic.climate import CLIMATE
from custom_components.home_generative_agent.hga_new.types import ExecutionOutcome
from custom_components.home_generative_agent.hga_new.warmth import Warmth, is_cold


@pytest.mark.parametrize(
    "heard",
    [
        " Hladno mi je.",
        "Joj, baš mi je hladno!",
        "hladno je u sobi",
        "U dnevnoj sobi je hladno.",
        "Zima je.",
        "Brate, smrzavam se",
        "hladno mi je, upali klimu",
    ],
)
def test_a_cold_sentence(heard: str) -> None:
    assert is_cold(heard)


@pytest.mark.parametrize(
    "heard",
    [
        "napolju je hladno",
        "nije mi hladno",
        "da li je hladno",
        "hladno pivo",
        "zima je bila duga",
        "koliko je hladno napolju",
        "upali klimu",
    ],
)
def test_other_sentences_switch_nothing(heard: str) -> None:
    assert not is_cold(heard)


async def test_an_assumed_heating_state_is_still_sent(hass: HomeAssistant) -> None:
    hass.states.async_set(CLIMATE, "heat", {"temperature": 24.0})
    gateway = AsyncMock()
    gateway.async_execute.return_value = SimpleNamespace(
        outcome=ExecutionOutcome.EXECUTED
    )
    reply = await Warmth(hass, gateway).run("hladno mi je")
    sent = [c.args[1] for c in gateway.async_execute.await_args_list]
    assert [c.service for c in sent] == [
        "set_hvac_mode",
        "set_temperature",
        "set_fan_mode",
    ]
    assert sent[1].data == {"temperature": 24.0}
    assert reply.ok
