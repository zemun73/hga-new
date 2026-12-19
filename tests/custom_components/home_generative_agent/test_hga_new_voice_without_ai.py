# ruff: noqa: S101
"""Speech that is not for the house, and the sentences a clock answers."""

from __future__ import annotations

import datetime as dt

import pytest

from custom_components.home_generative_agent.conversation import _may_forget
from custom_components.home_generative_agent.hga_new.noise import is_foreign_noise
from custom_components.home_generative_agent.hga_new.smalltalk import (
    SmallTalkAgent,
    greeting_for,
)


@pytest.mark.parametrize(
    "text",
    [
        (
            "Over long periods of time as we continue to harvest more and more "
            "off of our landscape, we deplete those things."
        ),
        "ne, nobody thinks that.",
        "We hope that this will be the best thing for you and your family",
    ],
)
def test_english_speech_is_noise(text: str) -> None:
    assert is_foreign_noise(text)


@pytest.mark.parametrize(
    "text",
    [
        "Pusti muziku.",
        "Ugasi televizor.",
        "to je lepo",
        "Угаси телевизор.",
        "Napravi opuštajuću atmosferu.",
        "pusti to what is love",
        "",
        None,
    ],
)
def test_a_command_is_not_noise(text: str | None) -> None:
    assert not is_foreign_noise(text)


def test_greeting_follows_the_hour() -> None:
    day = dt.datetime(2026, 12, 19, 9, 0, tzinfo=dt.UTC)
    assert greeting_for(day).startswith("Dobro jutro")
    assert greeting_for(day.replace(hour=14)).startswith("Dobar dan")
    assert greeting_for(day.replace(hour=20)).startswith("Dobro veče")
    assert greeting_for(day.replace(hour=2)).startswith("Dobro veče")


async def test_small_talk_answers_from_the_clock() -> None:
    now = dt.datetime(2026, 12, 19, 20, 33, tzinfo=dt.UTC)
    agent = SmallTalkAgent(lambda: now)
    assert agent.wants("Dobro jutro.")
    assert agent.wants("Alexa, koliko je sati?")
    assert agent.wants("koliko je sati")
    assert not agent.wants("dobro jutro, pusti muziku")
    assert not agent.wants("pusti muziku")
    reply = await agent.run("koliko je sati")
    assert reply.text == "Trenutno je 20 časova i 33 minuta."
    reply = await agent.run("dobro jutro")
    assert reply.handled
    assert reply.text.startswith("Dobro veče")


@pytest.mark.parametrize(
    ("text", "device", "allowed"),
    [
        ("zaboravi da volim kafu", None, True),
        ("obriši tu informaciju", None, True),
        ("ne, nobody thinks that.", None, False),
        ("zaboravi da volim kafu", "satellite-1", False),
        ("šta znaš o meni", None, False),
    ],
)
def test_memory_is_forgotten_only_when_typed_and_asked(
    text: str,
    device: str | None,
    allowed: bool,  # noqa: FBT001
) -> None:
    assert _may_forget(text, device) is allowed
