"""The lights agent answers questions about the lamps and never takes commands."""

# ruff: noqa: S101
from __future__ import annotations

import pytest

from custom_components.home_generative_agent.hga_new.orchestrator import (
    is_light_question,
)


@pytest.mark.parametrize(
    "text",
    [
        "Zašto su lampe ugašene?",
        "Koja svetla gore u dnevnoj sobi",
        "kolika je osvetljenost",
        "da li su lampe upaljene",
        "Why are the lights off?",
    ],
)
def test_questions_about_lights_are_understood(text: str) -> None:
    assert is_light_question(text), text


@pytest.mark.parametrize(
    "text",
    [
        "upali svetlo u dnevnoj sobi",
        "Ugasi lampe",
        "molim te zatamni svetlo",
        "turn on the lights",
        "pusti muziku",
        "kakav je vazduh",
    ],
)
def test_commands_and_other_topics_are_not_handled(text: str) -> None:
    assert not is_light_question(text), text
