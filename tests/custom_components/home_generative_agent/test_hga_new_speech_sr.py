# ruff: noqa: S101
"""Numbers as Serbian words and the spoken air answer."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from custom_components.home_generative_agent.hga_new.speech_sr import (
    air_sentence,
    decimal_words,
    degrees_word,
    number_words,
)


@pytest.mark.parametrize(
    ("n", "words"),
    [
        (0, "nula"),
        (21, "dvadeset jedan"),
        (154, "sto pedeset četiri"),
        (264, "dvesta šezdeset četiri"),
        (432, "četiristo trideset dva"),
        (1000, "hiljadu"),
        (2000, "dve hiljade"),
        (5000, "pet hiljada"),
    ],
)
def test_number_words(n: int, words: str) -> None:
    """Whole numbers are spoken correctly."""
    assert number_words(n) == words


def test_decimals_and_degrees() -> None:
    """A reading with a decimal and the form of "stepen"."""
    assert decimal_words(22.5) == "dvadeset dva zarez pet"
    assert degrees_word(22.5) == "stepeni"
    assert degrees_word(21) == "stepen"
    assert degrees_word(23) == "stepena"
    assert degrees_word(12) == "stepeni"


def test_air_sentence_answers_only_what_was_asked() -> None:
    """A question about temperature or humidity does not read the whole report."""
    last = SimpleNamespace(
        pm25=154,
        outdoor_pm25=78,
        temperature=22.5,
        humidity=37,
        purifier_pct=75,
        air="hazardous",
    )
    full = air_sentence(last, "kakav je vazduh unutra i napolju")
    assert "opasan" in full
    assert "napolju je oko sedamdeset osam" in full
    assert (
        air_sentence(last, "kolika je vlaznost") == "Vlažnost je trideset sedam odsto."
    )
    assert air_sentence(last, "koliko je stepeni") == (
        "Temperatura je dvadeset dva zarez pet stepeni."
    )
