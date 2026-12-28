"""Voice answers that must not wait for a model or a sleeping player."""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import pytest

from custom_components.home_generative_agent.hga_new.music.intent import parse
from custom_components.home_generative_agent.hga_new.orchestrator import (
    is_air_question,
)
from custom_components.home_generative_agent.hga_new.speech_sr import (
    air_sentence,
    asks_why_air,
    why_air_sentence,
)
from custom_components.home_generative_agent.hga_new.weather_voice import (
    compose,
    is_weather_question,
)

MONDAY = date(2026, 12, 28)
FORECAST = [
    {
        "datetime": f"2026-12-{28 + n}T11:00:00+00:00",
        "condition": sky,
        "temperature": high,
        "templow": low,
    }
    for n, (sky, high, low) in enumerate(
        [("rainy", 7, 1), ("cloudy", 10, 5), ("snowy", 1, -4), ("sunny", 14, 7)]
    )
]


@pytest.mark.parametrize(
    "text",
    [
        "Pusti muziku koju volim.",
        "Pusti ono što ja volim.",
        "pusti moju omiljenu muziku",
        "pusti nešto po mom ukusu",
        "Pusti mi pesme koje najviše volim",
    ],
)
def test_what_i_love_is_the_favourites(text: str) -> None:
    i = parse(text, ["Cambrige strimer"])
    assert (i.action, i.favorite_mix, i.query, i.artist) == ("play", True, "", None)


@pytest.mark.parametrize(
    ("text", "query"),
    [("pusti Volim te Oliver", "Oliver"), ("pusti Dire Straits", "Dire Straits")],
)
def test_a_name_stays_a_name(text: str, query: str) -> None:
    i = parse(text, [])
    assert not i.favorite_mix
    assert query in i.query


def test_a_misheard_surprise_is_a_surprise() -> None:
    i = parse("Vi znenadime.", [])
    assert i.action == "play"
    assert i.surprise
    assert not i.query


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("Kakvo će vreme biti sutra?", True),
        ("hoće li padati kiša sutra", True),
        ("treba li mi kišobran", True),
        ("prognoza za vikend", True),
        ("koliko je sati", False),
        ("pusti kišu", False),
        ("kakvo je vreme bilo juče", False),
        ("ima li dovoljno vremena", False),
    ],
)
def test_weather_questions(text: str, *, want: bool) -> None:
    assert is_weather_question(text) is want


def test_weather_answers() -> None:
    def say(text: str) -> str | None:
        return compose(text, FORECAST, MONDAY)

    assert say("kakvo će vreme biti sutra") == (
        "Sutra oblačno, do deset stepeni, najniža pet."
    )
    assert (say("hoće li padati kiša danas") or "").startswith("Da. Danas kišovito")
    assert (say("hoće li padati kiša sutra") or "").startswith("Ne. Sutra oblačno")
    assert (say("hoće li biti snega prekosutra") or "").startswith("Da. Prekosutra")
    assert "u četvrtak sunčano" in (say("kakvo će vreme biti u četvrtak") or "").lower()
    assert say("prognoza za vikend") is None  # not in the forecast: the model answers
    assert (say("prognoza za narednih pet dana") or "").count(";") == 3


def reading(**kw: float | None) -> SimpleNamespace:
    base = {
        "pm25": 236.0,
        "outdoor_pm25": 87.0,
        "temperature": 22.7,
        "outdoor_temperature": 7.6,
        "humidity": 42.0,
        "air": "hazardous",
        "purifier_pct": 75,
    }
    return SimpleNamespace(**{**base, **kw})


def test_why_the_air_is_bad() -> None:
    assert asks_why_air("Zašto je vazduh loš?")
    assert not asks_why_air("Kakav je vazduh?")
    assert not asks_why_air("Zašto ne radi televizor?")
    spikes = SimpleNamespace(total=10, active=10)
    text = why_air_sentence(reading(), None, spikes)
    assert "Izvor je u stanu" in text
    assert "kod kuće" in text
    assert "Otvori prozor" in text
    assert "pre pet minuta" in why_air_sentence(reading(), 5, spikes)
    assert "spolja" in why_air_sentence(reading(pm25=60, outdoor_pm25=90), None, None)
    assert "u redu" in why_air_sentence(reading(pm25=8), None, spikes)


def test_outside_is_not_answered_with_inside() -> None:
    text = "kolika je temperatura napolju"
    assert is_air_question(text)
    assert air_sentence(reading(), text) == "Napolju je sedam zarez šest stepeni."
