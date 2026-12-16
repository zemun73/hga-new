# ruff: noqa: S101, RUF001
"""Tests for the lights a person asked to keep on at "Laku noć"."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from custom_components.home_generative_agent.hga_new.night_rules import (
    fold_text,
    keep_on_entities,
    parse_spoken_rule,
    resolve_lights,
)


def _rule(*tags: str) -> Any:
    return SimpleNamespace(tags=list(tags))


def test_a_tagged_rule_names_the_lights_to_keep() -> None:
    items = [_rule("night:keep", "entity:light.spavaca_lampa")]

    assert keep_on_entities(items) == {"light.spavaca_lampa"}


def test_several_entities_and_several_rules_are_joined() -> None:
    items = [
        _rule("night:keep", "entity:light.a", "entity:light.b"),
        _rule("night:keep", "entity:light.c"),
    ]

    assert keep_on_entities(items) == {"light.a", "light.b", "light.c"}


def test_a_memory_without_the_keep_tag_is_ignored() -> None:
    assert (
        keep_on_entities([_rule("entity:light.a"), _rule("light", "band:night")])
        == set()
    )


def test_a_rule_without_an_entity_applies_to_nothing() -> None:
    assert keep_on_entities([_rule("night:keep")]) == set()
    assert keep_on_entities([_rule("night:keep", "entity:")]) == set()


def test_tags_are_matched_without_case_and_odd_items_do_not_fail() -> None:
    items: list[Any] = [
        _rule("Night:Keep", "Entity:light.A"),
        SimpleNamespace(tags=None),
        SimpleNamespace(),
    ]

    assert keep_on_entities(items) == {"light.a"}


_LIGHTS = {
    "light.lampa1": "Lampa 1",
    "light.lampa2": "Lampa 2",
    "light.lampa_3": "Lampa 3",
    "light.svetlo_slika": "Svetlo slika",
    "light.k1": "Kuhinja bulb 1",
    "light.radno": "Radno svetlo kuhinja",
}
_ROOMS = {
    "dnev": ("light.lampa1", "light.lampa2", "light.lampa_3", "light.svetlo_slika"),
    "kuhi": ("light.k1", "light.radno"),
}


@pytest.mark.parametrize(
    ("sentence", "action", "what"),
    [
        ("Ne gasi lampu 1 kad kažem laku noć", "keep", "lampu 1"),
        ("Kada kažem laku noć, ne gasi svetlo u kuhinji", "keep", "svetlo u kuhinji"),
        ("Ostavi lampu dva upaljenu kad kažem laku noć", "keep", "lampu dva"),
        ("Nemoj da gasiš sva svetla kada kažem laku noć", "keep", "sva svetla"),
        ("Opet gasi lampu 1 kad kažem laku noć", "release", "lampu 1"),
    ],
)
def test_spoken_rules_are_understood(sentence: str, action: str, what: str) -> None:
    rule = parse_spoken_rule(sentence)

    assert rule is not None
    assert (rule.action, rule.what) == (action, what)


@pytest.mark.parametrize("sentence", ["Laku noć", "Ne gasi TV", "Ugasi lampu 1", ""])
def test_other_sentences_are_not_rules(sentence: str) -> None:
    assert parse_spoken_rule(sentence) is None


@pytest.mark.parametrize(
    ("what", "expected"),
    [
        ("lampu 1", ["light.lampa1"]),
        ("lampu dva", ["light.lampa2"]),
        ("svetlo slike", ["light.svetlo_slika"]),
        ("svetla u kuhinji", ["light.k1", "light.radno"]),
        ("radno svetlo", ["light.radno"]),
        ("lampu", []),
        ("svetlo", []),
        ("nešto treće", []),
    ],
)
def test_the_light_is_matched_by_the_words_of_its_name(
    what: str, expected: list[str]
) -> None:
    assert resolve_lights(what, _LIGHTS, _ROOMS) == expected


def test_all_lights_needs_an_explicit_all() -> None:
    assert set(resolve_lights("sva svetla", _LIGHTS, _ROOMS)) == set(_LIGHTS)
    assert resolve_lights("svetla", _LIGHTS, _ROOMS) == []


_REAL = {
    "light.lampa1": "Lampa1",
    "light.lampa2": "Lampa2",
    "light.lampa_3": "lampa 3",
    "light.svetlo_slika": "Svetlo slika",
    "light.k1": "Kuhinja 1",
    "light.k2": "Kuhinja 2",
    "light.d1": "Glavno svetlo glavno svetlo d soba 1",
    "light.d2": "Glavno svetlo glavno svetlo d soba2",
}


@pytest.mark.parametrize(
    ("what", "expected"),
    [
        ("lampu 1", ["light.lampa1"]),
        ("lampu dva", ["light.lampa2"]),
        ("lampu tri", ["light.lampa_3"]),
        ("kuhinju 2", ["light.k2"]),
    ],
)
def test_names_written_with_a_number_stuck_to_the_word_still_match(
    what: str, expected: list[str]
) -> None:
    assert resolve_lights(what, _REAL, {}) == expected


def test_cyrillic_speech_to_text_is_folded_to_latin() -> None:
    assert (
        fold_text("Не гаси лампу 1 кад кажем лаку ноћ")
        == "ne gasi lampu 1 kad kazem laku noc"
    )
