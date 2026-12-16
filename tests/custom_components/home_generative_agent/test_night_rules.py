# ruff: noqa: S101
"""Tests for the lights a person asked to keep on at "Laku noć"."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from custom_components.home_generative_agent.hga_new.night_rules import (
    keep_on_entities,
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
