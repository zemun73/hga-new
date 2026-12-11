"""Broken references: automations/scripts that point at an entity that is gone."""

# ruff: noqa: S101
from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

from homeassistant.helpers import entity_registry as er

from custom_components.home_generative_agent.hga_new import refs
from custom_components.home_generative_agent.hga_new.report import (
    collect,
    compose,
)

if TYPE_CHECKING:
    import pytest
    from homeassistant.core import HomeAssistant

NOW = datetime(2026, 12, 11, 19, 0, tzinfo=UTC)


def _wire(monkeypatch: pytest.MonkeyPatch, table: dict[str, list[str]]) -> None:
    def lookup(_hass, entity_id) -> list[str]:
        return table[entity_id]

    monkeypatch.setattr(refs, "entities_in_automation", lookup)
    monkeypatch.setattr(refs, "entities_in_script", lookup)


async def test_an_entity_that_was_renamed_away_is_reported(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    hass.states.async_set("automation.pojacalo", "on", {"friendly_name": "Pojačalo"})
    hass.states.async_set("script.ugasi", "off")
    hass.states.async_set("switch.pojacalo", "on")
    hass.states.async_set("media_player.novi", "off")
    _wire(
        monkeypatch,
        {
            "automation.pojacalo": ["media_player.strimer", "switch.pojacalo"],
            "script.ugasi": ["media_player.novi", "switch.pojacalo"],
        },
    )
    found = refs.scan(hass)
    assert found == [
        {
            "owner": "automation.pojacalo",
            "name": "Pojačalo",
            "missing": ["media_player.strimer"],
        }
    ]


async def test_unavailable_and_registered_entities_still_exist(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    hass.states.async_set("automation.a", "on")
    hass.states.async_set("light.gone_for_now", "unavailable")
    er.async_get(hass).async_get_or_create(
        "switch", "test", "disabled_one", suggested_object_id="disabled_one"
    )
    _wire(
        monkeypatch,
        {"automation.a": ["light.gone_for_now", "switch.disabled_one", "light.*"]},
    )
    assert refs.scan(hass) == []


async def test_a_reference_that_cannot_be_read_does_not_stop_the_scan(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    hass.states.async_set("automation.bad", "on")
    hass.states.async_set("automation.fine", "on")

    def lookup(_hass, entity_id) -> list[str]:
        if entity_id == "automation.bad":
            raise ValueError
        return ["sensor.missing"]

    monkeypatch.setattr(refs, "entities_in_automation", lookup)
    found = refs.scan(hass)
    assert [f["owner"] for f in found] == ["automation.fine"]


def test_the_daily_report_names_the_broken_references() -> None:
    f = collect(
        [],
        [],
        {"components": {}, "open_incidents": 0},
        [],
        now=NOW,
        day="11.12.2026.",
        broken_refs=[
            {
                "name": "Ugasi muziku",
                "owner": "script.ugasi_muziku",
                "missing": ["media_player.strimer", "switch.x"],
            }
        ],
    )
    text = compose(f)
    assert "pokvarene veze (entitet ne postoji): 1" in text
    assert "Ugasi muziku → media player.strimer (+1)" in text
    assert "popraviti pokvarene veze" in text


def test_no_broken_references_adds_nothing_to_the_report() -> None:
    f = collect(
        [],
        [],
        {"components": {}, "open_incidents": 0},
        [],
        now=NOW,
        day="11.12.2026.",
        broken_refs=[],
    )
    assert "pokvarene" not in compose(f)
