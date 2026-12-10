"""A room holds the entities placed in it and those of the devices placed in it."""

# ruff: noqa: S101
from __future__ import annotations

from typing import TYPE_CHECKING

from homeassistant.helpers import area_registry as ar
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from pytest_homeassistant.common import MockConfigEntry

from custom_components.home_generative_agent.hga_new.ha_adapter import (
    HomeAssistantAdapter,
)

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant


def test_entities_of_a_device_in_the_room_belong_to_the_room(
    hass: HomeAssistant,
) -> None:
    hall = ar.async_get(hass).async_create("Hodnik")
    other = ar.async_get(hass).async_create("Kuhinja")
    entry = MockConfigEntry(domain="test")
    entry.add_to_hass(hass)
    device = dr.async_get(hass).async_get_or_create(
        config_entry_id=entry.entry_id, identifiers={("test", "d1")}
    )
    dr.async_get(hass).async_update_device(device.id, area_id=hall.id)
    reg = er.async_get(hass)
    inherits = reg.async_get_or_create(
        "light", "test", "a", device_id=device.id, suggested_object_id="inherits"
    )
    moved = reg.async_get_or_create(
        "sensor",
        "test",
        "b",
        device_id=device.id,
        suggested_object_id="moved",
        has_entity_name=False,
        original_name="Moved",
    )
    reg.async_update_entity(moved.entity_id, area_id=other.id)
    direct = reg.async_get_or_create(
        "switch",
        "test",
        "c",
        suggested_object_id="direct",
        original_name="Direct",
    )
    reg.async_update_entity(direct.entity_id, area_id=hall.id)

    areas = {a["name"]: a["entities"] for a in HomeAssistantAdapter(hass).areas()}
    assert areas["Hodnik"] == sorted([inherits.entity_id, direct.entity_id])
    assert areas["Kuhinja"] == [moved.entity_id]
