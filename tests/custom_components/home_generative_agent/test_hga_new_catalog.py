"""House catalog: rooms, names, colours and the commands built on them."""

from __future__ import annotations

from custom_components.home_generative_agent.hga_new.catalog import (
    CatalogCommandAgent,
    EntityCatalog,
    color_of,
    verb_of,
)
from custom_components.home_generative_agent.hga_new.lightcmd import is_command


def build(hass):
    hass.states.async_set(
        "light.wiz_1",
        "off",
        {"friendly_name": "Kuhinja 1", "supported_color_modes": ["hs"]},
    )
    hass.states.async_set(
        "light.wiz_2",
        "off",
        {"friendly_name": "Kuhinja 2", "supported_color_modes": ["hs"]},
    )
    hass.states.async_set("light.hodnik", "on", {"friendly_name": "Svetlo hodnik"})
    hass.states.async_set("switch.hodnik", "on", {"friendly_name": "Svetlo hodnik"})
    hass.states.async_set("light.x_indicator", "on", {"friendly_name": "X Indicator"})
    areas = [
        {"name": "Kuhinja", "entities": ["light.wiz_1", "light.wiz_2"]},
        {"name": "Hodnik", "entities": ["light.hodnik", "switch.hodnik"]},
    ]
    return EntityCatalog(hass, lambda: areas)


def test_colours_and_verbs() -> None:
    assert color_of("kuhinja 2 crveno") == {"hs_color": [0, 100]}
    assert color_of("svetlo toplo") == {"color_temp_kelvin": 2700}
    assert color_of("ugasi svetlo") is None
    assert verb_of("kuhinja 2 crveno") == "color"
    assert verb_of("koliko je sati") is None
    # one named bulb or a colour is for the catalog, not the group agent
    assert not is_command("upali kuhinja 2")
    assert not is_command("svetlo u kuhinji plavo")
    assert is_command("upali svetlo u kuhinji")


async def test_one_relay_is_one_device_and_wiz_is_not_hidden(hass) -> None:
    cat = build(hass)
    ids = {i.entity_id for i in cat.items(fresh=True)}
    assert ids == {"light.wiz_1", "light.wiz_2", "light.hodnik"}


async def test_a_named_bulb_and_the_whole_room(hass) -> None:
    cat = build(hass)
    named, tied = cat.resolve("upali kuhinja 2")
    assert [i.entity_id for i in named] == ["light.wiz_2"]
    assert not tied
    named, _ = cat.resolve("postavi svetlo u kuhinji na zeleno")
    assert {i.entity_id for i in named} == {"light.wiz_1", "light.wiz_2"}


async def test_wants_only_real_commands(hass) -> None:
    agent = CatalogCommandAgent(hass, None, build(hass))  # type: ignore[arg-type]
    assert agent.wants("ugasi svetlo u hodniku")
    assert not agent.wants("koliko je sati")
