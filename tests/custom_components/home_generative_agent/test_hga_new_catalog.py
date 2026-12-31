# ruff: noqa: ANN202, PLC0415, D210, ANN
"""House catalog: rooms, names, colours and the commands built on them."""

from __future__ import annotations

import pytest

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


def _lamps(hass):
    for eid, name, modes in (
        ("light.lampa1", "Lampa1", ["brightness"]),
        ("light.lampa2", "Lampa2", ["brightness"]),
        ("light.lampa_3", "lampa 3", ["color_temp", "xy"]),
    ):
        hass.states.async_set(
            eid, "on", {"friendly_name": name, "supported_color_modes": modes}
        )
    areas = [
        {
            "name": "Dnevna soba",
            "entities": ["light.lampa1", "light.lampa2", "light.lampa_3"],
        }
    ]
    return EntityCatalog(hass, lambda: areas)


async def test_a_lamp_called_by_its_number_in_words(hass) -> None:
    """ "Lampa tri" is lamp 3, not Lampa1 and Lampa2 by their first letters."""
    cat = _lamps(hass)
    for said in ("lampa tri u crvenom", "upali lampu tri da bude crvena"):
        named, _ = cat.resolve(said)
        assert [i.entity_id for i in named] == ["light.lampa_3"], said


async def test_all_lamps_in_a_colour_and_the_ones_that_cannot(hass) -> None:
    """ "Sve lampe u crveno" reaches every lamp; those without colour are named."""
    from types import SimpleNamespace

    cat = _lamps(hass)
    calls = []

    class Gw:
        async def async_execute(self, _agent, call):
            calls.append(call)
            return SimpleNamespace(
                ok=True, detail="", outcome=SimpleNamespace(value="x")
            )

    agent = CatalogCommandAgent(hass, Gw(), cat)  # type: ignore[arg-type]
    assert agent.wants("sve lampe u crveno")
    reply = await agent.run("sve lampe u crveno")
    assert [c.entity_ids for c in calls] == [["light.lampa_3"]]
    assert calls[0].data == {"hs_color": [0, 100]}
    assert "Ne mogu to: Lampa1, Lampa2" in reply.text


async def test_the_amplifier_volume_is_the_streamers(hass) -> None:
    """The amplifier is a plug: its "volume" is the streamer's."""
    from types import SimpleNamespace

    hass.states.async_set("switch.pojacalo", "on", {"friendly_name": "Pojačalo"})
    hass.states.async_set(
        "media_player.cambrige_strimer", "idle", {"friendly_name": "Strimer"}
    )
    calls = []

    class Gw:
        async def async_execute(self, _agent, call):
            calls.append(call)
            return SimpleNamespace(
                ok=True, detail="", outcome=SimpleNamespace(value="x")
            )

    cat = EntityCatalog(
        hass, lambda: [{"name": "Dnevna soba", "entities": ["switch.pojacalo"]}]
    )
    agent = CatalogCommandAgent(hass, Gw(), cat)  # type: ignore[arg-type]
    assert agent.wants("pojačaj pojačalo na šezdeset")
    reply = await agent.run("pojačaj pojačalo na šezdeset")
    assert reply.ok
    assert calls[0].domain == "media_player"
    assert calls[0].service == "volume_set"
    assert calls[0].entity_ids == ["media_player.cambrige_strimer"]
    assert calls[0].data == {"volume_level": 0.6}


@pytest.mark.parametrize(
    ("text", "verb"),
    [
        ("pojačaj pojačalo", "up"),
        ("pojačalo pojačaj", "up"),
        ("možeš li da pojačaš pojačalo", "up"),
        ("smanji pojačalo", "down"),
        ("stišaj pojačalo", "down"),
        ("utišaj pojačalo", "down"),
        ("pojačalo na 40 posto", "set"),
        ("ugasi pojačalo", "off"),
        ("upali pojačalo", "on"),
        ("upali lampu u kuhinji kao juče", "on"),
        ("sećaš li se kada je bio problem sa pojačalom", None),
        ("pojačalo je preglasno", None),
        ("kada je Dušan pojačao pojačalo", None),
        ("sećaš li se kada si ugasio pojačalo", None),
        ("juče se pojačalo nije upalilo", None),
        ("kada si upalio lampu u kuhinji", None),
    ],
)
def test_the_amplifier_is_not_a_command_and_neither_is_the_past(text, verb) -> None:
    assert verb_of(text) == verb


def test_a_past_question_is_no_light_command() -> None:
    assert not is_command("kada si upalio svetlo u kuhinji na 40 posto")
    assert is_command("upali svetlo u kuhinji na 40 posto")
    assert is_command("pojačaj svetlo u kuhinji")


async def test_a_question_about_the_amplifier_sends_nothing(hass) -> None:
    hass.states.async_set("switch.pojacalo", "on", {"friendly_name": "Pojačalo"})
    cat = EntityCatalog(
        hass, lambda: [{"name": "Dnevna soba", "entities": ["switch.pojacalo"]}]
    )
    agent = CatalogCommandAgent(hass, None, cat)  # type: ignore[arg-type]
    assert not agent.wants("sećaš li se kada je bio problem sa pojačalom")
    assert agent.wants("smanji pojačalo")
