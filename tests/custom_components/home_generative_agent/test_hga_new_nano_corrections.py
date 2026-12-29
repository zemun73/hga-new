"""What is changed after Nano decided is kept; its own change is not."""

from datetime import timedelta
from typing import Any

from homeassistant.core import Context, HomeAssistant
from homeassistant.util import dt as dt_util
from pytest_homeassistant.common import async_fire_time_changed

from custom_components.home_generative_agent.hga_new.nano import corrections
from custom_components.home_generative_agent.hga_new.nano.corrections import (
    NanoCorrections,
)


async def test_a_later_change_is_kept(hass: HomeAssistant, monkeypatch) -> None:
    hass.states.async_set("light.lampa1", "off")
    journal = NanoCorrections(hass)
    stop = journal.async_listen()
    journal.note("light.lampa1", "act light ->", "on")
    hass.states.async_set("light.lampa1", "on")  # Nano's own call arriving
    await hass.async_block_till_done()
    assert journal.entries == []
    monkeypatch.setattr(corrections, "SETTLE_S", -1.0)
    hass.states.async_set("light.lampa1", "off")
    await hass.async_block_till_done()
    stop()
    assert [(e["nano"], e["after"]["state"]) for e in journal.entries] == [
        ("on", "off")
    ]
    assert journal.entries[0]["saw"] == "act light ->"


async def test_a_pause_between_songs_is_not_a_correction(
    hass: HomeAssistant, monkeypatch
) -> None:
    monkeypatch.setattr(corrections, "SETTLE_S", -1.0)
    player = "media_player.strimer"
    hass.states.async_set(player, "playing")
    journal = NanoCorrections(hass)
    stop = journal.async_listen()
    journal.note(player, "act media ->", "keep")
    hass.states.async_set(player, "paused")
    await hass.async_block_till_done()
    hass.states.async_set(player, "playing")
    async_fire_time_changed(hass, dt_util.utcnow() + timedelta(seconds=60))
    await hass.async_block_till_done()
    assert journal.entries == []
    hass.states.async_set(player, "paused")  # this one lasts
    await hass.async_block_till_done()
    async_fire_time_changed(hass, dt_util.utcnow() + timedelta(seconds=120))
    await hass.async_block_till_done()
    stop()
    assert [e["after"]["state"] for e in journal.entries] == ["paused"]


async def test_an_automation_is_not_a_correction(
    hass: HomeAssistant, monkeypatch
) -> None:
    monkeypatch.setattr(corrections, "SETTLE_S", -1.0)
    hass.states.async_set("light.lampa1", "on")
    journal = NanoCorrections(hass)
    stop = journal.async_listen()
    journal.note("light.lampa1", "act light ->", "on")
    hass.states.async_set("light.lampa1", "off", context=Context(parent_id="x"))
    await hass.async_block_till_done()
    stop()
    assert journal.entries == []


async def test_old_false_pauses_are_dropped(hass: HomeAssistant, hass_storage) -> None:
    def entry(entity: str, before: str, after: str, **kw: Any) -> dict:
        return {
            "entity": entity,
            "before": {"state": before, "volume_level": 0.1},
            "after": {"state": after, "volume_level": 0.2},
            "by_user": False,
            **kw,
        }

    kept = [
        entry("media_player.s", "playing", "playing"),
        entry("media_player.s", "playing", "paused", by_user=True),
        entry("media_player.s", "playing", "paused", lasted=True),
        entry("light.a", "on", "off"),
    ]
    hass_storage[corrections.STORAGE_KEY] = {
        "version": 1,
        "data": {"entries": [entry("media_player.s", "playing", "paused"), *kept]},
    }
    journal = NanoCorrections(hass)
    await journal.async_load()
    assert journal.entries == kept
