"""What is changed after Nano decided is kept; its own change is not."""

from homeassistant.core import HomeAssistant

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
    assert [(e["nano"], e["after"]["state"]) for e in journal.entries] == [("on", "off")]
    assert journal.entries[0]["saw"] == "act light ->"
