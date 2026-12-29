"""Who switched a device and why: read from the audit log, never guessed."""

from datetime import timedelta
from typing import Any

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util

from custom_components.home_generative_agent.hga_new.gateway.audit import AuditLog
from custom_components.home_generative_agent.hga_new.why import WhyAgent

CLIMATE = "climate.klima"


def agent(hass: HomeAssistant, *, started: bool = True) -> tuple[WhyAgent, AuditLog]:
    audit = AuditLog(None)
    why = WhyAgent(hass, audit)
    if started:
        why._since = 0
    return why, audit


def did(audit: AuditLog, tool: str, entity: str, reason: str, **kw: Any) -> None:
    audit.record(
        "verified",
        agent=kw.pop("agent", "environment"),
        origin=kw.pop("origin", ""),
        tool=tool,
        entities=[entity],
        data=kw,
        reason=reason,
    )


@pytest.mark.parametrize(
    ("text", "mine"),
    [
        ("zašto si ugasio klimu", True),
        ("Ko je upalio svetlo u kuhinji?", True),
        ("zbog čega je ugašena lampa", True),
        ("zašto si utišao muziku", True),
        ("ugasi klimu", False),
        ("zašto nisi upalio svetlo", False),
        ("zašto je nebo plavo", False),
        ("zašto je vazduh loš", False),
        ("upali svetlo", False),
    ],
)
async def test_which_sentences(hass: HomeAssistant, text: str, *, mine: bool) -> None:
    assert agent(hass)[0].wants(text) is mine


async def test_the_reason_and_who(hass: HomeAssistant) -> None:
    why, audit = agent(hass)
    hass.states.async_set(CLIMATE, "off")
    did(audit, "climate.set_hvac_mode", CLIMATE, "AI: toplo je", hvac_mode="heat")
    did(
        audit,
        "climate.set_hvac_mode",
        CLIMATE,
        "Nano: off (unutra 24)",
        hvac_mode="off",
    )
    off = await why.run("zašto si ugasio klimu")
    assert "isključeno" in off.text
    assert "Nano" in off.text
    assert "unutra 24" in off.text
    on = await why.run("ko je uključio klimu")
    assert "veliki model" in on.text
    assert "toplo je" in on.text


async def test_somebody_else_did_it(hass: HomeAssistant) -> None:
    why, audit = agent(hass)
    hass.states.async_set("light.hodnik", "off")
    did(audit, "light.turn_on", "light.hodnik", "mrak")
    audit._records[-1]["ts"] = (dt_util.utcnow() - timedelta(hours=1)).isoformat()
    hass.states.async_set("light.hodnik", "on")
    reply = await why.run("ko je upalio svetlo u hodniku")
    assert reply.data["by"] == "outside"
    assert "nisam ja" in reply.text


async def test_a_start_is_not_somebody(hass: HomeAssistant) -> None:
    why, _ = agent(hass, started=False)
    hass.states.async_set("light.hodnik", "on")
    reply = await why.run("ko je upalio svetlo u hodniku")
    assert not reply.ok
    assert "nemam zapis" in reply.text


async def test_only_the_named_light_and_the_volume(hass: HomeAssistant) -> None:
    why, audit = agent(hass)
    hass.states.async_set("light.kuhinja", "unavailable")
    hass.states.async_set("light.hodnik", "unavailable")
    hass.states.async_set("media_player.strimer", "playing")
    did(audit, "light.turn_on", "light.kuhinja", "neko je u kuhinji")
    did(audit, "light.turn_on", "light.hodnik", "neko je u hodniku")
    did(audit, "media_player.volume_set", "media_player.strimer", "Nano: kasno je")
    did(audit, "music_assistant.play_media", "media_player.strimer", "", agent="music")
    assert "u kuhinji" in (await why.run("zašto si upalio svetlo u kuhinji")).text
    assert "kasno je" in (await why.run("zašto si utišao muziku")).text
