"""What the brain learns from is the user's, and a programme is not a request."""

from __future__ import annotations

from datetime import timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from pytest_homeassistant.common import async_fire_time_changed

from custom_components.home_generative_agent.hga_new.gateway.audit import AuditLog
from custom_components.home_generative_agent.hga_new.gateway.gateway import (
    _on_its_own,
)
from custom_components.home_generative_agent.hga_new.memory import (
    FeedbackWatcher,
    MemoryStore,
)
from custom_components.home_generative_agent.hga_new.nano.corrections import (
    NanoCorrections,
)
from custom_components.home_generative_agent.hga_new.nano.media import NanoMedia
from custom_components.home_generative_agent.hga_new.noise import is_programme

TV = "media_player.samsung_tv_smart"
KITCHEN = "binary_sensor.senzor_prisutnosti_kuhinja_occupancy"


def test_the_brains_next_step_is_not_the_users_correction() -> None:
    audit, now = AuditLog(None), [1000.0]
    fb = FeedbackWatcher(MemoryStore(None), audit.record, clock=lambda: now[0])
    audit.listeners.append(fb.on_audit)
    audit.record("verified", agent="lights", tool="t", entities=["light.a"])
    now[0] += 300
    fb.on_own_call(["light.a"])
    assert fb.on_state("light.a", "off", "on") is False
    audit.record("verified", agent="lights", tool="t", entities=["light.a"])
    now[0] += 300
    assert fb.on_state("light.a", "on", "off") is True  # nobody announced it


@pytest.mark.parametrize(
    ("agent", "origin", "own"),
    [
        ("lights", "", True),
        ("nano_media", "", True),
        ("music", "tv-mute", True),
        ("music", "", False),
        ("iceman", "voice-light", False),
        ("night", "", False),
    ],
)
def test_who_acts_without_being_asked(agent: str, origin: str, own: bool) -> None:  # noqa: FBT001
    call = SimpleNamespace(origin=origin)
    assert _on_its_own(SimpleNamespace(agent_id=agent), call) is own  # type: ignore[arg-type]


async def test_nanos_own_later_change_is_not_kept(hass, freezer) -> None:
    hass.states.async_set("light.a", "on")
    journal = NanoCorrections(hass)
    stop = journal.async_listen()
    journal.note("light.a", "act light ->", "off")
    journal.on_own_call(["light.a"])  # carrying the decision out
    hass.states.async_set("light.a", "off")
    await hass.async_block_till_done()
    freezer.tick(timedelta(minutes=10))
    hass.states.async_set("light.a", "on")  # the user
    await hass.async_block_till_done()
    assert len(journal.entries) == 1
    journal.note("light.a", "act light ->", "off")
    freezer.tick(timedelta(minutes=10))
    journal.on_own_call(["light.a"])  # a new step of the brain
    hass.states.async_set("light.a", "off")
    await hass.async_block_till_done()
    stop()
    assert len(journal.entries) == 1


async def test_a_flapping_tv_and_the_room(hass, freezer) -> None:
    media = NanoMedia(hass, None, None)

    def look() -> Any:
        return media._device(TV, "video", 0.25, gone=False)

    hass.states.async_set(TV, "on")
    seen = look()
    assert (seen["state"], seen["room"]) == ("playing", 1)
    hass.states.async_set(TV, "off")
    assert look() is None
    hass.states.async_set(TV, "on")
    hass.states.async_set(KITCHEN, "on")
    seen = look()
    assert seen["room"] == 0
    assert "hold" not in seen  # a flap is not the owner's hand
    hass.states.async_set(TV, "off")
    freezer.tick(timedelta(seconds=61))
    assert look()["state"] == "off"


def test_routine_tasks_are_counted_in_one_record() -> None:
    audit = AuditLog(None)
    for _ in range(3):
        audit.count("task_succeeded", kind="air")
    audit.count("task_succeeded", kind="light")
    rows = audit.records()
    assert sum(r["count"] for r in rows) == 4
    assert len(rows) <= 4


def test_a_full_memory_drops_routine_actions_first() -> None:
    mem = MemoryStore(None, max_items=2)
    mem.remember("episodic", "ispravka", source="x", tags=["feedback"], confidence=0.1)
    mem.remember("episodic", "a", source="x", tags=["execution"], confidence=0.9)
    mem.remember("episodic", "b", source="x", tags=["action:on"], confidence=0.9)
    assert "ispravka" in {i.text for i in mem.peek()}


@pytest.mark.parametrize(
    ("text", "tv_on", "dropped"),
    [
        (" Hvala što pratite.", False, True),
        (" Hvala na svijetu.", False, True),
        ("Hvala.", True, False),
        ("Podavljanje u specializovane izložbe EXPO, doniče na ova vlada Srbije,",
         True, True),
        ("Podavljanje u specializovane izložbe EXPO, doniče na ova vlada Srbije,",
         False, False),
        ("Hoću da mi sutra ujutru u sedam sati upališ svetlo u sobi", True, False),
        ("Kakvo će vreme biti sutra popodne kada izađem napolje", True, False),
        ("Hladno mi je", True, False),
        ("Pokreni...", True, False),
    ],
)  # fmt: skip
def test_a_programme_is_not_a_request(text: str, tv_on: bool, dropped: bool) -> None:  # noqa: FBT001
    assert is_programme(text, tv_on=tv_on) is dropped


async def test_a_busy_log_is_still_written(hass, hass_storage, freezer) -> None:
    audit = AuditLog(hass)
    for _ in range(12):  # a record every ten seconds, never thirty seconds of quiet
        audit.record("x")
        freezer.tick(timedelta(seconds=10))
        async_fire_time_changed(hass)
        await hass.async_block_till_done()
    saved = next(v for k, v in hass_storage.items() if k.endswith("hga_new_audit"))
    assert len(saved["data"]["records"]) >= 8
