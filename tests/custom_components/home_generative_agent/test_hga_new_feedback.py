"""The user changing what the brain just changed is recorded as a correction."""

from __future__ import annotations

from custom_components.home_generative_agent.hga_new.gateway.audit import AuditLog
from custom_components.home_generative_agent.hga_new.memory import (
    FeedbackWatcher,
    MemoryStore,
)
from custom_components.home_generative_agent.hga_new.quality import agreement


class Clock:
    """A clock the test moves by hand."""

    def __init__(self) -> None:
        """Start at a fixed time."""
        self.t = 1000.0

    def __call__(self) -> float:
        """Return the current test time."""
        return self.t


def make() -> tuple[FeedbackWatcher, AuditLog, MemoryStore, Clock]:
    audit = AuditLog(None)
    mem = MemoryStore(None)
    clock = Clock()
    fb = FeedbackWatcher(mem, audit.record, clock=clock)
    audit.listeners.append(fb.on_audit)
    return fb, audit, mem, clock


def act(audit: AuditLog, eid: str = "light.lampa1") -> None:
    audit.record("verified", agent="lights", tool="light.turn_off", entities=[eid])


def test_a_change_soon_after_the_brain_is_a_correction() -> None:
    fb, audit, mem, clock = make()
    act(audit)
    clock.t += 120
    assert fb.on_state("light.lampa1", "off", "on") is True
    rows = [r for r in audit.records() if r["event"] == "user_correction"]
    assert rows[0]["agent"] == "lights"
    assert rows[0]["minutes_after"] == 2.0
    assert mem.peek(["feedback", "feedback:correction"])
    assert fb.stats["corrections"] == 1


def test_the_brains_own_effect_and_late_changes_are_not_corrections() -> None:
    fb, audit, _mem, clock = make()
    act(audit)
    clock.t += 2
    assert fb.on_state("light.lampa1", "on", "off") is False  # its own effect
    clock.t += 2000
    assert fb.on_state("light.lampa1", "off", "on") is False  # long afterwards
    assert fb.on_state("light.other", "off", "on") is False  # never touched


def test_one_correction_per_action_and_unavailable_is_ignored() -> None:
    fb, audit, _mem, clock = make()
    act(audit)
    clock.t += 60
    assert fb.on_state("light.lampa1", "off", "unavailable") is False
    assert fb.on_state("light.lampa1", "off", "on") is True
    assert fb.on_state("light.lampa1", "on", "off") is False


def test_a_failing_listener_never_breaks_the_audit() -> None:
    audit = AuditLog(None)

    def boom(_rec: dict) -> None:
        raise RuntimeError

    audit.listeners.append(boom)
    assert audit.record("verified", entities=[])["event"] == "verified"


def test_agreement_needs_enough_actions() -> None:
    rows = [{"event": "user_correction"}] * 2
    assert agreement(rows, 5) is None
    got = agreement(rows, 20)
    assert got == {"actions": 20, "corrected_by_user": 2, "share": 0.9}


def test_a_player_between_songs_or_an_automation_is_not_the_user() -> None:
    fb, audit, _, clock = make()
    audit.record("verified", agent="music", tool="x.play", entities=["media_player.s"])
    act(audit)
    clock.t += 60
    assert not fb.on_state("media_player.s", "playing", "idle")
    assert not fb.on_state("light.lampa1", "off", "on", automated=True)
    assert fb.on_state("media_player.s", "playing", "paused")
    assert fb.on_state("light.lampa1", "off", "on")
