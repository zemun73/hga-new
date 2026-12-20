# ruff: noqa: S101
"""The television is muted while the music plays and restored after."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from custom_components.home_generative_agent.hga_new.music import tvmute as mod
from custom_components.home_generative_agent.hga_new.music.tvmute import TvMuter
from custom_components.home_generative_agent.hga_new.types import ExecutionOutcome

TV = "media_player.tv"


def _make(
    *, muted: bool = False, state: str = "on"
) -> tuple[TvMuter, MagicMock, SimpleNamespace]:
    st = SimpleNamespace(
        entity_id=TV,
        state=state,
        attributes={
            "device_class": "tv",
            "volume_level": 0.3,
            "is_volume_muted": muted,
        },
    )
    hass = MagicMock()
    hass.states.async_all.return_value = [st]
    hass.states.get.return_value = st
    gw = MagicMock()
    gw.async_execute = AsyncMock(
        return_value=SimpleNamespace(outcome=ExecutionOutcome.EXECUTED)
    )
    adapter = MagicMock()
    muter = TvMuter(hass, gw, adapter)
    muter._store = MagicMock()
    return muter, gw, st


@pytest.mark.asyncio
async def test_mute_then_restore(monkeypatch: pytest.MonkeyPatch) -> None:
    """Muted when the music starts, unmuted when it has stopped."""
    m, gw, st = _make()
    await m.async_mute()
    assert m.muted[TV].volume == 0.3
    assert gw.async_execute.await_args.args[1].data == {"is_volume_muted": True}
    st.attributes["is_volume_muted"] = True
    monkeypatch.setattr(mod, "VERIFY_WAIT_S", 0)
    await m.async_restore()
    assert not m.muted
    assert gw.async_execute.await_args.args[1].data == {"is_volume_muted": False}


@pytest.mark.asyncio
async def test_already_muted_is_left_alone() -> None:
    """A set that is muted already is not touched."""
    m, gw, _ = _make(muted=True)
    await m.async_mute()
    assert not m.muted
    gw.async_execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_off_tv_is_left_alone() -> None:
    """A set that is not on is not touched."""
    m, gw, _ = _make(state="idle")
    await m.async_mute()
    gw.async_execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_restored_tv_is_remembered_across_a_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What was muted before a restart is given back, not stranded."""
    m, gw, _ = _make(muted=True)
    m.muted[TV] = mod.Muted(0.3)  # loaded from the store after a restart
    monkeypatch.setattr(mod, "VERIFY_WAIT_S", 0)
    await m.async_restore()
    assert not m.muted
    assert gw.async_execute.await_args.args[1].data == {"is_volume_muted": False}


# --- mute as soon as the music is asked for ------------------------------------


def _event(eid: str, old: str | None, new: str) -> MagicMock:
    ev = MagicMock()
    ev.data = {
        "entity_id": eid,
        "old_state": None if old is None else SimpleNamespace(state=old),
        "new_state": SimpleNamespace(state=new),
    }
    return ev


def _wired(*, playing: bool = False) -> tuple[TvMuter, MagicMock]:
    m, _gw, _st = _make()
    m._hass.async_create_task = MagicMock(side_effect=lambda c: c.close())
    m._adapter.players.return_value = [
        SimpleNamespace(entity_id="media_player.strimer", playing=playing)
    ]
    return m, m._hass.async_create_task


def test_a_music_script_starting_mutes_the_tv() -> None:
    """The streamer needs ~40 s to wake up: mute when the script starts."""
    m, spawn = _wired()
    m._changed(_event("script.pusti_iz_biblioteke", "off", "on"))
    spawn.assert_called_once()
    assert m._starting_until > 0


def test_a_music_script_finishing_does_not_mute() -> None:
    """Only the start counts, not the script going back to off."""
    m, spawn = _wired()
    m._changed(_event("script.pusti_zanr", "on", "off"))
    spawn.assert_not_called()


def test_other_scripts_are_ignored() -> None:
    """A script that does not start music leaves the television alone."""
    m, spawn = _wired()
    m._changed(_event("script.ugasi_muziku", "off", "on"))
    spawn.assert_not_called()


def test_buffering_counts_as_music_starting() -> None:
    """A player that starts buffering is about to play."""
    m, spawn = _wired()
    m._changed(_event("media_player.strimer", "idle", "buffering"))
    spawn.assert_called_once()


def test_buffering_then_playing_mutes_once() -> None:
    """The step from buffering to playing is not a second start."""
    m, spawn = _wired()
    m._changed(_event("media_player.strimer", "buffering", "playing"))
    spawn.assert_not_called()


def test_a_waking_streamer_is_not_taken_for_silence() -> None:
    """While a music script waits for the first sound the sound is not given back."""
    m, spawn = _wired()
    m.muted[TV] = mod.Muted(0.3)
    m._changed(_event("script.pusti_muziku", "off", "on"))
    spawn.reset_mock()
    for _ in range(5):
        m._tick(None)
    spawn.assert_not_called()
    assert m.muted


def test_silence_after_the_grace_gives_the_sound_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the music never starts, the television is not left muted for good."""
    m, spawn = _wired()
    m.muted[TV] = mod.Muted(0.3)
    m._starting_until = 0.0
    m._quiet_since = -100.0
    monkeypatch.setattr(mod.time, "monotonic", lambda: 100.0)
    m._tick(None)
    spawn.assert_called_once()


@pytest.mark.asyncio
async def test_asked_for_sound_a_set_we_did_not_mute_is_unmuted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A mute left over from before ("pusti televizor") is lifted all the same."""
    m, gw, st = _make(muted=True)
    st.attributes["volume_level"] = 0.1
    monkeypatch.setattr(mod, "VERIFY_WAIT_S", 0)

    async def execute(_agent: str, call: object) -> SimpleNamespace:
        if call.data.get("is_volume_muted") is False:  # type: ignore[attr-defined]
            st.attributes["is_volume_muted"] = False
        if "volume_level" in call.data:  # type: ignore[attr-defined]
            st.attributes["volume_level"] = call.data["volume_level"]  # type: ignore[attr-defined]
        return SimpleNamespace(outcome=ExecutionOutcome.EXECUTED)

    gw.async_execute = AsyncMock(side_effect=execute)
    now = await m.async_tv_sound()
    assert now == mod.SOUND_MIN
    assert st.attributes["is_volume_muted"] is False


@pytest.mark.asyncio
async def test_asked_for_sound_reports_failure_when_it_stays_muted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nothing is claimed when the set did not unmute."""
    m, gw, _ = _make(muted=True)
    monkeypatch.setattr(mod, "VERIFY_WAIT_S", 0)
    gw.async_execute = AsyncMock(
        return_value=SimpleNamespace(outcome=ExecutionOutcome.EXECUTED)
    )
    assert await m.async_tv_sound() is None
