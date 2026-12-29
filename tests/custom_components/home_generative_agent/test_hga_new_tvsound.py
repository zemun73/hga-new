"""Muting the television by voice, and the music following the set's sound."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from custom_components.home_generative_agent.hga_new.music.agent import (
    tv_mute_request,
    tv_sound_request,
    tv_volume_request,
)
from custom_components.home_generative_agent.hga_new.music.tvmute import (
    TV_SOUND_ENTITY,
    TvMuter,
)
from custom_components.home_generative_agent.hga_new.tv import TvAgent, find_tv
from custom_components.home_generative_agent.hga_new.types import ExecutionOutcome

TV = "media_player.tv"
STREAMER = "media_player.streamer"


@pytest.mark.parametrize(
    "text",
    ["ugasi ton na televizoru", "iskljuci zvuk na tv", "skini ton sa televizora"],
)
def test_mute_sentences(text: str) -> None:
    assert tv_mute_request(text)
    assert not TvAgent(MagicMock()).wants(text)


@pytest.mark.parametrize(
    "text", ["ugasi televizor", "ugasi muziku", "da li je ugasen ton na tv"]
)
def test_not_mute(text: str) -> None:
    assert not tv_mute_request(text)


def test_sound_back_and_volume_still_work() -> None:
    assert tv_sound_request("ukljuci ton na televizoru")
    assert tv_sound_request("vrati ton na tv")
    assert not tv_sound_request("ukljuci televizor")
    assert tv_volume_request("pojacaj televizor") is not None


def _state(state: str, **attributes: object) -> SimpleNamespace:
    return SimpleNamespace(state=state, attributes=attributes)


def _make(streamer: str) -> tuple[TvMuter, MagicMock, dict, list]:
    player = SimpleNamespace(entity_id=STREAMER, playing=streamer == "playing")
    tv = _state("on", device_class="tv", volume_level=0.1, is_volume_muted=False)
    tv.entity_id = TV
    states = {TV: tv, STREAMER: _state(streamer)}
    hass = MagicMock()
    hass.states.async_all.return_value = [tv]
    hass.states.get.side_effect = states.get
    tasks: list = []
    hass.async_create_task.side_effect = tasks.append
    gw = MagicMock()
    gw.async_execute = AsyncMock(
        return_value=SimpleNamespace(outcome=ExecutionOutcome.EXECUTED)
    )
    adapter = MagicMock()
    adapter.players.return_value = [player]
    muter = TvMuter(hass, gw, adapter)
    muter._store = MagicMock()
    return muter, gw, states, tasks


def _change(muter: TvMuter, old: dict, new: dict) -> None:
    data = {
        "entity_id": TV,
        "old_state": _state("on", **old),
        "new_state": _state("on", **new),
    }
    muter._changed(SimpleNamespace(data=data))


@pytest.mark.asyncio
async def test_louder_pauses_and_mute_resumes() -> None:
    muter, gw, states, tasks = _make("playing")
    quiet = {"volume_level": 0.1, "is_volume_muted": False}
    _change(muter, quiet, quiet | {"volume_level": 0.12})
    await tasks.pop()
    assert gw.async_execute.await_args.args[1].service == "media_pause"
    states[STREAMER] = _state("paused")
    _change(muter, quiet, quiet | {"is_volume_muted": True})
    await tasks.pop()
    assert gw.async_execute.await_args.args[1].service == "media_play"
    assert not muter.paused


def test_quieter_does_nothing() -> None:
    muter, _, _, tasks = _make("playing")
    loud = {"volume_level": 0.2, "is_volume_muted": False}
    _change(muter, loud, loud | {"volume_level": 0.15})
    assert not tasks


@pytest.mark.asyncio
async def test_music_we_did_not_pause_stays_paused() -> None:
    muter, gw, _, _ = _make("paused")
    assert await muter.async_resume_after_tv() == 0
    gw.async_execute.assert_not_awaited()


def test_the_apps_only_entity_is_not_a_second_television() -> None:
    muter, _, _, _ = _make("playing")
    extra = _state("on", device_class="tv")
    extra.entity_id = "media_player.samsung_tv_smart"
    real = muter._hass.states.async_all.return_value[0]
    muter._hass.states.async_all.return_value = [extra, real]
    assert muter._tvs() == [TV]
    assert find_tv(muter._hass) is real


@pytest.mark.asyncio
async def test_the_mute_goes_through_the_view_that_shows_it_at_once() -> None:
    muter, gw, states, _ = _make("playing")
    states[TV_SOUND_ENTITY] = _state("idle", volume_level=0.15, is_volume_muted=False)
    await muter.async_mute()
    call = gw.async_execute.await_args.args[1]
    assert (call.service, call.entity_ids) == ("volume_mute", [TV_SOUND_ENTITY])
    assert muter.muted[TV].volume == 0.15
    states[TV_SOUND_ENTITY] = _state("idle", volume_level=0.15, is_volume_muted=True)
    await muter.async_restore()
    call = gw.async_execute.await_args.args[1]
    assert call.entity_ids == [TV_SOUND_ENTITY]
    assert call.data == {"is_volume_muted": False}
    assert not muter.muted
