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
