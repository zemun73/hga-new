"""A stuttering stream is opened again at the same second, and only then."""

from __future__ import annotations

from datetime import timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from homeassistant.util import dt as dt_util

from custom_components.home_generative_agent.hga_new.music.playback import (
    DEFAULT_PLAYER,
)
from custom_components.home_generative_agent.hga_new.music.rescue import (
    STREAMER,
    StreamRescue,
)
from custom_components.home_generative_agent.hga_new.types import ExecutionOutcome


class Room:
    """A streamer whose sound can be made to run slower than the clock."""

    def __init__(self, hass, freezer) -> None:
        """Start a song of 300 s at its beginning."""
        self.hass, self.freezer = hass, freezer
        self.t = 0.0
        self.gw = MagicMock()
        self.gw.async_execute = AsyncMock(
            return_value=SimpleNamespace(outcome=ExecutionOutcome.EXECUTED)
        )
        self.rescue = StreamRescue(hass, self.gw, MagicMock(), clock=lambda: self.t)
        self.pos = 0.0
        self.song(0)

    def song(self, second: float, title: str = "A", length: float | None = 300) -> None:
        """Music Assistant opens a stream at ``second``."""
        self.pos = 0.0
        self.hass.states.async_set(
            DEFAULT_PLAYER,
            "playing",
            {
                "media_title": title,
                "media_duration": length,
                "media_position": second,
                "media_position_updated_at": dt_util.utcnow(),
            },
        )

    async def play(self, seconds: float, speed: float = 1.0, state="playing") -> int:
        """Let time pass; return how many times the stream was opened again."""
        done = 0
        for _ in range(int(seconds / 2)):
            self.t += 2
            self.freezer.tick(timedelta(seconds=2))
            self.pos += 2 * speed
            self.hass.states.async_set(
                STREAMER, state, {"media_position": int(self.pos)}
            )
            done += await self.rescue.async_check()
        return done

    def call(self) -> Any:
        """Return the last call."""
        return self.gw.async_execute.await_args.args[1]


async def test_clean_music_is_left_alone(hass, freezer) -> None:
    room = Room(hass, freezer)
    assert await room.play(280) == 0


async def test_a_stutter_opens_the_song_again_where_it_was(hass, freezer) -> None:
    room = Room(hass, freezer)
    await room.play(60)
    while not await room.play(2, speed=0.8):
        assert room.t < 120
    assert room.call().service == "media_seek"
    second = room.call().data["seek_position"]
    assert abs(second - room.pos) <= 2
    room.song(second)
    assert await room.play(100) == 0  # the new connection is clean
    while not await room.play(2, speed=0.8):
        assert room.t < 300
    # counted from the start of the song, not of the second stream
    assert abs(room.call().data["seek_position"] - (second + room.pos)) <= 3


@pytest.mark.parametrize("state", ["playing", "on"])
async def test_a_full_stop_is_noticed(hass, freezer, state: str) -> None:
    room = Room(hass, freezer)
    await room.play(30)
    assert await room.play(10, speed=0, state=state) == 1


async def test_a_short_hitch_that_is_over_is_not_made_longer(hass, freezer) -> None:
    room = Room(hass, freezer)
    await room.play(30)
    assert await room.play(2, speed=0) == 0
    assert await room.play(60) == 0


async def test_a_position_that_ignores_the_rescue_is_not_trusted(hass, freezer) -> None:
    room = Room(hass, freezer)
    await room.play(30)
    assert await room.play(120, speed=0) == 1


async def test_radio_the_end_and_a_pause_are_left_alone(hass, freezer) -> None:
    room = Room(hass, freezer)
    room.song(0, length=None)
    assert await room.play(60, speed=0.5) == 0
    room.song(270)
    assert await room.play(30, speed=0.3) in (0, 1)
    room.gw.async_execute.reset_mock()
    room.song(287, title="B")
    assert await room.play(40, speed=0.1) == 0
    hass.states.async_set(DEFAULT_PLAYER, "paused", {"media_duration": 300})
    assert await room.play(60, speed=0) == 0


async def test_only_a_few_rescues_in_ten_minutes(hass, freezer) -> None:
    room = Room(hass, freezer)
    total = 0
    for n in range(8):
        room.song(0, title=str(n))
        total += await room.play(60, speed=0.6)
    assert total == 3
