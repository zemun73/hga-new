"""
Rescue a stuttering stream: open it again at the same second.

Now and then one connection to the streamer goes bad and the song stops and
starts until it is played again from the beginning (2026-12-29: 29 seconds lost
in one song, none once it was restarted). What the user did by hand is done
here: when the streamer's own position keeps falling behind the clock, the song
is opened again where it was. That costs one gap of about two seconds, so it is
only done while the trouble lasts, and only a few times in ten minutes.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from datetime import timedelta
from typing import TYPE_CHECKING, Any

from homeassistant.helpers.event import async_track_time_interval
from homeassistant.util import dt as dt_util

from ..devices import dev  # noqa: TID252
from ..types import ExecutionOutcome, ToolCall, new_task_id  # noqa: TID252
from .playback import AGENT, DEFAULT_PLAYER

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.core import HomeAssistant

    from ..gateway import AuditLog, ToolGateway  # noqa: TID252

LOGGER = logging.getLogger(__name__)

# The streamer's own view: the only one that says where the sound really is.
STREAMER = dev("media_player.dnevna_soba_kembridz_strimer")
BUDGET_POOL = "stream-rescue"
BUDGET_POOL_LIMIT = 12
EVERY = timedelta(seconds=2)
WINDOW_S = 45.0
LOST_S = 4.0  # this much lost within the window is trouble
RECENT_S = 15.0
RECENT_LOST_S = 1.5  # and it is still going on
END_S = 15.0  # near the end the next song brings a new connection anyway
SETTLE_S = 20.0  # after a rescue the new stream must have started by then
MAX_RESCUES = 3
PER_S = 600.0


class StreamRescue:
    """Compares the streamer's position with the clock while music plays."""

    def __init__(
        self,
        hass: HomeAssistant,
        gateway: ToolGateway,
        audit: AuditLog,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Start with no stream known."""
        self._hass = hass
        self._gw = gateway
        self._audit = audit
        self._clock = clock
        self._samples: deque[tuple[float, float]] = deque()  # when, position
        self._title: str | None = None
        self._offset = 0.0  # where in the song this stream began
        self._rescued: deque[float] = deque()
        self._waiting: float | None = None  # a rescue whose stream has not begun
        self._blind = False  # the position did not follow a rescue: not trusted
        self._unsub: Callable[[], None] | None = None

    def async_start(self) -> None:
        """Look every two seconds."""

        async def _tick(_: Any) -> None:
            await self.async_check()

        self._unsub = async_track_time_interval(
            self._hass, _tick, EVERY, cancel_on_shutdown=True
        )

    def async_stop(self) -> None:
        """Stop looking."""
        if self._unsub is not None:
            self._unsub()
            self._unsub = None

    def _song_position(self) -> float | None:
        """Return where in the song Music Assistant believes it is."""
        st = self._hass.states.get(DEFAULT_PLAYER)
        at = st.attributes.get("media_position_updated_at") if st else None
        pos = st.attributes.get("media_position") if st else None
        if at is None or pos is None:
            return None
        return float(pos) + (dt_util.utcnow() - at).total_seconds()

    def _lost(self, span: float) -> float:
        """Return the seconds of sound missing in the last ``span`` seconds."""
        now, here = self._samples[-1]
        start = next(s for s in self._samples if now - s[0] <= span)
        return (now - start[0]) - (here - start[1])

    def _forget(self) -> None:
        self._samples.clear()
        self._title = None

    async def async_check(self) -> bool:
        """Take one sample; return whether the stream was opened again."""
        box = self._hass.states.get(STREAMER)
        player = self._hass.states.get(DEFAULT_PLAYER)
        length = player.attributes.get("media_duration") if player else None
        if (
            box is None
            or player is None
            or player.state != "playing"
            or box.state not in ("playing", "on")  # "on" is the streamer buffering
            or not length  # a radio station cannot be opened at a second
        ):
            self._forget()
            return False
        now = self._clock()
        pos = float(box.attributes.get("media_position") or 0)
        title = player.attributes.get("media_title")
        if (
            not self._samples
            or title != self._title
            or pos < self._samples[-1][1]
            or pos - self._samples[-1][1] > now - self._samples[-1][0] + 3
        ):
            return self._begin(now, pos, title, playing=box.state == "playing")
        self._samples.append((now, pos))
        while now - self._samples[0][0] > WINDOW_S:
            self._samples.popleft()
        if self._waiting is not None:
            if now - self._waiting > SETTLE_S:
                self._waiting, self._blind = None, True
            return False
        if (
            self._blind
            or self._lost(WINDOW_S) < LOST_S
            or self._lost(RECENT_S) < RECENT_LOST_S
        ):
            return False
        return await self._rescue(now, self._offset + pos, float(length))

    def _begin(
        self, now: float, pos: float, title: str | None, *, playing: bool
    ) -> bool:
        """Take a new stream (or a new song) as the starting point."""
        self._forget()
        if not playing:
            return False  # still filling its buffer before the first sound
        song = self._song_position()
        self._offset = max(0.0, song - pos) if song is not None else 0.0
        self._samples.append((now, pos))
        self._title = title
        self._waiting, self._blind = None, False
        return False

    async def _rescue(self, now: float, target: float, length: float) -> bool:
        while self._rescued and now - self._rescued[0] > PER_S:
            self._rescued.popleft()
        if length - target < END_S or len(self._rescued) >= MAX_RESCUES:
            return False
        lost = round(self._lost(WINDOW_S), 1)
        self._rescued.append(now)
        self._waiting = now
        res = await self._gw.async_execute(
            AGENT,
            ToolCall(
                "media_player",
                "media_seek",
                [DEFAULT_PLAYER],
                {"seek_position": round(target)},
                task_id=new_task_id(),
                reason=f"muzika zastajkuje ({lost:g} s): ista sekunda, nova veza",
                origin=BUDGET_POOL,
                budget_pool=BUDGET_POOL,
            ),
        )
        self._audit.record(
            "stream_rescue",
            agent=AGENT.agent_id,
            title=self._title,
            second=round(target),
            lost_s=lost,
            result=res.outcome.value,
        )
        LOGGER.warning(
            "The streamer lost %s s of %s; opened again at %s s (%s)",
            lost,
            self._title,
            round(target),
            res.outcome.value,
        )
        return res.outcome in (ExecutionOutcome.VERIFIED, ExecutionOutcome.EXECUTED)


__all__ = ["BUDGET_POOL", "BUDGET_POOL_LIMIT", "StreamRescue"]
