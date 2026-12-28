"""
Lower the music when the phone rings, and bring it back after the call.

When the phone's call state goes to ``ringing`` (or ``offhook``: a call you
make or have answered), every player that is playing gets half of its current
volume over about one second. When the call ends (the state is ``idle``
again) each one goes back to the volume it had, over about one second, but
only if nobody touched its volume meanwhile: a level you set by hand during
the call is yours and is left alone.

Every volume change is a Tool Gateway call (permissions, kill switch, audit),
never a direct service call. The Gateway checks each step, so a step takes the
time of that check on top of the pause between steps; the change is a few
steps, not a smooth curve, which also keeps it small in the hourly budget.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from homeassistant.core import Event, EventStateChangedData, callback
from homeassistant.helpers.event import async_track_state_change_event

from ..devices import dev  # noqa: TID252
from ..types import ExecutionOutcome, ToolCall, new_task_id  # noqa: TID252
from .playback import AGENT

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.core import HomeAssistant

    from ..gateway.gateway import ToolGateway  # noqa: TID252
    from .adapter import MusicAssistantAdapter

LOGGER = logging.getLogger(__name__)

PHONE_SENSOR = dev("sensor.24_ultra_phone_state")
IN_CALL = {"ringing", "offhook"}
FACTOR = 0.5  # half of the volume the music had
SECONDS = 1.0  # the whole change, from the first moment to the last step
STEPS = 3  # volume changes per change (each one is a budgeted Gateway call)
TOLERANCE = 0.05  # how far from our own level counts as "you changed it"
BUDGET_POOL = "call-ducking"  # its own hourly budget (set in the runtime)
BUDGET_POOL_LIMIT = 150  # 3 steps x 2 players x 2 ways x ~12 calls an hour
MIN_LEVEL = 0.02  # below this there is nothing audible to lower
# A player rounds its volume (0.17 is read back as 0.16) and reports it late, so
# the level it reads right after a call is not always the level it had before.
# The level we restored it to is remembered and used as "the volume it had" when
# the next call comes, instead of a slightly lower reading, or the music would
# creep down a little with every call.
NEAR = 0.025  # a reading this close to what we restored is the same volume
NEAR_TTL_S = 6 * 3600.0
FRESH_TTL_S = 120.0  # right after a restore a lower reading is still catching up
VERIFY_WAIT_S = 1.0  # let the player report its volume before checking it
VERIFY_TOLERANCE = 0.015


@dataclass(slots=True)
class Ducked:
    """A player we lowered: the volume it had and the level we last set."""

    original: float
    target: float


class CallDucker:
    """Watches the phone's call state and lowers/restores the music."""

    def __init__(  # noqa: PLR0913
        self,
        hass: HomeAssistant,
        gateway: ToolGateway,
        adapter: MusicAssistantAdapter,
        *,
        sensor: str = PHONE_SENSOR,
        factor: float = FACTOR,
        seconds: float = SECONDS,
        steps: int = STEPS,
        verify_wait: float = VERIFY_WAIT_S,
    ) -> None:
        """Bind to the phone sensor, the Gateway and the players."""
        self._hass = hass
        self._gw = gateway
        self._adapter = adapter
        self.sensor = sensor
        self.factor = factor
        self.seconds = seconds
        self.steps = max(1, steps)
        self.verify_wait = verify_wait
        self.ducked: dict[str, Ducked] = {}
        self._restored_to: dict[str, tuple[float, float]] = {}
        self.counters = {
            "lowered": 0,
            "restored": 0,
            "left_alone": 0,
            "corrected": 0,
            "failed": 0,
        }
        self.listeners: list[Callable[[], None]] = []
        self._unsub: Callable[[], None] | None = None
        self._lock = asyncio.Lock()

    def async_start(self) -> None:
        """Listen to the phone's call state."""
        self._unsub = async_track_state_change_event(
            self._hass, [self.sensor], self._changed
        )

    def async_stop(self) -> None:
        """Stop listening."""
        if self._unsub is not None:
            self._unsub()
            self._unsub = None

    def status(self) -> dict[str, Any]:
        """Return what the ducker is doing, for the status sensor."""
        st = self._hass.states.get(self.sensor)
        return {
            "sensor": self.sensor,
            "phone_state": st.state if st else None,
            "lowered": {
                eid: {"original": d.original, "now": d.target}
                for eid, d in self.ducked.items()
            },
            "counters": dict(self.counters),
        }

    @callback
    def _changed(self, event: Event[EventStateChangedData]) -> None:
        new = event.data.get("new_state")
        old = event.data.get("old_state")
        if new is None:
            return
        now, before = new.state, (old.state if old else None)
        if now in IN_CALL and before not in IN_CALL:
            self._hass.async_create_task(self.async_lower())
        elif now == "idle" and self.ducked:
            self._hass.async_create_task(self.async_restore())

    def _volume(self, entity_id: str) -> float | None:
        st = self._hass.states.get(entity_id)
        if st is None:
            return None
        try:
            return float(cast("float", st.attributes.get("volume_level")))
        except (TypeError, ValueError):
            return None

    def _original(self, entity_id: str, reading: float) -> float:
        """Return the volume the player really had (see NEAR / FRESH_TTL_S)."""
        mem = self._restored_to.get(entity_id)
        if mem is None:
            return reading
        level, at = mem
        age = time.monotonic() - at
        if abs(reading - level) <= NEAR and age < NEAR_TTL_S:
            return level
        if reading < level and age < FRESH_TTL_S:
            return level
        return reading

    async def _set(self, entity_id: str, level: float) -> bool:
        call = ToolCall(
            "media_player",
            "volume_set",
            [entity_id],
            {"volume_level": round(level, 3)},
            task_id=new_task_id(),
            reason="muzika: glasnoća zbog telefonskog poziva",
            origin="call-ducking",
            budget_pool=BUDGET_POOL,
        )
        res = await self._gw.async_execute(AGENT, call)
        return res.outcome in (ExecutionOutcome.VERIFIED, ExecutionOutcome.EXECUTED)

    async def _ramp(self, entity_id: str, start: float, end: float) -> bool:
        """
        Move the volume from ``start`` to ``end`` in ``steps`` steps.

        The steps are laid out on the clock: step ``k`` is due ``k / steps`` of
        ``seconds`` after the start, so the last one lands ``seconds`` (one
        second) after the change began, however long the Gateway checks take.
        """
        loop = asyncio.get_running_loop()
        began = loop.time()
        for k in range(1, self.steps + 1):
            wait = began + self.seconds * k / self.steps - loop.time()
            if wait > 0:
                await asyncio.sleep(wait)
            level = start + (end - start) * k / self.steps
            if not await self._set(entity_id, level):
                self.counters["failed"] += 1
                return False
            if (d := self.ducked.get(entity_id)) is not None:
                d.target = level
        return True

    async def async_lower(self) -> None:
        """Lower every player that is playing now."""
        async with self._lock:
            jobs = []
            for player in self._adapter.players():
                eid = player.entity_id
                vol = self._volume(eid)
                if (
                    not player.playing
                    or eid in self.ducked
                    or vol is None
                    or vol < MIN_LEVEL
                ):
                    continue
                orig = self._original(eid, vol)
                self.ducked[eid] = Ducked(orig, vol)
                jobs.append((eid, vol, orig))
            results = await asyncio.gather(
                *(self._ramp(eid, vol, orig * self.factor) for eid, vol, orig in jobs)
            )
            for (eid, vol, _), ok in zip(jobs, results, strict=True):
                d = self.ducked.get(eid)
                if d is not None and abs(d.target - vol) < 1e-6:  # noqa: PLR2004
                    del self.ducked[eid]  # nothing was changed
                elif ok:
                    self.counters["lowered"] += 1
            self._notify()

    async def async_restore(self) -> None:
        """Give every lowered player its volume back (unless you changed it)."""
        async with self._lock:
            jobs = []
            for eid, d in list(self.ducked.items()):
                cur = self._volume(eid)
                if cur is None or abs(cur - d.target) > TOLERANCE:
                    self.counters["left_alone"] += 1  # you set it yourself
                    del self.ducked[eid]
                    self._restored_to.pop(eid, None)
                    continue
                jobs.append((eid, cur, d.original))
            results = await asyncio.gather(
                *(self._ramp(eid, cur, orig) for eid, cur, orig in jobs)
            )
            for (eid, _, orig), ok in zip(jobs, results, strict=True):
                self.ducked.pop(eid, None)
                if ok:
                    self.counters["restored"] += 1
                    await self._verify(eid, orig)
                    self._restored_to[eid] = (orig, time.monotonic())
            self._notify()

    async def _verify(self, entity_id: str, wanted: float) -> None:
        """Check the player really got its volume back; set it once more if not."""
        if self.verify_wait > 0:
            await asyncio.sleep(self.verify_wait)
        cur = self._volume(entity_id)
        if cur is not None and abs(cur - wanted) > VERIFY_TOLERANCE:
            if await self._set(entity_id, wanted):
                self.counters["corrected"] += 1
            else:
                self.counters["failed"] += 1

    def _notify(self) -> None:
        for fn in self.listeners:
            fn()
