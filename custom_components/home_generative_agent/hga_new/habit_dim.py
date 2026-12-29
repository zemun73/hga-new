"""
The evening dim: after five matching evenings the lamps go down by themselves.

When you lower the living room lamps in the evening, the brain remembers the
time and the levels (one record per evening). Five evenings on different days
with nearly the same time and levels make a habit; from then on the lamps are
lowered to those levels at that time, once an evening, only when somebody is
home and only for lamps the brain owns and that nobody touched lately. Raising
them again within half an hour counts as "no": two of those pause the habit
for two weeks. Every command goes through the Tool Gateway (agent ``lights``).
"""

from __future__ import annotations

import logging
import statistics
from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING, Any

from homeassistant.const import EVENT_STATE_CHANGED
from homeassistant.core import EventStateChangedData, callback
from homeassistant.helpers.event import async_call_later, async_track_time_interval
from homeassistant.util import dt as dt_util

from .devices import dev
from .environment.lights import AGENT, BUDGET_POOL
from .home import still_home
from .types import ExecutionOutcome, ToolCall, new_task_id

if TYPE_CHECKING:
    from collections.abc import Callable
    from datetime import datetime

    from homeassistant.core import Event, HomeAssistant

    from .gateway import AuditLog, ToolGateway
    from .memory import MemoryStore

LOGGER = logging.getLogger(__name__)

LAMPS = (dev("light.lampa1"), dev("light.lampa2"), dev("light.lampa_3"))
NEED = 5  # matching evenings that make a habit
WINDOW_DAYS = 21
TIME_SPREAD_MIN = 45  # how far apart the evenings' times may be
LEVEL_SPREAD = 12  # percent
EVENING_FROM = 19 * 60
EVENING_TO = 23 * 60 + 30
MIN_DROP = 8  # percent a lamp must go down to count as dimming
SESSION_S = 180.0  # changes this close together are one dimming
DAY_S = 86400.0
TAG = "habit:dim"
TAG_NO = "habit:dim:no"
HOLD_S = 1800.0  # nobody touched the lamp for this long
LATE_MIN = 10  # minutes after the usual time it may still act
SOURCE = "evening dim"
PAUSE_DAYS = 14
INTERVAL = timedelta(minutes=1)


@callback
def _is_lamp_event(data: Any) -> bool:
    """Return whether a state change is one of the lamps (a callback, as HA needs)."""
    return data.get("entity_id") in LAMPS


@dataclass(frozen=True)
class Habit:
    """The usual evening: a time of day and a level for each lamp."""

    minute: int
    levels: dict[str, int]


def find_habit(sessions: list[dict[str, Any]], now_ts: float) -> Habit | None:
    """Return the habit the recent evenings make, or None."""
    recent = [
        s
        for s in sessions
        if 0 <= now_ts - float(s.get("ts") or 0) <= WINDOW_DAYS * DAY_S
    ]
    by_day: dict[str, dict[str, Any]] = {}
    for s in sorted(recent, key=lambda x: float(x.get("ts") or 0)):
        by_day.setdefault(str(s.get("day")), s)  # the first dimming of a day
    days = sorted(by_day.values(), key=lambda x: float(x["ts"]), reverse=True)
    if len(days) < NEED:
        return None
    mid = statistics.median(int(s["minute"]) for s in days)
    near = [s for s in days if abs(int(s["minute"]) - mid) <= TIME_SPREAD_MIN]
    if len(near) < NEED:
        return None
    levels: dict[str, int] = {}
    for eid in LAMPS:
        vals = [int(s["levels"][eid]) for s in near if eid in s["levels"]]
        if len(vals) < NEED:
            continue
        centre = statistics.median(vals)
        if sum(abs(v - centre) <= LEVEL_SPREAD for v in vals) >= NEED:
            levels[eid] = round(centre)
    if not levels:
        return None
    return Habit(round(statistics.median(int(s["minute"]) for s in near)), levels)


def is_due(habit: Habit, minute_now: int) -> bool:
    """Return whether the usual time has come (and is not long gone)."""
    return habit.minute - 5 <= minute_now <= habit.minute + LATE_MIN


class EveningDim:
    """Learns the evening dimming and, after five matching evenings, does it."""

    def __init__(
        self,
        hass: HomeAssistant,
        gateway: ToolGateway,
        audit: AuditLog,
        memory: MemoryStore | None,
        wall: Callable[[], float] | None = None,
    ) -> None:
        """Bind to the home; ``wall`` is replaceable for tests."""
        self._hass = hass
        self._gw = gateway
        self._audit = audit
        self._memory = memory
        self._wall = wall or (lambda: dt_util.utcnow().timestamp())
        self._unsubs: list[Callable[[], None]] = []
        self._pending: dict[str, int] = {}
        self._close: Callable[[], None] | None = None
        self._acted: dict[str, float] = {}
        self._touched: dict[str, float] = {}
        self._done_day: str | None = None
        self._dimmed_at: float | None = None
        self.last: dict[str, Any] | None = None

    # -- lifecycle -----------------------------------------------------------

    def async_start(self) -> None:
        """Watch the lamps and look at the clock every minute."""

        async def _tick(_: Any) -> None:
            await self.async_check()

        self._unsubs.append(async_track_time_interval(self._hass, _tick, INTERVAL))
        self._unsubs.append(
            self._hass.bus.async_listen(
                EVENT_STATE_CHANGED,
                self._lamp_changed,
                event_filter=_is_lamp_event,
            )
        )

    def async_stop(self) -> None:
        """Stop the timers and the listeners."""
        if self._close is not None:
            self._close()
            self._close = None
        while self._unsubs:
            self._unsubs.pop()()

    # -- learning --------------------------------------------------------------

    @staticmethod
    def _pct(state: Any) -> int | None:
        if state is None or state.state != "on":
            return None
        raw = state.attributes.get("brightness")
        return None if raw is None else max(1, min(100, round(float(raw) / 2.55)))

    @callback
    def _lamp_changed(self, event: Event[EventStateChangedData]) -> None:
        eid = event.data.get("entity_id", "")
        old, new = event.data.get("old_state"), event.data.get("new_state")
        now = self._wall()
        acted = self._acted.get(eid)
        if acted is not None and 0 <= now - acted < 15:  # noqa: PLR2004
            return  # our own command
        if new is None or old is None or old.state not in ("on", "off"):
            return
        self._touched[eid] = now
        before, after = self._pct(old), self._pct(new)
        if before is not None and after is not None and after >= before + MIN_DROP:
            self._raised(now)  # somebody put the light back up
        local = dt_util.as_local(dt_util.utc_from_timestamp(now))
        minute = local.hour * 60 + local.minute
        if not EVENING_FROM <= minute <= EVENING_TO:
            return
        if before is not None and after is not None and after <= before - MIN_DROP:
            self._pending[eid] = after
            if self._close is not None:
                self._close()
            self._close = async_call_later(self._hass, SESSION_S, self._finish)

    @callback
    def _finish(self, _: Any) -> None:
        """Close one dimming: keep the levels of all lamps that are on."""
        self._close = None
        pending, self._pending = self._pending, {}
        if not pending or self._memory is None:
            return
        levels = dict(pending)
        for eid in LAMPS:
            pct = self._pct(self._hass.states.get(eid))
            if eid not in levels and pct is not None:
                levels[eid] = pct
        now = self._wall()
        local = dt_util.as_local(dt_util.utc_from_timestamp(now))
        day = local.date().isoformat()
        if any(i.data.get("day") == day for i in self._memory.peek(["habit", TAG])):
            return  # one dimming a day counts
        self._memory.remember(
            "procedural",
            f"navika: u {local:%H:%M} spustio svetla {levels}",
            source=f"{SOURCE} (posmatrano: ručno spuštanje)",
            tags=["habit", TAG],
            data={
                "ts": now,
                "day": day,
                "minute": local.hour * 60 + local.minute,
                "levels": levels,
            },
            confidence=0.7,
        )

    def _raised(self, now: float) -> None:
        """Count a "no": the lamps went back up soon after our dimming."""
        at = self._dimmed_at
        if at is None or not 0 <= now - at < HOLD_S or self._memory is None:
            return
        self._dimmed_at = None
        self._memory.remember(
            "episodic",
            "navika odbijena: svetla vraćena gore posle mog spuštanja",
            source=f"{SOURCE} (posmatrano)",
            tags=["habit", TAG_NO],
            data={"ts": now},
            confidence=0.8,
        )

    # -- acting ----------------------------------------------------------------

    def habit(self) -> Habit | None:
        """Return the current habit (none while it is paused)."""
        if self._memory is None:
            return None
        now = self._wall()
        no = [
            float(i.data.get("ts") or 0)
            for i in self._memory.peek(["habit", TAG_NO])
            if now - float(i.data.get("ts") or 0) < PAUSE_DAYS * DAY_S
        ]
        if len(no) >= 2:  # noqa: PLR2004
            return None
        sessions = [dict(i.data) for i in self._memory.peek(["habit", TAG])]
        return find_habit(sessions, now)

    def _owned(self, eid: str) -> bool:
        obj = eid.split(".", 1)[1]
        flag = self._hass.states.get(f"input_boolean.hga_preuzima_light_{obj}")
        lease = self._hass.states.get(f"input_boolean.hga_manual_lease_{obj}")
        return bool(flag and flag.state == "on" and not (lease and lease.state == "on"))

    def _somebody_home(self) -> bool:
        return any(still_home(s) for s in self._hass.states.async_all("person"))

    async def async_check(self, now: datetime | None = None) -> dict[str, str]:
        """Dim at the usual time, once an evening; return what happened per lamp."""
        local = now or dt_util.now()
        day = local.date().isoformat()
        habit = self.habit()
        if habit is None or self._done_day == day:
            return {}
        if not is_due(habit, local.hour * 60 + local.minute) or not (
            self._somebody_home()
        ):
            return {}
        wall = self._wall()
        task = new_task_id()
        results: dict[str, str] = {}
        for eid, target in habit.levels.items():
            current = self._pct(self._hass.states.get(eid))
            if current is None or current < target + MIN_DROP:
                continue
            touched = self._touched.get(eid)
            if not self._owned(eid) or (
                touched is not None and 0 <= wall - touched < HOLD_S
            ):
                continue
            self._acted[eid] = wall
            out = await self._gw.async_execute(
                AGENT,
                ToolCall(
                    "light",
                    "turn_on",
                    [eid],
                    data={"brightness_pct": target, "transition": 20},
                    task_id=task,
                    reason=f"večernje spuštanje po navici ({habit.minute // 60}:"
                    f"{habit.minute % 60:02d})",
                    budget_pool=BUDGET_POOL,
                ),
            )
            results[eid] = out.outcome.value
        self._done_day = day
        if any(
            v in (ExecutionOutcome.VERIFIED.value, ExecutionOutcome.EXECUTED.value)
            for v in results.values()
        ):
            self._dimmed_at = wall
            self.last = {"at": local.isoformat(), "results": results}
            self._audit.record("habit_dim", levels=habit.levels, results=results)
        return results
