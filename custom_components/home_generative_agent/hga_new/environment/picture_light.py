"""
Picture light in the living room, run by the brain.

The brain switches it on at dusk and off at midnight, and explains why.
It replaces the old automation "Svetlo slike - zalazak sunca i ponoć", which
stepped aside whenever the brain owned the light, so nothing switched it on.

What decides (as the user chose, 2026-12-10):

* ON from one hour before sunset, or earlier when the living room is dark (the
  Echo Show 5 light sensor under 10 lx for two minutes), if somebody is home;
  never between midnight and 07:00;
* OFF at midnight;
* OFF by day too (2026-12-14): from 07:00 until one hour before sunset, when
  the Echo Show sensor stays above 40 lx for five minutes;
* switched off by hand or voice in the evening: stays off until morning;
  any other change by hand is left alone for 30 minutes (until 06:00 when it
  happens at night);
* the ownership flag, the manual lease and the Gateway are checked every time.
"""

from __future__ import annotations

import datetime as dt
import logging
import random
import time
from dataclasses import dataclass, field
from datetime import timedelta
from typing import TYPE_CHECKING, Any

from homeassistant.const import EVENT_STATE_CHANGED
from homeassistant.core import EventStateChangedData, callback
from homeassistant.helpers import sun as sun_helper
from homeassistant.helpers.event import async_track_time_interval
from homeassistant.util import dt as dt_util

from ..devices import dev  # noqa: TID252
from ..home import anybody_home  # noqa: TID252
from ..light_brain import vet_plan  # noqa: TID252
from ..nano.act import capabilities  # noqa: TID252
from ..nano.shadow import lux_word, rule_command, time_word  # noqa: TID252
from ..types import ExecutionOutcome, ToolCall, new_task_id  # noqa: TID252
from .lights import AGENT, BUDGET_POOL

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.core import Event, HomeAssistant

    from ..gateway import AuditLog, ToolGateway  # noqa: TID252
    from ..memory import MemoryStore  # noqa: TID252

LOGGER = logging.getLogger(__name__)
INTERVAL = timedelta(seconds=60)
SOURCE = "picture light"
DEFAULT_LIGHT = dev("light.svetlo_slika")
DEFAULT_LUX = dev("sensor.echo_show_5_2nd_gen_lux")
AWAY_SWITCH = dev("input_boolean.rezim_odsustva")
_AWAY_SHIFT_MIN = 12
OWNER_FLAG = dev("input_boolean.hga_preuzima_light_svetlo_slika")
LEASE_FLAG = dev("input_boolean.hga_manual_lease_svetlo_slika")
_BAD = {"unknown", "unavailable", "none", ""}
_SELF_WINDOW_S = 20.0
_MIN_ACTION_GAP_S = 120.0
_FALLBACK_START = dt.time(16, 0)


@dataclass
class PicturePolicy:
    """The fixed numbers."""

    before_sunset: timedelta = timedelta(hours=1)
    dark_lux: float = 10.0
    dark_for_s: float = 120.0
    bright_lux: float = 40.0  # by day, above this the picture light is not needed
    bright_for_s: float = 300.0
    on_from: dt.time = dt.time(7, 0)  # never switched on from midnight to here
    off_at: dt.time = dt.time(0, 0)
    manual_hold_s: float = 1800.0


@dataclass
class PictureContext:
    """Everything the decision needs, read once."""

    now: dt.time
    state: str | None
    home: bool
    sunset_window: bool  # one hour before sunset has come
    lux: float | None = None
    dark_for_s: float = 0.0
    bright_for_s: float = 0.0
    since_manual_s: float | None = None
    manual_at_night: bool = False
    off_for_the_evening: bool = False
    guards_on: list[str] = field(default_factory=list)


@dataclass
class PicturePlan:
    """What to do: nothing, on or off."""

    action: str  # none | on | off
    reasons: list[str] = field(default_factory=list)


def decide(ctx: PictureContext, policy: PicturePolicy) -> PicturePlan:  # noqa: PLR0911
    """Pure decision with reasons; no side effects."""
    if ctx.state not in ("on", "off"):
        return PicturePlan("none", ["svetlo slike nije dostupno"])
    if ctx.guards_on:
        return PicturePlan("none", [f"ne diram svetlo: {', '.join(ctx.guards_on)}"])
    night = ctx.now < policy.on_from  # 00:00 until 07:00
    if ctx.since_manual_s is not None:
        hold = ctx.since_manual_s < policy.manual_hold_s
        if hold or (ctx.manual_at_night and night):
            return PicturePlan("none", ["ručna izmena: ne diram"])
    if ctx.state == "on":
        if night:
            return PicturePlan("off", ["ponoć je prošla: gasim svetlo slike"])
        if not ctx.sunset_window and ctx.bright_for_s >= policy.bright_for_s:
            return PicturePlan(
                "off",
                [f"dan je (preko {policy.bright_lux:g} lx): gasim svetlo slike"],
            )
        return PicturePlan("none", ["svetlo slike već gori"])
    if night:
        return PicturePlan("none", ["noć: svetlo slike ostaje ugašeno"])
    if ctx.off_for_the_evening:
        return PicturePlan("none", ["ugašeno ručno: ostaje ugašeno do jutra"])
    if not ctx.home:
        return PicturePlan("none", ["niko nije kod kuće"])
    if ctx.sunset_window:
        return PicturePlan("on", ["sat pre zalaska sunca ili kasnije, kod kuće sam"])
    if (
        ctx.lux is not None
        and ctx.lux < policy.dark_lux
        and ctx.dark_for_s >= policy.dark_for_s
    ):
        return PicturePlan(
            "on", [f"mrak u dnevnoj sobi ({ctx.lux:g} lx), kod kuće sam"]
        )
    return PicturePlan("none", ["još nije vreme (zalazak) i nije mrak"])


def away_hours(day: dt.date) -> tuple[dt.datetime, dt.datetime]:
    """Return from about 21 h until about midnight, a little different each day."""
    rng = random.Random(day.toordinal())  # noqa: S311
    start = dt.datetime.combine(day, dt.time(21))
    shift = timedelta(minutes=_AWAY_SHIFT_MIN)
    return (
        start + shift * rng.uniform(-1, 1),
        start + timedelta(hours=3) + shift * rng.uniform(-1, 1),
    )


def decide_away(now: dt.datetime, state: str | None) -> PicturePlan:
    """Nobody is home: the light burns in the evening, as if somebody were."""
    here = now.replace(tzinfo=None)
    burning = any(
        start <= here < end
        for start, end in (
            away_hours(here.date()),
            away_hours(here.date() - timedelta(days=1)),
        )
    )
    if burning and state == "off":
        return PicturePlan("on", ["odsustvo: svetlo slike uveče gori"])
    if not burning and state == "on":
        return PicturePlan("off", ["odsustvo: van večernjih sati se gasi"])
    return PicturePlan("none", ["odsustvo: sve je kako treba"])


@dataclass
class PictureDecision:
    """The last decision, for the status and the audit log."""

    action: str
    reasons: list[str]
    state: str | None
    lux: float | None
    owned: bool
    control: str
    results: dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Return a plain dict."""
        return {
            "action": self.action,
            "reasons": list(self.reasons),
            "state": self.state,
            "lux": self.lux,
            "owned": self.owned,
            "control": self.control,
            "results": dict(self.results),
        }


def _num(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class PictureLightEngine:
    """Periodic, explainable control of the living room picture light."""

    def __init__(  # noqa: PLR0913
        self,
        hass: HomeAssistant,
        gateway: ToolGateway,
        audit: AuditLog,
        *,
        memory: MemoryStore | None = None,
        policy: PicturePolicy | None = None,
        light: str = DEFAULT_LIGHT,
        lux: str = DEFAULT_LUX,
        guards: tuple[str, ...] = (),
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
    ) -> None:
        """Nothing runs until ``async_start``."""
        self._hass = hass
        self._gw = gateway
        self._audit = audit
        self.memory = memory
        self.policy = policy or PicturePolicy()
        self.light = light
        self.lux_sensor = lux
        self.guards = tuple(guards)
        self._clock = clock
        self._wall = wall
        self._dark_since: float | None = None
        self._bright_since: float | None = None
        self._acted_at: float | None = None
        self._last_action: dict[str, float] = {}
        self._manual_at: float | None = None
        self._manual_off_at: float | None = None
        self._unsubs: list[Callable[[], None]] = []
        self.brain: Any = None  # LightBrain: judges the rule's plan
        self.situation: list[tuple[str, dict[str, Any], str]] = []  # for Nano
        self.last: PictureDecision | None = None
        self.listeners: list[Callable[[], None]] = []
        self._load_memory()

    # -- lifecycle -------------------------------------------------------

    def has_light(self) -> bool:
        """Return whether the picture light exists in this home."""
        return self._hass.states.get(self.light) is not None

    def async_start(self) -> None:
        """Evaluate every minute and watch the light itself."""

        async def _tick(_: Any) -> None:
            await self.async_evaluate()

        self._unsubs.append(async_track_time_interval(self._hass, _tick, INTERVAL))
        self._unsubs.append(
            self._hass.bus.async_listen(
                EVENT_STATE_CHANGED,
                self._changed,
                event_filter=self._is_light,
            )
        )
        self._hass.async_create_task(self.async_evaluate())

    def async_stop(self) -> None:
        """Stop the timer and the listener."""
        while self._unsubs:
            self._unsubs.pop()()

    @callback
    def _is_light(self, data: Any) -> bool:
        return data.get("entity_id") == self.light

    # -- reading -----------------------------------------------------------

    def _state(self, eid: str) -> str | None:
        st = self._hass.states.get(eid)
        return None if st is None or st.state in _BAD else st.state

    def _home(self) -> bool:
        return anybody_home(self._hass)

    def _control(self) -> str:
        if self._state(OWNER_FLAG) != "on":
            return "recommend"
        if self._state(LEASE_FLAG) == "on":
            return "held"
        return "control"

    def _sunset_window(self) -> bool:
        now = dt_util.now()
        sunset = sun_helper.get_astral_event_date(self._hass, "sunset", now.date())
        if sunset is None:
            start = dt.datetime.combine(now.date(), _FALLBACK_START, tzinfo=now.tzinfo)
        else:
            start = dt_util.as_local(sunset) - self.policy.before_sunset
        return now >= start

    def _off_for_the_evening(self) -> bool:
        """Return whether a hand switch-off this evening still holds."""
        ts = self._manual_off_at
        if ts is None:
            return False
        off = dt_util.as_local(dt_util.utc_from_timestamp(ts))
        now = dt_util.as_local(dt_util.utc_from_timestamp(self._wall()))
        if off.time() < self.policy.on_from:  # after midnight: until 07:00
            end_day = off.date()
        else:
            sunset = sun_helper.get_astral_event_date(self._hass, "sunset", off.date())
            start = (
                dt_util.as_local(sunset) - self.policy.before_sunset
                if sunset
                else dt.datetime.combine(off.date(), _FALLBACK_START, tzinfo=off.tzinfo)
            )
            if off < start:
                return False  # switched off by day: only the short hold applies
            end_day = off.date() + timedelta(days=1)
        end = dt.datetime.combine(end_day, self.policy.on_from, tzinfo=off.tzinfo)
        return now < end

    # -- manual changes ----------------------------------------------------

    @callback
    def _changed(self, event: Event[EventStateChangedData]) -> None:
        new = event.data.get("new_state")
        old = event.data.get("old_state")
        if new is None or old is None:
            return
        if new.state not in ("on", "off") or old.state not in ("on", "off"):
            return  # back from "unavailable" is not the user
        if new.state == old.state:
            return
        now = self._wall()
        if self._acted_at is not None and 0 <= now - self._acted_at < _SELF_WINDOW_S:
            return
        self._manual_at = now
        if new.state == "off":
            self._manual_off_at = now
        self._note("manual_change", f"ručna izmena ({new.state})", new.state)

    def _load_memory(self) -> None:
        if self.memory is None:
            return
        for item in self.memory.recall_quiet(
            tags=["picture", "picture:manual_change"], limit=20
        ):
            ts = _num(item.data.get("ts"))
            if not ts:
                continue
            self._manual_at = max(self._manual_at or 0.0, ts)
            if item.data.get("state") == "off":
                self._manual_off_at = max(self._manual_off_at or 0.0, ts)

    def _note(self, kind: str, text: str, state: str | None = None) -> None:
        if self.memory is None:
            return
        self.memory.remember(
            "episodic",
            f"svetlo slike: {text}",
            source=f"{SOURCE} (ručna izmena)",
            tags=["picture", f"picture:{kind}"],
            data={"ts": self._wall(), "state": state},
            confidence=0.8,
        )

    # -- deciding and acting -----------------------------------------------------

    async def async_evaluate(self, *, act: bool = True) -> PictureDecision:
        """Read, decide and (when allowed) switch; return the decision."""
        now = self._clock()
        wall = self._wall()
        lux = _num(self._state(self.lux_sensor))
        if lux is None or lux >= self.policy.dark_lux:
            self._dark_since = None
        elif self._dark_since is None:
            self._dark_since = now
        # one reading at or under the limit restarts the wait
        if lux is None or lux <= self.policy.bright_lux:
            self._bright_since = None
        elif self._bright_since is None:
            self._bright_since = now
        local = dt_util.now()
        ctx = PictureContext(
            now=local.time(),
            state=self._state(self.light),
            home=self._home(),
            sunset_window=self._sunset_window(),
            lux=lux,
            dark_for_s=now - self._dark_since if self._dark_since else 0.0,
            bright_for_s=now - self._bright_since
            if self._bright_since is not None
            else 0.0,
            since_manual_s=wall - self._manual_at if self._manual_at else None,
            manual_at_night=self._manual_at is not None
            and dt_util.as_local(dt_util.utc_from_timestamp(self._manual_at)).time()
            < self.policy.on_from,
            off_for_the_evening=self._off_for_the_evening(),
            guards_on=[g for g in self.guards if self._state(g) == "on"],
        )
        away = self._state(AWAY_SWITCH) == "on"
        plan = decide_away(local, ctx.state) if away else decide(ctx, self.policy)
        if self.brain is not None and not away and plan.action != "none" and act:
            await vet_plan(
                self.brain,
                plan,
                area="svetlo slike",
                lamps=((self.light, ctx.state or ""),),
                lux=lux,
                now=self._clock(),
                local_time=dt_util.now().time(),
            )
        control = self._control()
        self.situation = self._situation(plan, ctx, control)
        d = PictureDecision(
            plan.action,
            list(plan.reasons),
            ctx.state,
            lux,
            control != "recommend",
            control,
        )
        if plan.action != "none" and act:
            await self._act(plan, d, now)
        self._remember(d)
        return d

    def _situation(
        self, plan: PicturePlan, ctx: PictureContext, control: str
    ) -> list[tuple[str, dict[str, Any], str]]:
        """Describe the picture light for Nano, with what the rule would do."""
        st = self._hass.states.get(self.light)
        if st is None or ctx.state not in ("on", "off") or ctx.lux is None:
            return []
        held = control == "held" or ctx.off_for_the_evening or bool(ctx.guards_on)
        if ctx.since_manual_s is not None:
            held = held or ctx.since_manual_s < self.policy.manual_hold_s
        night = ctx.now < self.policy.on_from
        device = {
            "kind": "light",
            "caps": capabilities("light", dict(st.attributes)),
            "state": ctx.state,
            "lux": lux_word(ctx.lux, self.policy.dark_lux, self.policy.bright_lux),
            "home": int(ctx.home),
            "room": int(ctx.home),
            "time": time_word(ctx.now.hour, sun_up=not ctx.sunset_window),
            "hold": 1 if held else None,
            "habit": "on" if ctx.sunset_window and not night else None,
        }
        return [(self.light, device, rule_command(plan.action, ctx.state))]

    async def _act(self, plan: PicturePlan, d: PictureDecision, now: float) -> None:
        if d.control != "control":
            d.results = {
                self.light: "recommended" if d.control == "recommend" else "held"
            }
            return
        last = self._last_action.get(plan.action)
        if last is not None and now - last < _MIN_ACTION_GAP_S:
            d.results = {self.light: "waiting"}
            return
        self._last_action[plan.action] = now
        self._acted_at = self._wall()
        res = await self._gw.async_execute(
            AGENT,
            ToolCall(
                "light",
                "turn_on" if plan.action == "on" else "turn_off",
                [self.light],
                task_id=new_task_id(),
                reason="; ".join(plan.reasons),
                budget_pool=BUDGET_POOL,
            ),
        )
        d.results = {self.light: res.outcome.value}
        if self.memory is not None:
            ok = res.outcome in (ExecutionOutcome.VERIFIED, ExecutionOutcome.EXECUTED)
            self.memory.remember(
                "episodic",
                f"svetlo_slike_{plan.action}: {res.outcome.value}",
                source=f"{SOURCE} (izvršeno preko Gateway-a)",
                tags=["picture", f"action:picture_{plan.action}"],
                data={"result": res.outcome.value, "ok": ok, "ts": self._wall()},
                confidence=0.9 if ok else 0.5,
            )

    def _remember(self, d: PictureDecision) -> None:
        prev = self.last
        self.last = d

        def key(x: PictureDecision) -> tuple[Any, ...]:
            return (x.action, tuple(x.reasons[:1]), tuple(sorted(x.results.items())))

        if prev is None or key(prev) != key(d):
            self._audit.record("picture_light", agent=AGENT.agent_id, **d.as_dict())
        for listener in list(self.listeners):
            listener()


__all__ = [
    "PictureContext",
    "PictureDecision",
    "PictureLightEngine",
    "PicturePlan",
    "PicturePolicy",
    "decide",
]
