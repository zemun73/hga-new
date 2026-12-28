"""
Kitchen light: the brain runs the four WiZ bulbs as one group.

The old Home Assistant automation ("presence, lux, time of day") is replaced
by a decision the brain explains. The four bulbs always get the same command:
on, off, brightness and colour temperature. Each command goes through the Tool
Gateway (agent ``lights``); the Gateway has a narrow, explicit exception for
exactly these bulbs because the user asked for it, and every other check
(kill switch, permission, budget, verification, audit) still runs.

What decides (as the user set it, 2026-12-10):

* the light level at the sensor switches the lights ON, even with nobody
  there, at a soft look (30 %, 2700 K, set by the user 2026-12-18);
* somebody comes in: the same lights go to the bright look (60 %, 5600 K);
  when they leave, back to the soft look;
* from 07:00 to 18:00 daylight switches them OFF again (2026-12-14). The
  bulbs raise the reading themselves, so their own share is added to the
  150 lx first, and the light has to stay that high for two minutes;
* outside those hours the brain never switches the lights off. The user does,
  by voice or by hand before sleep; a switch-off from 21:00 on stays off until
  06:00;
* absence mode, sleep mode and cinema mode keep the brain out;
* a change by hand or voice (anything we did not command) is respected for 30
  minutes, longer when the user keeps switching the lights off after we
  switched them on.

Memory only moves bounded brightness and colour values and makes the brain
wait. It never approves a command: the ownership flags (all four), the guards
and the Gateway are checked every time.
"""

from __future__ import annotations

import datetime as dt
import logging
import time
from dataclasses import dataclass, field
from datetime import timedelta
from typing import TYPE_CHECKING, Any

from homeassistant.const import EVENT_STATE_CHANGED
from homeassistant.core import EventStateChangedData, callback
from homeassistant.helpers.event import async_call_later, async_track_time_interval
from homeassistant.util import dt as dt_util

from ..devices import dev  # noqa: TID252
from ..light_brain import vet_plan  # noqa: TID252
from ..tv import find_tv  # noqa: TID252
from ..types import ExecutionOutcome, ToolCall, new_task_id  # noqa: TID252
from .lights import AGENT, BUDGET_POOL

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.core import Event, HomeAssistant

    from ..gateway import AuditLog, ToolGateway  # noqa: TID252
    from ..memory import MemoryStore  # noqa: TID252

LOGGER = logging.getLogger(__name__)
INTERVAL = timedelta(seconds=30)
SOURCE = "kitchen light"
DEFAULT_BULBS = (
    dev("light.wiz_rgbw_tunable_fa41fc"),
    dev("light.wiz_rgbw_tunable_fd57a4"),
    dev("light.wiz_rgbw_tunable_fa593e"),
    dev("light.wiz_rgbw_tunable_fd54fe"),
)
DEFAULT_PRESENCE = dev("binary_sensor.senzor_prisutnosti_kuhinja_occupancy")
DEFAULT_LUX = dev("sensor.senzor_prisutnosti_kuhinja_illuminance")
OWNER_PREFIX = "input_boolean.hga_preuzima_light_"
DEFAULT_GUARDS = (
    dev("input_boolean.rezim_odsustva"),
    dev("input_boolean.sleep_mode"),
    dev("input_boolean.input_boolean_bioskop_rezim"),
)
_BAD = {"unknown", "unavailable", "none", ""}
_SELF_WINDOW_S = 20.0  # a change this soon after our own command is ours
_MIN_ACTION_GAP_S = 60.0
_LEARN_DAYS = 14
_EVENT_GAP_S = 60.0
_REJECT_DAYS = 7
_REJECT_REPEAT = 3
_DEDUPE_S = 60.0
_K_MIN, _K_MAX = 2200, 6500


@dataclass(frozen=True)
class Look:
    """One lighting scene: how bright and how warm."""

    brightness: int
    kelvin: int


@dataclass
class KitchenPolicy:
    """The fixed numbers; learned values stay inside these bounds."""

    on_below_lux: float = 150.0
    dim_after_s: float = 120.0
    manual_hold_s: float = 1800.0
    rejected_hold_s: float = 7200.0
    rejected_window_s: float = 600.0
    min_brightness: int = 10
    day: Look = Look(60, 5600)
    evening: Look = Look(50, 4000)
    night: Look = Look(30, 2700)
    ambient: Look = Look(30, 2700)  # dark and nobody there, and after leaving
    active: Look = Look(60, 5600)  # somebody is in the kitchen
    away: Look = Look(30, 2700)  # the soft level after leaving
    mood_absent_s: float = 60.0  # during a mood: nobody this long, back to its scene
    tv: Look = Look(10, 2700)  # "gledam televizor": warm and low, in and out
    tv_max_s: float = 21600.0  # the television mode ends by itself after 6 hours
    tv_grace_s: float = 600.0  # the set may still be starting when the mode begins
    night_mode: Look = Look(10, 3200)  # "Laku noć": the soft light for a night visit
    night_off_after_s: float = 120.0  # nobody for this long: off (night mode)
    night_manual_hold_s: float = 300.0  # switched off by hand: not on again at once
    sleep_from: dt.time = dt.time(21, 0)  # a switch-off from here stays off
    evening_start: dt.time = dt.time(18, 0)
    night_start: dt.time = dt.time(22, 0)
    day_start: dt.time = dt.time(6, 0)
    daylight_off_from: dt.time = dt.time(7, 0)  # until evening_start
    daylight_off_after_s: float = 120.0  # bright for this long: off
    own_lux_per_pct: float = 3.5  # what the bulbs add to the sensor per percent


def daylight_off_lux(brightness_pct: int | None, policy: KitchenPolicy) -> float:
    """Return the reading that means: bright enough without the bulbs."""
    return policy.on_below_lux + policy.own_lux_per_pct * (brightness_pct or 100)


def band(now: dt.time, policy: KitchenPolicy) -> str:
    """Return ``day``, ``evening`` or ``night`` for a time of day."""
    if now >= policy.night_start or now < policy.day_start:
        return "night"
    return "evening" if now >= policy.evening_start else "day"


def look_for(
    name: str, policy: KitchenPolicy, learned: dict[str, Look] | None = None
) -> Look:
    """Return the scene of a band, the learned one when there is one."""
    if learned and name in learned:
        return learned[name]
    return getattr(policy, name)


@dataclass
class KitchenContext:
    """Everything the decision needs, read once."""

    now: dt.time
    present: bool | None
    lux: float | None
    lights_on: bool
    brightness_pct: int | None
    available: int
    total: int
    owned: bool
    guards_on: list[str] = field(default_factory=list)
    absent_for_s: float = 0.0
    bright_for_s: float = 0.0  # how long the daylight has been enough
    since_manual_s: float | None = None
    since_brain_on_s: float | None = None
    rejections: int = 0
    learned: dict[str, Look] = field(default_factory=dict)
    morning_hold: bool = False  # switched off by hand for the night
    night: bool = False  # "Laku noć" night mode is on (until 07:00)
    fresh_entry: bool = False  # somebody walked in after the night mode began
    tv: bool = False  # "gledam televizor" is on: the low warm look, coming or going


@dataclass
class KitchenPlan:
    """What to do: nothing, switch on/off or set a look."""

    action: str  # none | on | brighten | dim | off
    look: Look | None = None
    reasons: list[str] = field(default_factory=list)


def decide_night(ctx: KitchenContext, policy: KitchenPolicy) -> KitchenPlan:  # noqa: PLR0911
    """
    Decide for the night mode ("Laku noć", until 07:00): a soft night light.

    Somebody walks in: the light goes on at 10 %. Nobody for two minutes: off.
    Somebody comes back before that: nothing is switched off. Light level, the
    old time bands and a hand switch-off of the evening do not apply; only the
    absence and cinema guards still keep the brain out.
    """
    if ctx.available == 0:
        return KitchenPlan("none", reasons=["sve četiri WiZ sijalice su nedostupne"])
    if ctx.guards_on:
        return KitchenPlan(
            "none", reasons=[f"ne diram svetlo: uključeno {', '.join(ctx.guards_on)}"]
        )
    look = policy.night_mode
    if ctx.present:
        if ctx.lights_on:
            return KitchenPlan("none", reasons=["noćni režim: prisustvo, svetlo gori"])
        if not ctx.fresh_entry:
            return KitchenPlan(
                "none",
                reasons=[
                    ("noćni režim: osoba je već bila u kuhinji, čekam novi ulazak")
                ],
            )
        if ctx.since_manual_s is not None and ctx.since_manual_s < (
            policy.night_manual_hold_s
        ):
            return KitchenPlan(
                "none", reasons=["noćni režim: ručno ugašeno, ne palim odmah"]
            )
        return KitchenPlan(
            "on",
            look,
            [
                "noćni režim: neko je ušao u kuhinju",
                f"{look.brightness}% / {look.kelvin} K",
            ],
        )
    if not ctx.lights_on:
        return KitchenPlan("none", reasons=["noćni režim: niko u kuhinji, ugašeno"])
    if ctx.absent_for_s >= policy.night_off_after_s:
        return KitchenPlan(
            "off",
            reasons=[
                f"noćni režim: niko u kuhinji {int(ctx.absent_for_s)} s: gasim svetlo"
            ],
        )
    return KitchenPlan(
        "none",
        reasons=[
            (
                f"noćni režim: niko u kuhinji {int(ctx.absent_for_s)} s, "
                f"gasim posle {policy.night_off_after_s:g} s"
            )
        ],
    )


def _decide_tv(ctx: KitchenContext, policy: KitchenPolicy) -> KitchenPlan:
    """While the television is watched the kitchen keeps its low warm look."""
    tv = policy.tv
    if not ctx.lights_on:
        if ctx.present and ctx.lux is not None and ctx.lux < policy.on_below_lux:
            return KitchenPlan(
                "on",
                tv,
                [
                    "gledanje televizora, neko je u kuhinji",
                    f"{tv.brightness}% / {tv.kelvin} K",
                ],
            )
        return KitchenPlan(
            "none", reasons=["gledanje televizora: kuhinja ostaje kako je"]
        )
    if (ctx.brightness_pct or 0) > tv.brightness + 3:
        return KitchenPlan(
            "dim",
            tv,
            [f"gledanje televizora: kuhinja na {tv.brightness}% / {tv.kelvin} K"],
        )
    return KitchenPlan("none", reasons=["gledanje televizora: svetlo je već nisko"])


def decide(ctx: KitchenContext, policy: KitchenPolicy) -> KitchenPlan:  # noqa: PLR0911, PLR0912
    """Pure decision with reasons; no side effects."""
    if ctx.night:
        return decide_night(ctx, policy)
    if ctx.available == 0:
        return KitchenPlan("none", reasons=["sve četiri WiZ sijalice su nedostupne"])
    if ctx.guards_on:
        return KitchenPlan(
            "none", reasons=[f"ne diram svetlo: uključeno {', '.join(ctx.guards_on)}"]
        )
    if ctx.morning_hold:
        return KitchenPlan(
            "none",
            reasons=[
                f"ugašeno ručno za noć: ostaje ugašeno do {policy.day_start:%H:%M}"
            ],
        )
    hold = policy.manual_hold_s
    if ctx.rejections >= _REJECT_REPEAT:
        hold = policy.rejected_hold_s
    if ctx.since_manual_s is not None and ctx.since_manual_s < hold:
        left = int((hold - ctx.since_manual_s) // 60) + 1
        return KitchenPlan("none", reasons=[f"ručna izmena: čekam još oko {left} min"])
    if (
        ctx.lights_on
        and policy.daylight_off_from <= ctx.now < policy.evening_start
        and ctx.bright_for_s >= policy.daylight_off_after_s
    ):
        limit = daylight_off_lux(ctx.brightness_pct, policy)
        return KitchenPlan(
            "off",
            reasons=[f"dovoljno dnevnog svetla (preko {limit:g} lx): gasim svetlo"],
        )
    if ctx.tv:
        return _decide_tv(ctx, policy)
    present = bool(ctx.present)  # a missing presence sensor means: nobody
    want = policy.active if present else policy.ambient
    if not ctx.lights_on:
        if ctx.lux is None:
            return KitchenPlan("none", reasons=["nema očitavanja svetla"])
        if ctx.lux >= policy.on_below_lux:
            return KitchenPlan(
                "none",
                reasons=[
                    f"dovoljno svetlo ({ctx.lux:g} lx, prag {policy.on_below_lux:g})"
                ],
            )
        who = "prisustvo u kuhinji" if present else "niko u kuhinji"
        return KitchenPlan(
            "on",
            want,
            [
                f"mrak ({ctx.lux:g} lx), {who}",
                f"{want.brightness}% / {want.kelvin} K",
            ],
        )
    if present:
        if (ctx.brightness_pct or 0) < want.brightness - 3:
            return KitchenPlan(
                "brighten",
                want,
                [f"neko je u kuhinji: {want.brightness}% / {want.kelvin} K"],
            )
        return KitchenPlan("none", reasons=["prisustvo i svetlo već gori"])
    soft = policy.ambient
    if ctx.absent_for_s < policy.dim_after_s:
        return KitchenPlan(
            "none",
            reasons=[f"niko u kuhinji {int(ctx.absent_for_s)} s, čekam pre prigušenja"],
        )
    if (ctx.brightness_pct or 0) > soft.brightness + 3:
        return KitchenPlan(
            "dim",
            soft,
            [
                (
                    f"niko u kuhinji {int(ctx.absent_for_s // 60)} min: "
                    f"vraćam na {soft.brightness}% / {soft.kelvin} K, ne gasim"
                )
            ],
        )
    return KitchenPlan("none", reasons=["niko u kuhinji, svetlo je već prigušeno"])


@dataclass
class KitchenDecision:
    """The last decision, for the sensor and the audit log."""

    action: str
    reasons: list[str]
    present: bool | None
    lux: float | None
    lights_on: bool
    brightness_pct: int | None
    owned: bool
    band: str
    look: dict[str, int] | None = None
    bulbs: list[dict[str, Any]] = field(default_factory=list)
    learned: dict[str, dict[str, int]] = field(default_factory=dict)
    results: dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Return a plain dict."""
        return {
            "action": self.action,
            "reasons": list(self.reasons),
            "present": self.present,
            "lux": self.lux,
            "lights_on": self.lights_on,
            "brightness_pct": self.brightness_pct,
            "owned": self.owned,
            "band": self.band,
            "look": self.look,
            "bulbs": self.bulbs,
            "learned": self.learned,
            "results": dict(self.results),
        }


def _num(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class KitchenLightEngine:
    """Periodic, explainable control of the kitchen bulbs as one group."""

    def __init__(  # noqa: PLR0913
        self,
        hass: HomeAssistant,
        gateway: ToolGateway,
        audit: AuditLog,
        *,
        memory: MemoryStore | None = None,
        policy: KitchenPolicy | None = None,
        bulbs: tuple[str, ...] = DEFAULT_BULBS,
        presence: str = DEFAULT_PRESENCE,
        lux: str = DEFAULT_LUX,
        guards: tuple[str, ...] = DEFAULT_GUARDS,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
        night_since: Callable[[], float | None] | None = None,
    ) -> None:
        """Nothing runs until ``async_start``."""
        self._hass = hass
        self._gw = gateway
        self._audit = audit
        self.memory = memory
        self.policy = policy or KitchenPolicy()
        self.bulbs = tuple(bulbs)
        self.presence = presence
        self.lux_sensor = lux
        self.guards = tuple(guards)
        self._clock = clock
        self._wall = wall
        self.night_since = night_since or (lambda: None)  # wall time the mode began
        self._presence_on_at: float | None = None
        self._night_timer: Callable[[], None] | None = None
        self._absent_since: float | None = None
        self._bright_since: float | None = None
        self._last_action: dict[str, float] = {}
        self._acted_at: float | None = None
        self._manual_at: float | None = None
        self._scene_until: float | None = None
        self._mood_scene: dict[str, Any] | None = None  # what the mood set here
        self._mood_shown: str | None = None  # "scene" or "bright": what is lit now
        self._manual_off_at: float | None = None
        self._brain_on_at: float | None = None
        self._tv_since: float | None = None
        self._rejections: list[float] = []
        self._manual_looks: list[tuple[float, str, int, int | None]] = []
        self._unsubs: list[Callable[[], None]] = []
        self.brain: Any = None  # LightBrain: judges the rule's plan
        self.last: KitchenDecision | None = None
        self.listeners: list[Callable[[], None]] = []
        self._load_memory()

    # -- lifecycle -------------------------------------------------------

    def has_bulbs(self) -> bool:
        """Return whether at least one of the bulbs exists in this home."""
        return any(self._hass.states.get(b) is not None for b in self.bulbs)

    def async_start(self) -> None:
        """Evaluate twice a minute and watch the bulbs and the presence sensor."""

        async def _tick(_: Any) -> None:
            await self.async_evaluate()

        self._unsubs.append(async_track_time_interval(self._hass, _tick, INTERVAL))
        self._unsubs.append(
            self._hass.bus.async_listen(
                EVENT_STATE_CHANGED,
                self._changed,
                event_filter=self._is_watched,
            )
        )
        self._hass.async_create_task(self.async_evaluate())

    def set_tv_mode(self, *, on: bool) -> None:
        """Start or end the television look ("gledam televizor")."""
        self._tv_since = self._wall() if on else None
        self._hass.async_create_task(self.async_evaluate())

    def _tv_active(self) -> bool:
        """Return whether the television look still holds; end it when it is over."""
        since = self._tv_since
        if since is None:
            return False
        age = self._wall() - since
        tv = find_tv(self._hass)
        off = tv is None or tv.state != "on"
        if age > self.policy.tv_max_s or (off and age > self.policy.tv_grace_s):
            self._tv_since = None  # the set is off (or it was long ago): normal rules
            return False
        return True

    def hold_scene(self, seconds: float) -> None:
        """Keep the usual rules away while a scene (Christmas) holds the bulbs."""
        self._scene_until = self._wall() + seconds

    def set_mood_scene(self, scene: dict[str, Any]) -> None:
        """
        Follow the kitchen's presence inside a mood.

        ``scene`` is what the mood set on the bulbs (``{"on": bool, "data": {...}}``).
        Somebody in the kitchen gets the bright look (60 %, 5600 K); when the room
        has been empty for a minute the mood's own scene comes back. It lasts as
        long as the scene hold does.
        """
        self._mood_scene = scene
        self._mood_shown = "scene"  # the mood has just put it there
        self._hass.async_create_task(self.async_evaluate())

    def release_scene(self) -> None:
        """End the scene hold: the kitchen goes back to its usual rules."""
        self._scene_until = None
        self._mood_scene = None
        self._mood_shown = None
        self._hass.async_create_task(self.async_evaluate())

    def _scene_active(self) -> bool:
        until = self._scene_until
        if until is None:
            return False
        if self._wall() > until:
            self._scene_until = None
            self._mood_scene = None
            self._mood_shown = None
            return False
        return True

    def mark_command(self) -> None:
        """Say that a command from the brain itself is about to change the bulbs."""
        self._acted_at = self._wall()

    def async_stop(self) -> None:
        """Stop the timer and the listeners."""
        if self._night_timer is not None:
            self._night_timer()
            self._night_timer = None
        while self._unsubs:
            self._unsubs.pop()()

    # -- reading -----------------------------------------------------------

    @callback
    def _is_watched(self, data: Any) -> bool:
        eid = data.get("entity_id")
        return eid in self.bulbs or eid == self.presence

    def _state(self, eid: str) -> str | None:
        st = self._hass.states.get(eid)
        return None if st is None or st.state in _BAD else st.state

    def _owner_flag(self, bulb: str) -> str:
        return OWNER_PREFIX + bulb.split(".", 1)[1]

    def _owned(self) -> bool:
        flags = [self._owner_flag(b) for b in self.bulbs]
        return bool(flags) and all(self._state(f) == "on" for f in flags)

    def _bulb_info(self) -> list[dict[str, Any]]:
        out = []
        for b in self.bulbs:
            st = self._hass.states.get(b)
            out.append(
                {
                    "entity": b,
                    "state": st.state if st else "missing",
                    "brightness_pct": self._pct(st.attributes.get("brightness"))
                    if st
                    else None,
                    "kelvin": st.attributes.get("color_temp_kelvin") if st else None,
                    "owned": self._state(self._owner_flag(b)) == "on",
                }
            )
        return out

    @staticmethod
    def _pct(brightness: Any) -> int | None:
        n = _num(brightness)
        return None if n is None else round(n * 100 / 255)

    def _group_state(self) -> tuple[bool, int | None, int]:
        avail = [
            self._hass.states.get(b)
            for b in self.bulbs
            if self._state(b) in ("on", "off")
        ]
        on = [s for s in avail if s is not None and s.state == "on"]
        pcts = [
            p
            for s in on
            if (p := self._pct(s.attributes.get("brightness"))) is not None
        ]
        return bool(on), (max(pcts) if pcts else None), len(avail)

    # -- manual changes ------------------------------------------------------

    @callback
    def _changed(self, event: Event[EventStateChangedData]) -> None:  # noqa: PLR0912
        """Presence timing, and record a change nobody here asked for."""
        eid = event.data.get("entity_id", "")
        new = event.data.get("new_state")
        old = event.data.get("old_state")
        if new is None or old is None:
            return
        if eid == self.presence:
            if new.state == "off" and old.state == "on":
                self._absent_since = self._clock()
                self._arm_night_off()
            elif new.state == "on":
                self._absent_since = None
                self._presence_on_at = self._wall()
            if new.state in ("on", "off"):
                # Do not wait for the next 30 s look: somebody walking in
                # should get the light at once.
                self._hass.async_create_task(self.async_evaluate())
            return
        if new.state not in ("on", "off") or old.state not in ("on", "off"):
            return  # back from "unavailable" is not the user
        now = self._wall()
        if self._acted_at is not None and 0 <= now - self._acted_at < _SELF_WINDOW_S:
            return
        same = new.state == old.state
        if new.state == "off" and not same:
            self._manual_off_at = now
        if self._manual_at is not None and now - self._manual_at < _EVENT_GAP_S:
            self._manual_at = now  # the other bulbs of the same gesture
        else:
            self._manual_at = now
            self._note(
                "manual_change",
                "ručna izmena kuhinjskog svetla "
                + ("(" + new.state + ")" if not same else "(jačina/boja)"),
                state=new.state,
            )
            if (
                new.state == "off"
                and self._brain_on_at is not None
                and now - self._brain_on_at < self.policy.rejected_window_s
            ):
                self._rejections.append(now)
                self._note("rejected", "odbijeno: ugašeno posle mog paljenja")
        if new.state == "on":
            k = _num(new.attributes.get("color_temp_kelvin"))
            pct = self._pct(new.attributes.get("brightness"))
            if pct is not None:
                self._manual_looks.append(
                    (
                        now,
                        band(dt_util.now().time(), self.policy),
                        pct,
                        int(k) if k else None,
                    )
                )

    def _arm_night_off(self) -> None:
        """At night, look again exactly when the two minutes are over."""
        if self.night_since() is None:
            return
        if self._night_timer is not None:
            self._night_timer()

        async def _late(_: Any) -> None:
            self._night_timer = None
            await self.async_evaluate()

        self._night_timer = async_call_later(
            self._hass, self.policy.night_off_after_s + 0.5, _late
        )

    def _learned(self) -> dict[str, Look]:
        cutoff = self._wall() - _LEARN_DAYS * 86400
        latest: dict[str, tuple[float, int, int | None]] = {}
        for ts, name, pct, kelvin in self._manual_looks:
            if ts >= cutoff and (name not in latest or ts >= latest[name][0]):
                latest[name] = (ts, pct, kelvin)
        out: dict[str, Look] = {}
        for name, (_, pct, kelvin) in latest.items():
            base = getattr(self.policy, name)
            out[name] = Look(
                max(self.policy.min_brightness, min(100, pct)),
                max(_K_MIN, min(_K_MAX, kelvin)) if kelvin else base.kelvin,
            )
        return out

    def _morning_hold(self) -> bool:
        """Return whether a hand switch-off for the night still holds."""
        ts = self._manual_off_at
        if ts is None:
            return False
        off = dt_util.as_local(dt_util.utc_from_timestamp(ts))
        if off.time() >= self.policy.sleep_from:
            day = off.date() + timedelta(days=1)
        elif off.time() < self.policy.day_start:
            day = off.date()
        else:
            return False
        end = dt.datetime.combine(day, self.policy.day_start, tzinfo=off.tzinfo)
        return self._wall() < end.timestamp()

    def _rejection_count(self) -> int:
        cutoff = self._wall() - _REJECT_DAYS * 86400
        return sum(1 for t in self._rejections if t >= cutoff)

    # -- memory ----------------------------------------------------------------

    def _load_memory(self) -> None:
        if self.memory is None:
            return
        now = self._wall()
        for item in self.memory.recall_quiet(
            tags=["kitchen", "kitchen:rejected"], limit=50
        ):
            ts = _num(item.data.get("ts"))
            if ts and now - ts < _REJECT_DAYS * 86400:
                self._rejections.append(ts)
        for item in self.memory.recall_quiet(
            tags=["kitchen", "kitchen:manual_change"], limit=50
        ):
            ts = _num(item.data.get("ts"))
            if ts and item.data.get("state") == "off":
                self._manual_off_at = max(self._manual_off_at or 0.0, ts)
        for item in self.memory.recall_quiet(
            tags=["kitchen", "kitchen:look"], limit=100
        ):
            ts = _num(item.data.get("ts"))
            pct = _num(item.data.get("brightness"))
            if ts and pct is not None and now - ts < _LEARN_DAYS * 86400:
                k = _num(item.data.get("kelvin"))
                self._manual_looks.append(
                    (
                        ts,
                        str(item.data.get("band", "day")),
                        int(pct),
                        int(k) if k else None,
                    )
                )

    def _note(self, kind: str, text: str, state: str | None = None) -> None:
        if self.memory is None:
            return
        data: dict[str, Any] = {"ts": self._wall()}
        if state:
            data["state"] = state
        tags = ["kitchen", f"kitchen:{kind}"]
        if kind == "manual_change":
            tags.append("kitchen:look")
            data["band"] = band(dt_util.now().time(), self.policy)
            st, pct, k = self._first_on()
            if st:
                data.update(brightness=pct, kelvin=k)
        self.memory.remember(
            "episodic",
            f"kuhinja: {text}",
            source=f"{SOURCE} (ručna izmena)",
            tags=tags,
            data=data,
            confidence=0.8,
        )

    def _first_on(self) -> tuple[bool, int | None, int | None]:
        for b in self.bulbs:
            st = self._hass.states.get(b)
            if st is not None and st.state == "on":
                k = _num(st.attributes.get("color_temp_kelvin"))
                return (
                    True,
                    self._pct(st.attributes.get("brightness")),
                    (int(k) if k else None),
                )
        return False, None, None

    # -- deciding and acting -----------------------------------------------------

    async def async_evaluate(self, *, act: bool = True) -> KitchenDecision:
        """Read, decide and (when allowed) switch; return the decision."""
        now = self._clock()
        present_raw = self._state(self.presence)
        present = None if present_raw is None else present_raw == "on"
        if present is False and self._absent_since is None:
            self._absent_since = now  # first look: count from here
        if present:
            self._absent_since = None
        if self._mood_scene is not None and self._scene_active():
            return await self._follow_mood(present=present, act=act)
        on, pct, available = self._group_state()
        wall = self._wall()
        learned = self._learned()
        night_since = self.night_since()
        night = night_since is not None
        if night:
            self._tv_since = None  # "Laku noć" ends the television look
        guards = [g for g in self.guards if self._state(g) == "on"]
        if night:  # a sleeping house is what the night mode is for
            guards = [g for g in guards if not g.endswith("sleep_mode")]
        lux = _num(self._state(self.lux_sensor))
        # one dark reading restarts the wait, so a short spike never switches off
        if on and lux is not None and lux >= daylight_off_lux(pct, self.policy):
            if self._bright_since is None:
                self._bright_since = now
        else:
            self._bright_since = None
        ctx = KitchenContext(
            now=dt_util.now().time(),
            present=present,
            lux=lux,
            lights_on=on,
            brightness_pct=pct,
            available=available,
            total=len(self.bulbs),
            owned=self._owned(),
            guards_on=guards,
            absent_for_s=now - self._absent_since if self._absent_since else 0.0,
            bright_for_s=now - self._bright_since
            if self._bright_since is not None
            else 0.0,
            since_manual_s=0.0
            if self._scene_active()
            else (wall - self._manual_at if self._manual_at else None),
            since_brain_on_s=wall - self._brain_on_at if self._brain_on_at else None,
            rejections=self._rejection_count(),
            learned=learned,
            morning_hold=self._morning_hold(),
            night=night,
            tv=self._tv_active(),
            fresh_entry=night
            and self._presence_on_at is not None
            and night_since is not None
            and self._presence_on_at > night_since,
        )
        plan = decide(ctx, self.policy)
        if self.brain is not None and plan.action != "none" and act:
            await vet_plan(
                self.brain,
                plan,
                area="kuhinja",
                lamps=(("kuhinja", "on" if on else "off"),),
                lux=ctx.lux,
                now=self._clock(),
                local_time=dt_util.now().time(),
                instant=(
                    "on",
                    "brighten",
                    "dim",
                    "off",
                ),  # presence decides, not the model
            )
        name = band(ctx.now, self.policy)
        d = KitchenDecision(
            action=plan.action,
            reasons=list(plan.reasons),
            present=present,
            lux=ctx.lux,
            lights_on=on,
            brightness_pct=pct,
            owned=ctx.owned,
            band=name,
            look=(
                {"brightness_pct": plan.look.brightness, "kelvin": plan.look.kelvin}
                if plan.look
                else None
            ),
            bulbs=self._bulb_info(),
            learned={
                k: {"brightness_pct": v.brightness, "kelvin": v.kelvin}
                for k, v in learned.items()
            },
        )
        if plan.action != "none" and act:
            await self._act(plan, ctx, d, now)
        self._remember(d)
        return d

    async def _follow_mood(self, *, present: bool | None, act: bool) -> KitchenDecision:
        """Inside a mood: bright while somebody is here, the mood's scene when not."""
        scene = self._mood_scene or {}
        now = self._clock()
        want: str | None = None
        if present:
            want = "bright"
        elif (
            present is False
            and self._absent_since is not None
            and now - self._absent_since >= self.policy.mood_absent_s
        ):
            want = "scene"
        on, pct, _ = self._group_state()
        guards = [g for g in self.guards if self._state(g) == "on"]
        d = KitchenDecision(
            action="none",
            reasons=["atmosfera je upaljena, kuhinja prati prisustvo"],
            present=present,
            lux=_num(self._state(self.lux_sensor)),
            lights_on=on,
            brightness_pct=pct,
            owned=self._owned(),
            band=band(dt_util.now().time(), self.policy),
            bulbs=self._bulb_info(),
        )
        if want is None or want == self._mood_shown or guards or not act:
            self._remember(d)
            return d
        targets = [b for b in self.bulbs if self._state(b) in ("on", "off")]
        last = self._last_action.get("mood_" + want)
        if not targets or (last is not None and now - last < _MIN_ACTION_GAP_S):
            self._remember(d)
            return d
        self._last_action["mood_" + want] = now
        self._acted_at = self._wall()
        look = self.policy.active
        if want == "bright":
            service = "turn_on"
            data: dict[str, Any] = {
                "brightness_pct": look.brightness,
                "color_temp_kelvin": look.kelvin,
                "transition": 2,
            }
            why = f"atmosfera: neko je u kuhinji, {look.brightness}% / {look.kelvin} K"
        else:
            service = "turn_on" if scene.get("on", True) else "turn_off"
            data = (
                {**scene.get("data", {}), "transition": 2}
                if service == "turn_on"
                else {}
            )
            why = "atmosfera: niko u kuhinji, vraćam scenu atmosfere"
        res = await self._gw.async_execute(
            AGENT,
            ToolCall(
                "light",
                service,
                list(targets),
                data=data,
                task_id=new_task_id(),
                reason=why,
                budget_pool=BUDGET_POOL,
            ),
        )
        d.action = "mood_" + want
        d.reasons = [why]
        d.results = dict.fromkeys(targets, res.outcome.value)
        if res.outcome in (ExecutionOutcome.VERIFIED, ExecutionOutcome.EXECUTED):
            self._mood_shown = want
        self._remember(d)
        return d

    async def _act(
        self, plan: KitchenPlan, ctx: KitchenContext, d: KitchenDecision, now: float
    ) -> None:
        targets = [b for b in self.bulbs if self._state(b) in ("on", "off")]
        if not ctx.owned:
            d.results = dict.fromkeys(targets, "recommended")
            return
        last = self._last_action.get(plan.action)
        if last is not None and now - last < _MIN_ACTION_GAP_S:
            d.results = dict.fromkeys(targets, "waiting")
            return
        self._last_action[plan.action] = now
        self._acted_at = self._wall()
        if plan.action == "on":
            self._brain_on_at = self._acted_at
        service = "turn_off" if plan.action == "off" else "turn_on"
        data: dict[str, Any] = {}
        if plan.look is not None:
            data = {
                "brightness_pct": plan.look.brightness,
                "color_temp_kelvin": plan.look.kelvin,
                "transition": 2,
            }
        res = await self._gw.async_execute(
            AGENT,
            ToolCall(
                "light",
                service,
                list(targets),
                data=data,
                task_id=new_task_id(),
                reason="; ".join(plan.reasons),
                budget_pool=BUDGET_POOL,
            ),
        )
        d.results = dict.fromkeys(targets, res.outcome.value)
        self._learn_from_outcome(plan.action, res.outcome, ctx.lux)

    def _learn_from_outcome(
        self, action: str, outcome: ExecutionOutcome, lux: float | None
    ) -> None:
        if self.memory is None:
            return
        ok = outcome in (ExecutionOutcome.VERIFIED, ExecutionOutcome.EXECUTED)
        self.memory.remember(
            "episodic",
            f"kuhinja_{action}: {outcome.value} (svetlo {lux} lx)",
            source=f"{SOURCE} (izvršeno preko Gateway-a)",
            tags=["kitchen", f"action:kitchen_{action}"],
            data={"result": outcome.value, "lux": lux, "ok": ok, "ts": self._wall()},
            confidence=0.9 if ok else 0.5,
        )

    def _remember(self, d: KitchenDecision) -> None:
        prev = self.last
        self.last = d

        def key(x: KitchenDecision) -> tuple[Any, ...]:
            return (x.action, tuple(x.reasons[:1]), tuple(sorted(x.results.items())))

        if prev is None or key(prev) != key(d):
            self._audit.record("kitchen", agent=AGENT.agent_id, **d.as_dict())
        for listener in list(self.listeners):
            listener()


__all__ = [
    "DEFAULT_BULBS",
    "KitchenContext",
    "KitchenDecision",
    "KitchenLightEngine",
    "KitchenPlan",
    "KitchenPolicy",
    "Look",
    "band",
    "decide",
    "look_for",
]
