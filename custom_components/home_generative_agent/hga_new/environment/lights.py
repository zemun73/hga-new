"""
Lights: the brain decides about the lamps of a room from entities and memory.

This replaces a plain Home Assistant automation ("lux below X, turn on"). The
brain reads the room's light sensor, who is home, the time of day, the state
and ownership of every lamp, and what it learned from the user, then decides
and explains why. Every command goes through the Tool Gateway (agent
``lights``): permissions, kill switch, audit, verification.

What the brain remembers (and what it may not do with it):

* when the user switches a lamp by hand, it records source, time and the
  light level (``light:override``); an identical record within a minute is
  not written twice;
* a lamp the user turns off soon after the brain turned it on is a
  rejection: the brain leaves the lamps alone for a while, longer when it
  keeps happening. The pause always ends, so it is never a permanent ban;
* when the user keeps switching lamps on at a light level where the brain
  would not have, the brain raises its "dark" threshold toward that level,
  inside fixed bounds.

Memory only moves the threshold inside those bounds or makes the brain wait.
It never approves anything: the switch, "somebody is home", the time window,
the ownership flag and the manual lease are checked every time, and the
Gateway has the last word.
"""

from __future__ import annotations

import datetime as dt
import logging
import statistics
import time
from dataclasses import dataclass, field
from datetime import timedelta
from typing import TYPE_CHECKING, Any

from homeassistant.const import EVENT_STATE_CHANGED
from homeassistant.core import EventStateChangedData, callback
from homeassistant.helpers import area_registry as ar
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.event import async_track_time_interval
from homeassistant.util import dt as dt_util

from ..devices import dev  # noqa: TID252
from ..nano.act import capabilities  # noqa: TID252
from ..nano.guard import OutcomeGuard  # noqa: TID252
from ..nano.lead import LIGHT_SWITCH, LeadLog, answer, leads  # noqa: TID252
from ..nano.shadow import judge, level, lux_word, rule_command, time_word  # noqa: TID252
from ..types import (  # noqa: TID252
    AgentIdentity,
    ExecutionOutcome,
    PermissionLevel,
    ToolCall,
    new_task_id,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.core import Event, HomeAssistant

    from ..gateway import AuditLog, ToolGateway  # noqa: TID252
    from ..memory import MemoryStore  # noqa: TID252

LOGGER = logging.getLogger(__name__)
AGENT = AgentIdentity("lights", PermissionLevel.CONTROLLED_EXECUTION)
# The light engines have an hourly budget of their own, so the climate, the
# purifier and the rest cannot use it up and leave a room dark (set in the runtime).
BUDGET_POOL = "light-engines"
BUDGET_POOL_LIMIT = 120
INTERVAL = timedelta(seconds=60)
DEFAULT_AREA = "Dnevna soba"
DEFAULT_SWITCH = dev("input_boolean.lampe_dnevna_soba_po_osvetljenosti")
LAMP_WORD = "lamp"
# While this is on, Nano decides on the lamp rules instead of the large model.
NANO_SWITCH = LIGHT_SWITCH
SOURCE = "light engine"
_BAD = {"unknown", "unavailable", "none", ""}
_MIN_ACTION_GAP_S = 120.0
_SELF_WINDOW_S = 15.0  # a change this soon after our own command is ours
_NANO_GAP_S = 600.0  # Nano changes one lamp at most this often (no flip-flop)
_LEASE_ECHO_S = 120.0  # a lease set this soon after our command is our echo
_DAY_S = 86400.0
_LEARN_DAYS = 14
_REJECT_DAYS = 7
_REJECT_REPEAT = 3
_DEDUPE_S = 60.0
_KEEP_BRIGHTNESS = 3  # newest brightness choices kept per lamp and band
_EVENT_GAP_S = 120.0  # manual changes this close together are one decision


# The main light of the living room (the group, and both lights it is made of).
MAIN_LIGHTS = (
    dev("light.glavno_svetlo_dnevna_soba"),
    dev("light.dnevna_soba_glavno_svetlo_switch_1"),
    dev("light.dnevna_soba_glavno_svetlo_switch_2"),
)


@dataclass(frozen=True, slots=True)
class LightPolicy:
    """Thresholds and timings (defaults chosen with the user, 2026-12-10)."""

    on_below: float = 10.0
    off_above: float = 40.0
    on_for_s: float = 120.0
    off_for_s: float = 300.0
    window_start: dt.time = dt.time(7, 0)
    window_end: dt.time = dt.time(23, 30)
    manual_off_hold_s: float = 1800.0
    repeated_hold_s: float = 7200.0
    min_threshold: float = 5.0
    max_threshold: float = 25.0
    min_samples: int = 3
    off_margin: float = 20.0  # "bright" stays this far above "dark"
    day_brightness: int = 70  # percent when switching on, 07:00-21:00
    night_brightness: int = 40  # percent when switching on, 21:00-07:00
    night_start: dt.time = dt.time(21, 0)
    min_brightness: int = 10
    manual_hold_s: float = 1800.0  # hands off a lamp the user just touched
    evening_start: dt.time = dt.time(18, 0)  # a manual "off" after this stays off


@dataclass(slots=True)
class Lamp:
    """One lamp as the decision sees it."""

    entity_id: str
    state: str
    control: str  # control | recommend | held


@dataclass(slots=True)
class LightContext:
    """Everything one decision is based on."""

    lux: float | None
    enabled: bool
    home: bool
    now: dt.time
    dark_for_s: float
    bright_for_s: float
    lamps: list[Lamp]
    on_below: float
    off_above: float
    since_manual_off_s: float | None = None
    rejections: int = 0
    learned_brightness: dict[str, int] = field(default_factory=dict)
    evening_hold: bool = False  # switched off by hand in the evening: stay off
    sun_up: bool = True  # False after sunset: a bright reading is not daylight
    main_light_on: bool = False  # the room's own main light: not daylight either


@dataclass(slots=True)
class LightPlan:
    """What the policy decided and why."""

    action: str = "none"  # on | off | none
    targets: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    brightness: int | None = None


def band(now: dt.time, policy: LightPolicy) -> str:
    """Return "night" or "day" (brightness is learned separately for each)."""
    return (
        "night" if (now >= policy.night_start or now < policy.window_start) else "day"
    )


def target_brightness(
    now: dt.time, policy: LightPolicy, learned: dict[str, int]
) -> int:
    """Return the percent to switch on at: the user's last choice, else a default."""
    b = band(now, policy)
    if b in learned:
        return max(policy.min_brightness, min(100, learned[b]))
    return policy.night_brightness if b == "night" else policy.day_brightness


def in_window(now: dt.time, policy: LightPolicy) -> bool:
    """Return whether ``now`` is inside the hours the brain may switch on."""
    return policy.window_start <= now < policy.window_end


def effective_thresholds(
    policy: LightPolicy, learned_on_below: float | None
) -> tuple[float, float]:
    """Return (dark, bright) thresholds: learned value inside the fixed bounds."""
    dark = policy.on_below
    if learned_on_below is not None:
        dark = max(dark, min(policy.max_threshold, learned_on_below))
    return dark, max(policy.off_above, dark + policy.off_margin)


def _not_daylight(ctx: LightContext) -> str | None:
    """Say why a bright reading cannot be daylight, or ``None`` if it can be."""
    if ctx.main_light_on:
        return "gori glavno svetlo sobe"
    if not ctx.sun_up:
        return "je sunce zašlo"
    return None


def decide(ctx: LightContext, policy: LightPolicy) -> LightPlan:  # noqa: PLR0911, PLR0912
    """Decide on, off or nothing, with the reasons (pure, no side effects)."""
    plan = LightPlan()
    if not ctx.enabled:
        plan.reasons.append("prekidač je isključen")
        return plan
    if ctx.lux is None:
        plan.reasons.append("nema očitavanja svetla")
        return plan
    if not ctx.home:
        plan.reasons.append("niko nije kod kuće")
        return plan
    if ctx.lux < ctx.on_below:
        dark = f"mrak: {ctx.lux:g} lx < {ctx.on_below:g} lx"
        if ctx.dark_for_s < policy.on_for_s:
            plan.reasons.append(f"{dark}, čekam {policy.on_for_s:g} s")
            return plan
        if not in_window(ctx.now, policy):
            plan.reasons.append(f"{dark}, ali je van vremena za paljenje")
            return plan
        if ctx.evening_hold:
            plan.reasons.append(
                f"{dark}, ali je korisnik uveče ručno ugasio lampe: "
                f"ostaju ugašene do {policy.window_start:%H:%M}"
            )
            return plan
        hold = (
            policy.repeated_hold_s
            if ctx.rejections >= _REJECT_REPEAT
            else policy.manual_off_hold_s
        )
        if ctx.since_manual_off_s is not None and ctx.since_manual_off_s < hold:
            plan.reasons.append(
                f"{dark}, ali je korisnik skoro ručno ugasio lampu "
                f"(pauza {hold / 60:g} min)"
            )
            return plan
        off_lamps = [lamp for lamp in ctx.lamps if lamp.state == "off"]
        if not off_lamps:
            plan.reasons.append(f"{dark}, lampe su već upaljene")
            return plan
        plan.action = "on"
        plan.targets = [lamp.entity_id for lamp in off_lamps]
        plan.brightness = target_brightness(ctx.now, policy, ctx.learned_brightness)
        plan.reasons.append(
            f"{dark} {ctx.dark_for_s:.0f} s, kod kuće sam, jačina {plan.brightness}%"
        )
        return plan
    if ctx.lux > ctx.off_above:
        bright = f"svetlo: {ctx.lux:g} lx > {ctx.off_above:g} lx"
        if (why := _not_daylight(ctx)) is not None:
            plan.reasons.append(f"{bright}, ali {why}: to nije prirodno svetlo")
            return plan
        if ctx.bright_for_s < policy.off_for_s:
            plan.reasons.append(f"{bright}, čekam {policy.off_for_s:g} s")
            return plan
        on_lamps = [lamp for lamp in ctx.lamps if lamp.state == "on"]
        if not on_lamps:
            plan.reasons.append(f"{bright}, lampe su već ugašene")
            return plan
        plan.action = "off"
        plan.targets = [lamp.entity_id for lamp in on_lamps]
        plan.reasons.append(f"{bright} {ctx.bright_for_s:.0f} s")
        return plan
    plan.reasons.append(
        f"{ctx.lux:g} lx je između {ctx.on_below:g} i {ctx.off_above:g}: bez promene"
    )
    return plan


@dataclass(slots=True)
class LightDecision:
    """One evaluation, for the sensor, the service and the audit."""

    area: str = ""
    lux: float | None = None
    action: str = "none"
    reasons: list[str] = field(default_factory=list)
    lamps: list[dict[str, str]] = field(default_factory=list)
    results: dict[str, str] = field(default_factory=dict)
    on_below: float | None = None
    off_above: float | None = None
    learned: str | None = None
    brightness: int | None = None

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dict."""
        return {
            "area": self.area,
            "lux": self.lux,
            "action": self.action,
            "reasons": list(self.reasons),
            "lamps": list(self.lamps),
            "results": dict(self.results),
            "on_below": self.on_below,
            "off_above": self.off_above,
            "learned": self.learned,
            "brightness": self.brightness,
        }


def _num(value: Any) -> float | None:
    if value is None or str(value).lower() in _BAD:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class LightEngine:
    """Periodic, explainable control of the lamps of one area."""

    def __init__(  # noqa: PLR0913
        self,
        hass: HomeAssistant,
        gateway: ToolGateway,
        audit: AuditLog,
        *,
        memory: MemoryStore | None = None,
        policy: LightPolicy | None = None,
        area: str = DEFAULT_AREA,
        switch: str | None = DEFAULT_SWITCH,
        away: str | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
    ) -> None:
        """Nothing runs until ``async_start``."""
        self._hass = hass
        self._gw = gateway
        self._audit = audit
        self.memory = memory
        self.policy = policy or LightPolicy()
        self.area = area
        self.switch = switch
        self.away = away
        self._clock = clock
        self._wall = wall
        self._dark_since: float | None = None
        self._bright_since: float | None = None
        self._last_action: dict[str, float] = {}
        self._acted: dict[str, float] = {}  # lamp -> wall time of our command
        self.situation: list[tuple[str, dict[str, Any], str]] = []  # for Nano
        self.nano: Any = None  # asks the Nano server one line
        self.nano_log = LeadLog()
        self.nano_guard = OutcomeGuard()
        self._nano_at: dict[str, float] = {}  # lamp -> when Nano last changed it
        self._manual_at: dict[str, float] = {}  # lamp -> wall time the user touched it
        self._brain_on_at: dict[str, float] = {}
        self._manual_off: list[float] = []  # wall times, this and earlier runs
        self._rejections: list[float] = []
        self._recorded: dict[tuple[str, str], float] = {}
        self._lamps: set[str] = set()
        self._unsubs: list[Callable[[], None]] = []
        self.brain: Any = None  # LightBrain: judges the rule's proposal
        self.last: LightDecision | None = None
        self.listeners: list[Callable[[], None]] = []
        self._load_memory()

    def guard_now(self) -> float:
        """Return the time on the clock the outcome guard uses."""
        return self._wall()

    # -- lifecycle -------------------------------------------------------

    def has_area(self) -> bool:
        """Return whether the configured room exists in this home."""
        return ar.async_get(self._hass).async_get_area_by_name(self.area) is not None

    def async_start(self) -> None:
        """Evaluate every minute, when the light sensors change, and watch lamps."""

        async def _tick(_: Any) -> None:
            await self.async_evaluate()

        self._unsubs.append(async_track_time_interval(self._hass, _tick, INTERVAL))
        self._unsubs.append(
            self._hass.bus.async_listen(
                EVENT_STATE_CHANGED,
                self._lamp_changed,
                event_filter=self._is_lamp_event,
            )
        )
        self._hass.async_create_task(self._first_look())

    async def _first_look(self) -> None:
        self._refresh_entities()
        await self.async_evaluate()

    def async_stop(self) -> None:
        """Stop the timers and the listeners."""
        while self._unsubs:
            self._unsubs.pop()()

    # -- entities ----------------------------------------------------------

    def _area_entity_ids(self) -> list[str]:
        areas = ar.async_get(self._hass)
        area = areas.async_get_area_by_name(self.area)
        if area is None:
            return []
        ent_reg = er.async_get(self._hass)
        dev_reg = dr.async_get(self._hass)
        ids = {e.entity_id for e in er.async_entries_for_area(ent_reg, area.id)}
        for device in dr.async_entries_for_area(dev_reg, area.id):
            for entry in er.async_entries_for_device(ent_reg, device.id):
                if entry.area_id in (None, area.id):
                    ids.add(entry.entity_id)
        return sorted(ids)

    def _refresh_entities(self) -> tuple[list[str], list[str]]:
        """Return (lamps, light sensors) of the area and remember the lamps."""
        lamps: list[str] = []
        sensors: list[str] = []
        for eid in self._area_entity_ids():
            st = self._hass.states.get(eid)
            if st is None:
                continue
            if eid.startswith("light.") and LAMP_WORD in eid and "wiz" not in eid:
                lamps.append(eid)
            elif (
                eid.startswith("sensor.")
                and st.attributes.get("device_class") == "illuminance"
            ):
                sensors.append(eid)
        self._lamps = set(lamps)
        return lamps, sensors

    @callback
    def _is_lamp_event(self, data: Any) -> bool:
        return data.get("entity_id") in self._lamps

    def _is_on(self, eid: str | None) -> bool:
        st = self._hass.states.get(eid) if eid else None
        return bool(st and st.state == "on")

    def _lux(self, sensors: list[str]) -> float | None:
        values = [
            v
            for eid in sensors
            if (st := self._hass.states.get(eid)) is not None
            and (v := _num(st.state)) is not None
        ]
        return round(statistics.fmean(values), 1) if values else None

    def _home(self) -> bool:
        if self.away and self._is_on(self.away):
            return False
        people = self._hass.states.async_all("person")
        return not people or any(p.state == "home" for p in people)

    def _sun_up(self) -> bool:
        """Return whether it is daylight (unknown counts as daylight: old rule)."""
        st = self._hass.states.get("sun.sun")
        return st is None or st.state != "below_horizon"

    def _main_light_on(self) -> bool:
        """Return whether the room's own main light is on (it raises the lux)."""
        return any(
            (st := self._hass.states.get(eid)) is not None and st.state == "on"
            for eid in MAIN_LIGHTS
        )

    def _enabled(self) -> bool:
        if not self.switch:
            return True
        st = self._hass.states.get(self.switch)
        return st is None or st.state == "on"

    def _lease_held(self, eid: str, lease: str) -> bool:
        st = self._hass.states.get(lease)
        if st is None or st.state != "on":
            return False
        acted = self._acted.get(eid)
        if acted is not None:
            set_at = st.last_changed.timestamp()
            if 0 <= set_at - acted <= _LEASE_ECHO_S:
                return False  # the lease detector saw our own command
        return True

    def _control(self, eid: str) -> str:
        obj = eid.split(".", 1)[1]
        if not self._is_on(f"input_boolean.hga_preuzima_light_{obj}"):
            return "recommend"
        if self._lease_held(eid, f"input_boolean.hga_manual_lease_{obj}"):
            return "held"
        touched = self._manual_at.get(eid)
        if (
            touched is not None
            and 0 <= self._wall() - touched < self.policy.manual_hold_s
        ):
            return "held"  # the brain keeps its own lease; it needs no automation
        return "control"

    # -- memory --------------------------------------------------------------

    def _load_memory(self) -> None:
        if self.memory is None:
            return
        now = self._wall()
        for item in self.memory.recall_quiet(
            tags=["light", "light:manual_off"], limit=50
        ):
            ts = _num(item.data.get("ts"))
            if ts and now - ts < _REJECT_DAYS * _DAY_S:
                self._manual_off.append(ts)
        for item in self.memory.recall_quiet(
            tags=["light", "light:rejected"], limit=50
        ):
            ts = _num(item.data.get("ts"))
            if ts and now - ts < _REJECT_DAYS * _DAY_S:
                self._rejections.append(ts)

    def _learned_on_below(self) -> tuple[float | None, int]:
        """Return the light level where the user keeps switching lamps on."""
        if self.memory is None:
            return None, 0
        now = self._wall()
        samples = sorted(
            (ts, lux)
            for item in self.memory.recall_quiet(
                tags=["light", "light:manual_on"], limit=50
            )
            if (ts := _num(item.data.get("ts"))) is not None
            and now - ts < _LEARN_DAYS * _DAY_S
            and (lux := _num(item.data.get("lux"))) is not None
            and self.policy.on_below <= lux <= self.policy.max_threshold
        )
        # Switching three lamps on at once is one decision, not three.
        levels: list[float] = []
        last_ts: float | None = None
        for ts, lux in samples:
            if last_ts is None or ts - last_ts > _EVENT_GAP_S:
                levels.append(lux)
            last_ts = ts
        if len(levels) < self.policy.min_samples:
            return None, len(levels)
        return statistics.median(levels) + 1, len(levels)

    def _note(self, kind: str, eid: str, lux: float | None, *, text: str) -> None:
        """Remember what happened to a lamp (once per minute and kind)."""
        if self.memory is None:
            return
        now = self._wall()
        last = self._recorded.get((eid, kind))
        if last is not None and now - last < _DEDUPE_S:
            return
        self._recorded[(eid, kind)] = now
        stamp = dt_util.now().strftime("%H:%M")
        self.memory.remember(
            "episodic",
            f"{eid}: {text} u {stamp} (svetlo {lux if lux is not None else '?'} lx)",
            source=f"{SOURCE} (posmatrano: promena stanja lampe)",
            tags=["light", f"light:{kind}", f"entity:{eid}"],
            data={"ts": now, "lux": lux, "entity": eid, "hour": stamp[:2]},
            confidence=0.7,
        )

    @callback
    def _lamp_changed(self, event: Event[EventStateChangedData]) -> None:
        """Record a change nobody here asked for (the user, a wall switch)."""
        eid = event.data.get("entity_id", "")
        new = event.data.get("new_state")
        old = event.data.get("old_state")
        if new is None or old is None:
            return
        if new.state not in ("on", "off") or old.state not in ("on", "off"):
            return  # a lamp that came back from "unavailable" is not the user
        now = self._wall()
        acted = self._acted.get(eid)
        if acted is not None and 0 <= now - acted < _SELF_WINDOW_S:
            return
        # The lamps of a room move together: one correction, not one per lamp.
        if self.nano_guard.undone(self.area, now):
            self._audit.record("nano_paused", agent=AGENT.agent_id, area="lights")
            LOGGER.warning("Nano was corrected too often: the rules lead the lamps")
        lux = self.last.lux if self.last else None
        self._manual_at[eid] = now
        if new.state == old.state:
            if new.state == "on":
                self._note_brightness(eid, old, new, lux)
            return
        if new.state == "on":
            self._note("manual_on", eid, lux, text="ručno upaljena")
            self._note_brightness(eid, None, new, lux)
            return
        self._manual_off.append(now)
        self._note("manual_off", eid, lux, text="ručno ugašena")
        brain_on = self._brain_on_at.get(eid)
        if brain_on is not None and now - brain_on < self.policy.manual_off_hold_s:
            self._rejections.append(now)
            self._note(
                "rejected", eid, lux, text="odbijeno: ugašena posle mog paljenja"
            )

    def _note_brightness(self, eid: str, old: Any, new: Any, lux: float | None) -> None:
        """Remember the brightness the user chose (the last choice wins)."""
        raw = new.attributes.get("brightness")
        if raw is None or self.memory is None:
            return
        if old is not None and old.attributes.get("brightness") == raw:
            return
        pct = max(1, min(100, round(float(raw) / 2.55)))
        now = self._wall()
        last = self._recorded.get((eid, "brightness"))
        if last is not None and now - last < _DEDUPE_S:
            return
        self._recorded[(eid, "brightness")] = now
        hour = dt_util.now()
        b = band(hour.time(), self.policy)
        self.memory.remember(
            "preference",
            f"{eid}: korisnik je ručno podesio jačinu na {pct}% u {hour:%H:%M} ({b})",
            source=f"{SOURCE} (posmatrano: ručna promena jačine)",
            tags=["light", "light:brightness", f"band:{b}", f"entity:{eid}"],
            data={"ts": now, "pct": pct, "band": b, "lux": lux},
            confidence=0.7,
        )
        self._prune_brightness(eid, b)

    def _prune_brightness(self, eid: str, b: str) -> None:
        """Keep only the newest few choices per lamp and band (the last one wins)."""
        if self.memory is None:
            return
        found = self.memory.peek(["light:brightness", f"entity:{eid}", f"band:{b}"])
        found.sort(key=lambda i: _num(i.data.get("ts")) or 0.0, reverse=True)
        for old in found[_KEEP_BRIGHTNESS:]:
            self.memory.forget(old.id)

    def _learned_brightness(self) -> dict[str, int]:
        """Return the user's latest chosen percent per band (day, night)."""
        out: dict[str, int] = {}
        if self.memory is None:
            return out
        now = self._wall()
        items = sorted(
            (
                (ts, item)
                for item in self.memory.recall_quiet(
                    tags=["light", "light:brightness"], limit=50
                )
                if (ts := _num(item.data.get("ts"))) is not None
                and now - ts < _LEARN_DAYS * _DAY_S
            ),
            key=lambda x: x[0],
        )
        for _, item in items:  # oldest first, so the latest choice overwrites
            pct = _num(item.data.get("pct"))
            b = item.data.get("band")
            if pct is not None and b in ("day", "night"):
                out[b] = int(pct)
        return out

    # -- deciding ----------------------------------------------------------

    def _since_manual_off(self) -> float | None:
        now = self._wall()
        self._manual_off = [
            t for t in self._manual_off if now - t < _REJECT_DAYS * _DAY_S
        ]
        return now - max(self._manual_off) if self._manual_off else None

    def _evening_hold(self) -> bool:
        """
        Return True when the user switched a lamp off by hand this evening.

        Lamps then stay off until the morning window opens; after that the
        brain decides again. Looked up from the stored times, so it survives
        a restart.
        """
        if not self._manual_off:
            return False
        last = dt_util.as_local(dt_util.utc_from_timestamp(max(self._manual_off)))
        t = last.time()
        if not (t >= self.policy.evening_start or t < self.policy.window_start):
            return False
        until = last.replace(
            hour=self.policy.window_start.hour,
            minute=self.policy.window_start.minute,
            second=0,
            microsecond=0,
        )
        if until <= last:
            until += timedelta(days=1)
        return self._wall() < until.timestamp()

    def _rejection_count(self) -> int:
        now = self._wall()
        self._rejections = [
            t for t in self._rejections if now - t < _REJECT_DAYS * _DAY_S
        ]
        return len(self._rejections)

    def _dwell(self, lux: float | None, dark: float, bright: float, now: float) -> None:
        """Track how long it has been dark or bright (any gap restarts it)."""
        if lux is None:
            self._dark_since = self._bright_since = None
            return
        self._dark_since = (self._dark_since or now) if lux < dark else None
        self._bright_since = (self._bright_since or now) if lux > bright else None

    async def async_evaluate(self, *, act: bool = True) -> LightDecision:
        """Read, decide and (when allowed) switch; return the decision."""
        now = self._clock()
        lamps, sensors = self._refresh_entities()
        lux = self._lux(sensors)
        learned, samples = self._learned_on_below()
        dark, bright = effective_thresholds(self.policy, learned)
        self._dwell(lux, dark, bright, now)
        ctx = LightContext(
            lux=lux,
            enabled=self._enabled(),
            home=self._home(),
            now=dt_util.now().time(),
            dark_for_s=now - self._dark_since if self._dark_since else 0.0,
            bright_for_s=now - self._bright_since if self._bright_since else 0.0,
            lamps=[
                Lamp(e, self._hass.states.get(e).state, self._control(e))  # type: ignore[union-attr]
                for e in lamps
            ],
            on_below=dark,
            off_above=bright,
            since_manual_off_s=self._since_manual_off(),
            rejections=self._rejection_count(),
            learned_brightness=self._learned_brightness(),
            evening_hold=self._evening_hold(),
            sun_up=self._sun_up(),
            main_light_on=self._main_light_on(),
        )
        plan = decide(ctx, self.policy)
        self.nano_guard.review(self._wall())  # not undone in time: it was fine
        led: dict[str, str] = {}  # lamp Nano decided for -> what came of it
        if (
            act
            and self.nano is not None
            and ctx.enabled
            and ctx.lux is not None
            and leads(self._hass, NANO_SWITCH, self._wall())
            and not self.nano_guard.paused(self._wall())
        ):
            led = await self._nano_lead(plan, ctx, dark, bright, now)
            plan.targets = [e for e in plan.targets if e not in led]
            if not plan.targets:
                plan.action = "none"
            if led:
                plan.reasons.append("Nano vodi lampe")
        if plan.action != "none" and act and not led:
            if self.nano is not None and self._is_on(NANO_SWITCH):
                await self._ask_nano(plan, ctx, dark, bright)
            elif self.brain is not None:
                await self._ask_brain(plan, ctx, now)
        self.situation = self._situation(plan, ctx, dark, bright)
        d = LightDecision(
            area=self.area,
            lux=lux,
            action=plan.action,
            brightness=plan.brightness,
            reasons=list(plan.reasons),
            lamps=[
                {"entity": x.entity_id, "state": x.state, "control": x.control}
                for x in ctx.lamps
            ],
            on_below=dark,
            off_above=bright,
        )
        if learned is not None and dark > self.policy.on_below:
            d.learned = (
                f"naučeno: ručno paljenje oko {learned - 1:g} lx "
                f"({samples} puta u {_LEARN_DAYS} dana), prag {dark:g} lx"
            )
            self._remember_threshold(dark, samples)
        if plan.action != "none" and act:
            await self._act(plan, ctx, d, now, lux)
        d.results.update({e: r for e, r in led.items() if r != "keep"})
        self._remember(d)
        return d

    def _situation(
        self, plan: LightPlan, ctx: LightContext, dark: float, bright: float
    ) -> list[tuple[str, dict[str, Any], str]]:
        """Describe each lamp for Nano, with what the rule would do to it."""
        if ctx.lux is None:
            return []
        out = []
        learned = ctx.learned_brightness.get(band(ctx.now, self.policy))
        for lamp in ctx.lamps:
            st = self._hass.states.get(lamp.entity_id)
            if st is None or lamp.state not in ("on", "off"):
                continue
            caps = capabilities("light", dict(st.attributes))
            raw = _num(st.attributes.get("brightness"))
            device = {
                "kind": "light",
                "caps": caps,
                "state": lamp.state,
                "lvl": level(raw / 2.55) if raw and lamp.state == "on" else None,
                "lux": lux_word(ctx.lux, dark, bright),
                "home": int(ctx.home),
                "room": int(ctx.home),
                "time": time_word(ctx.now.hour, sun_up=ctx.sun_up),
                "hold": 1 if lamp.control == "held" else None,
                "pref": level(learned) if learned and "dim" in caps else None,
            }
            command = rule_command(plan.action, lamp.state)
            out.append((lamp.entity_id, device, command))
        return out

    def _nano_may_light(self, ctx: LightContext) -> bool:
        """Return whether a lamp may be switched on at all right now."""
        since = ctx.since_manual_off_s
        return (
            ctx.home
            and in_window(ctx.now, self.policy)
            and not ctx.evening_hold
            and (since is None or since >= self.policy.manual_off_hold_s)
        )

    async def _nano_lead(  # noqa: PLR0912
        self,
        plan: LightPlan,
        ctx: LightContext,
        dark: float,
        bright: float,
        now: float,
    ) -> dict[str, str]:
        """Do what Nano says for each lamp, whatever the rule proposes."""
        led: dict[str, str] = {}
        control = {x.entity_id: x.control for x in ctx.lamps}
        for eid, device, rule in self._situation(plan, ctx, dark, bright):
            if control.get(eid) != "control":
                continue
            got = await answer(self.nano, device)
            if got is None:
                break  # no answer: the rules decide for the lamps left
            command, value = got
            is_on = device["state"] == "on"
            data: dict[str, Any] = {}
            service = None
            if command == "off" and is_on:
                service = "turn_off"
            elif command in ("on", "set") and (is_on or self._nano_may_light(ctx)):
                pct = value
                if pct is None and not is_on:
                    pct = target_brightness(
                        ctx.now, self.policy, ctx.learned_brightness
                    )
                if not is_on or (pct is not None and level(pct) != device.get("lvl")):
                    service = "turn_on"
                    data = (
                        {"brightness_pct": pct}
                        if pct and "dim" in device["caps"]
                        else {}
                    )
                    if is_on and not data:
                        service = None
            led[eid] = "keep"
            does = {"turn_on": "on", "turn_off": "off"}.get(service or "", "keep")
            self.nano_guard.compare(same=does == rule)
            said = command if value is None else f"{command} {value}"
            if service is None:
                if rule != "keep":
                    self.nano_log.add(eid, said, f"ostaje (pravilo {rule})", device)
                continue
            last = self._nano_at.get(eid)
            if last is not None and now - last < _NANO_GAP_S:
                led[eid] = "waiting"
                continue
            self._nano_at[eid] = now
            self._acted[eid] = self._wall()
            if service == "turn_on":
                self._brain_on_at[eid] = self._acted[eid]
            res = await self._gw.async_execute(
                AGENT,
                ToolCall(
                    "light",
                    service,
                    [eid],
                    data=data,
                    task_id=new_task_id(),
                    reason=f"Nano: {said} (pravilo {rule})",
                    budget_pool=BUDGET_POOL,
                ),
            )
            led[eid] = res.outcome.value
            if res.ok:
                self.nano_guard.start(self.area, self._wall())
            self.nano_log.add(
                eid, said, f"{res.outcome.value} (pravilo {rule})", device
            )
        return led

    async def _ask_nano(
        self, plan: LightPlan, ctx: LightContext, dark: float, bright: float
    ) -> None:
        """Let Nano confirm or stop the rule, and choose the brightness."""
        for entity, device, rule in self._situation(plan, ctx, dark, bright):
            if rule == "keep":
                continue
            verdict = await judge(self.nano, device, rule)
            if verdict is None:
                plan.reasons.append("Nano ne odgovara: važi pravilo")
                return
            go, brightness = verdict
            if not go:
                plan.reasons.append(f"Nano: ne sada ({entity})")
                plan.action = "none"
                plan.targets = []
                return
            if brightness:
                plan.brightness = brightness
            plan.reasons.append("Nano potvrdio")
            return  # the lamps of a room move together

    async def _ask_brain(self, plan: LightPlan, ctx: LightContext, now: float) -> None:
        """Let the model confirm, soften or veto what the rules propose."""
        from ..light_brain import LightFacts  # noqa: PLC0415, TID252

        facts = LightFacts(
            area=self.area,
            lux=ctx.lux,
            hour=f"{ctx.now:%H:%M}",
            home=ctx.home,
            sun_up=ctx.sun_up,
            main_light_on=ctx.main_light_on,
            lamps=tuple((x.entity_id, x.state) for x in ctx.lamps),
            action=plan.action,
            brightness=plan.brightness,
            reasons="; ".join(plan.reasons),
        )
        verdict = await self.brain.review(facts, now)
        if verdict is None:
            return
        if not verdict.do:
            plan.reasons.append(f"AI: ne sada ({verdict.why})")
            plan.action = "none"
            plan.targets = []
            return
        if plan.action == "on" and verdict.brightness:
            plan.brightness = verdict.brightness
        plan.reasons.append(f"AI potvrdio ({verdict.why})")

    def _remember_threshold(self, threshold: float, samples: int) -> None:
        if self.memory is None:
            return
        self.memory.remember(
            "preference",
            f"Prag mraka za lampe u prostoriji {self.area}: {threshold:g} lx "
            f"(korisnik je ručno palio lampe {samples} puta pri tom svetlu)",
            source=f"{SOURCE} (naučeno iz ručnih paljenja)",
            tags=["light", "light:threshold"],
            data={"on_below": threshold, "samples": samples, "ts": self._wall()},
            confidence=min(0.9, 0.5 + 0.1 * samples),
            key=f"light-threshold:{self.area}",
        )

    async def _act(
        self,
        plan: LightPlan,
        ctx: LightContext,
        d: LightDecision,
        now: float,
        lux: float | None,
    ) -> None:
        by_id = {x.entity_id: x for x in ctx.lamps}
        last = self._last_action.get(plan.action)
        if last is not None and now - last < _MIN_ACTION_GAP_S:
            d.results = dict.fromkeys(plan.targets, "waiting")
            return
        self._last_action[plan.action] = now
        service = "turn_on" if plan.action == "on" else "turn_off"
        data = {"brightness_pct": plan.brightness} if plan.brightness else {}
        task = new_task_id()
        reason = "; ".join(plan.reasons)
        for eid in plan.targets:
            control = by_id[eid].control
            if control != "control":
                d.results[eid] = "recommended" if control == "recommend" else "held"
                continue
            self._acted[eid] = self._wall()
            if plan.action == "on":
                self._brain_on_at[eid] = self._acted[eid]
            res = await self._gw.async_execute(
                AGENT,
                ToolCall(
                    "light",
                    service,
                    [eid],
                    data=dict(data),
                    task_id=task,
                    reason=reason,
                    budget_pool=BUDGET_POOL,
                ),
            )
            d.results[eid] = res.outcome.value
            self._learn_from_outcome(plan.action, eid, res.outcome, lux)

    def _learn_from_outcome(
        self, action: str, eid: str, outcome: ExecutionOutcome, lux: float | None
    ) -> None:
        if self.memory is None:
            return
        ok = outcome in (ExecutionOutcome.VERIFIED, ExecutionOutcome.EXECUTED)
        self.memory.remember(
            "episodic",
            f"lampe_{action}: {eid} {outcome.value} (svetlo {lux} lx)",
            source=f"{SOURCE} (izvršeno preko Gateway-a)",
            tags=["light", f"action:lights_{action}", f"entity:{eid}"],
            data={"result": outcome.value, "lux": lux, "ok": ok, "ts": self._wall()},
            confidence=0.9 if ok else 0.5,
        )

    def _remember(self, d: LightDecision) -> None:
        prev = self.last
        self.last = d

        def key(x: LightDecision) -> tuple[Any, ...]:
            return (x.action, tuple(x.reasons[:1]), tuple(sorted(x.results.items())))

        if prev is None or key(prev) != key(d):
            self._audit.record("lights", agent=AGENT.agent_id, **d.as_dict())
        for listener in list(self.listeners):
            listener()


__all__ = [
    "AGENT",
    "DEFAULT_AREA",
    "DEFAULT_SWITCH",
    "LightContext",
    "LightDecision",
    "LightEngine",
    "LightPlan",
    "LightPolicy",
    "band",
    "decide",
    "effective_thresholds",
    "in_window",
    "target_brightness",
]
