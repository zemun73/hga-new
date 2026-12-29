# ruff: noqa: E501, RUF001
# ruff: noqa: PLR0912, PLR0913, FBT001, ARG001, D401
"""
LG air conditioner: the three-zone regulation as deterministic logic.

This is the user's regulation written down once, in code the Logic Engine can
run without a language model, and in the Memory Store so Iceman knows it:

* zone A, outside below 15 C: heat when the room is below a threshold that
  depends on the outside temperature (22 / 22.5 / 23 / 23.5), target 24 C, fan
  auto, off at 24 C or more; BOOST (fan high) once per heating cycle when the
  outside is -5 C or below and the room warms by less than 0.2 C in 15 min;
* zone B, 15 to 27 C: heat below 22 C, cool from 26 C (target 25 C, fan
  medium) until 24 C, nothing in between unless cooling is already running;
* zone C, above 27 C: heating is forbidden; cool from 26 C, hold between 24
  and 26 when already cooling, off at 24 C or less.

It runs in shadow only. It reads the sensors (with a verdict on every reading),
decides, remembers why, and asks the Gateway whether it *would* let the command
through. It never executes: the production climate control stays where it is
and nothing here changes it. ``decide`` is pure: the room, the device and the
cycle state go in, the decision and the next state come out.

Cycle state (BOOST used, reference temperature and time, last mode change,
user hold) lives in this object and in the runtime's own saved state: no Home
Assistant helper entities.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import timedelta
from typing import TYPE_CHECKING, Any

from homeassistant.core import EventStateChangedData, callback
from homeassistant.helpers.event import (
    async_call_later,
    async_track_state_change_event,
    async_track_time_interval,
)

from ..devices import dev  # noqa: TID252
from ..types import ToolCall, new_task_id  # noqa: TID252
from .context import automations_for
from .engine import AGENT
from .readings import Reading, read

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.core import Event, HomeAssistant

    from ..gateway import AuditLog, ToolGateway  # noqa: TID252
    from ..memory import MemoryStore  # noqa: TID252

LOGGER = logging.getLogger(__name__)
CLIMATE = dev("climate.daljinac_lg")
INDOOR = dev("sensor.smart_ir_with_t_h_sensor_temperature")
OUTDOOR = dev("sensor.t_h_sensor_temperature")
OWNER_FLAG = dev("input_boolean.hga_preuzima_klimu")
SOURCE_SPEC = "korisnička specifikacija regulacije LG klime (2026-12-10)"
SOURCE_CODE = "HGA Logic Engine (climate)"
VERIFIED = "2026-12-10"
_BAD = {"unknown", "unavailable", "none", ""}
_TICK = timedelta(minutes=5)  # only for the BOOST timers and stale sensors


@dataclass(frozen=True)
class ClimatePolicy:
    """Every number of the regulation in one place."""

    cold_below: float = 15.0  # outside below this: zone A
    hot_above: float = 27.0  # outside above this: zone C
    heat_thresholds: tuple[tuple[float, float], ...] = (  # (outside >, heat below)
        (8.0, 22.0),
        (-0.0001, 22.5),  # 0 C and up to 8 C inclusive
        (-5.0, 23.0),  # -5 C up to just below 0 C
    )
    heat_threshold_coldest: float = 23.5  # outside below -5 C
    heat_off_at: float = 24.0
    heat_target: float = 24.0
    transition_heat_below: float = 22.0  # zone B
    cool_on_at: float = 26.0
    cool_off_at: float = 24.0
    cool_target: float = 25.0
    heat_fan: str = "auto"
    cool_fan: str = "medium"
    boost_outside_max: float = -5.0
    boost_min_rise: float = 0.2
    boost_window_s: float = 900.0
    boost_fan: str = "high"
    # Not in the specification: documented as assumptions in the memory.
    boost_release_rise: float = 0.5
    boost_max_s: float = 1800.0
    mode_gap_s: float = 120.0
    repeat_s: float = 900.0
    user_hold_s: float = 1800.0
    max_age_s: float = 3600.0
    indoor_range: tuple[float, float] = (-10.0, 50.0)
    outdoor_range: tuple[float, float] = (-40.0, 55.0)


@dataclass(frozen=True)
class Setting:
    """What the AC should be set to."""

    hvac: str
    target: float | None = None
    fan: str | None = None

    def as_dict(self) -> dict[str, Any]:
        """Return a plain dict."""
        return asdict(self)


@dataclass
class CycleState:
    """Temporary regulation state. Kept in the runtime, never in HA helpers."""

    in_cycle: bool = False
    cycle: int = 0
    boost_used: bool = False
    boost_active: bool = False
    boost_since: float | None = None
    boost_ref: float | None = None
    ref_temp: float | None = None
    ref_since: float | None = None
    last_mode_change: float | None = None
    user_hold_until: float | None = None
    last_signature: str | None = None
    last_signature_at: float | None = None

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dict."""
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> CycleState:
        """Rebuild from a saved dict; unknown or bad keys are ignored."""
        base = cls()
        for key, value in (raw or {}).items():
            if hasattr(base, key) and isinstance(
                value, (bool, int, float, str, type(None))
            ):
                setattr(base, key, value)
        return base


@dataclass(frozen=True)
class Device:
    """The AC as seen now."""

    state: str | None
    target: float | None = None
    fan: str | None = None
    assumed: bool = False


@dataclass
class ClimateDecision:
    """One decision: what, why, and how sure we are of the device state."""

    action: str = "none"  # none | heat | cool | off | boost | unboost
    zone: str | None = None
    setting: Setting | None = None
    reasons: list[str] = field(default_factory=list)
    indoor: float | None = None
    outdoor: float | None = None
    usable: bool = True
    # "confirmed" = the device says so; "assumed" = IR remote, what we sent is
    # all we know; "unavailable" = no state.
    device_state: str = "unavailable"

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dict."""
        return {
            "action": self.action,
            "zone": self.zone,
            "setting": self.setting.as_dict() if self.setting else None,
            "reasons": list(self.reasons),
            "indoor": self.indoor,
            "outdoor": self.outdoor,
            "usable": self.usable,
            "device_state": self.device_state,
        }


def zone(outdoor: float, p: ClimatePolicy) -> str:
    """Return A (cold), B (transition) or C (very warm)."""
    if outdoor < p.cold_below:
        return "A"
    return "B" if outdoor <= p.hot_above else "C"


def heat_threshold(outdoor: float, p: ClimatePolicy) -> float:
    """Return the room temperature below which heating starts (zone A)."""
    for above, threshold in p.heat_thresholds:
        if outdoor > above:
            return threshold
    if outdoor >= -5.0:  # noqa: PLR2004
        return p.heat_thresholds[-1][1]
    return p.heat_threshold_coldest


def _heat() -> Setting:
    return Setting("heat", 24.0, "auto")


def decide(  # noqa: PLR0911, PLR0915
    indoor: float | None,
    outdoor: float | None,
    device: Device,
    state: CycleState,
    now: float,
    policy: ClimatePolicy | None = None,
) -> tuple[ClimateDecision, CycleState]:
    """Return the decision and the next cycle state. Pure; no side effects."""
    p = policy or ClimatePolicy()
    st = replace(state)
    d = ClimateDecision(indoor=indoor, outdoor=outdoor)
    if device.state is None or device.state in _BAD:
        d.usable = False
        d.reasons.append("klima nedostupna: ne donosim odluku")
        return d, st
    d.device_state = "assumed" if device.assumed else "confirmed"
    if indoor is None or outdoor is None:
        d.usable = False
        d.reasons.append("temperatura nije pouzdana: ne donosim novu odluku")
        return d, st
    heating = device.state == "heat"
    cooling = device.state == "cool"
    z = zone(outdoor, p)
    d.zone = z
    if not heating and st.in_cycle:  # the heating cycle ended
        st.in_cycle = False
        st.boost_used = st.boost_active = False
        st.boost_since = st.boost_ref = st.ref_temp = st.ref_since = None
    if st.user_hold_until is not None and now < st.user_hold_until:
        left = int((st.user_hold_until - now) // 60) + 1
        d.reasons.append(f"prioritet korisnika: čekam još oko {left} min")
        return d, st
    want = _wanted(d, z, indoor, outdoor, heating, cooling, p)
    if want is None:  # nothing to change: the heating cycle may need BOOST
        if heating and z == "A":
            _boost(d, st, indoor, outdoor, device, now, p)
        return d, st
    action, setting = want
    # Never leave heating straight into cooling or the other way round.
    if (action == "heat" and cooling) or (action == "cool" and heating):
        action, setting = "off", Setting("off")
        d.reasons.append("bezbedan redosled promene režima: prvo OFF, zatim novi režim")
    if action in ("heat", "cool") and device.state == "off":
        gap = st.last_mode_change
        if gap is not None and now - gap < p.mode_gap_s:
            d.reasons.append("čekam bezbedan razmak posle promene režima")
            return d, st
    if _already(device, setting):
        d.reasons.append("klima je već u željenom stanju")
        return d, st
    sig = f"{action}:{setting.hvac}:{setting.target}:{setting.fan}"
    if (
        st.last_signature == sig
        and st.last_signature_at is not None
        and now - st.last_signature_at < p.repeat_s
    ):
        d.reasons.append("ista komanda je nedavno poslata: ne ponavljam")
        return d, st
    d.action, d.setting = action, setting
    st.last_signature, st.last_signature_at = sig, now
    if action in ("heat", "cool", "off"):
        st.last_mode_change = now
    if action == "heat":
        st.in_cycle, st.cycle = True, st.cycle + 1
        st.boost_used = st.boost_active = False
        st.boost_since = st.boost_ref = None
        st.ref_temp, st.ref_since = indoor, now
    if action == "off":
        st.in_cycle = False
        st.boost_used = st.boost_active = False
        st.boost_since = st.boost_ref = st.ref_temp = st.ref_since = None
    if device.assumed:
        d.reasons.append("IR komanda: poslato nije isto što i potvrđeno")
    return d, st


def _already(device: Device, setting: Setting) -> bool:
    if device.state != setting.hvac:
        return False
    if setting.hvac == "off":
        return True
    return device.target == setting.target and device.fan == setting.fan


def _wanted(  # noqa: PLR0911
    d: ClimateDecision,
    z: str,
    indoor: float,
    outdoor: float,
    heating: bool,
    cooling: bool,
    p: ClimatePolicy,
) -> tuple[str, Setting] | None:
    """Return (action, setting) the regulation asks for now, or None."""
    if z == "A":
        if heating:
            if indoor >= p.heat_off_at:
                d.reasons.append(
                    f"zona A: {indoor:g} °C ≥ {p.heat_off_at:g}: kraj ciklusa"
                )
                return "off", Setting("off")
            return None
        if cooling:
            d.reasons.append("zona A: hladno napolju, hlađenje se gasi")
            return "off", Setting("off")
        below = heat_threshold(outdoor, p)
        if indoor < below:
            d.reasons.append(
                f"zona A: napolju {outdoor:g} °C, unutra {indoor:g} < {below:g}: grejanje"
            )
            return "heat", _heat()
        d.reasons.append(f"zona A: unutra {indoor:g} ≥ {below:g}, bez grejanja")
        return None
    if z == "B":
        if heating:
            if indoor >= p.heat_off_at:
                d.reasons.append(
                    f"zona B: {indoor:g} °C ≥ {p.heat_off_at:g}: kraj grejanja"
                )
                return "off", Setting("off")
            return None  # hysteresis: a started heating runs to the off threshold
        if cooling:
            if indoor <= p.cool_off_at:
                d.reasons.append(
                    f"zona B: {indoor:g} °C ≤ {p.cool_off_at:g}: kraj hlađenja"
                )
                return "off", Setting("off")
            d.reasons.append("zona B: hlađenje je aktivno, održavam (24–26 °C)")
            return None
        if indoor < p.transition_heat_below:
            d.reasons.append(
                f"zona B: unutra {indoor:g} < {p.transition_heat_below:g}: grejanje"
            )
            return "heat", _heat()
        if indoor >= p.cool_on_at:
            d.reasons.append(f"zona B: unutra {indoor:g} ≥ {p.cool_on_at:g}: hlađenje")
            return "cool", Setting("cool", p.cool_target, p.cool_fan)
        d.reasons.append("zona B: 22–26 °C, klima ostaje isključena")
        return None
    # zone C: heating is forbidden
    if heating:
        d.reasons.append("zona C: grejanje je zabranjeno, gasim")
        return "off", Setting("off")
    if cooling:
        if indoor <= p.cool_off_at:
            d.reasons.append(
                f"zona C: {indoor:g} °C ≤ {p.cool_off_at:g}: kraj hlađenja"
            )
            return "off", Setting("off")
        d.reasons.append("zona C: hlađenje je aktivno, održavam")
        return None
    if indoor >= p.cool_on_at:
        d.reasons.append(f"zona C: unutra {indoor:g} ≥ {p.cool_on_at:g}: hlađenje")
        return "cool", Setting("cool", p.cool_target, p.cool_fan)
    d.reasons.append("zona C: nije dovoljno toplo za hlađenje")
    return None


def _boost(
    d: ClimateDecision,
    st: CycleState,
    indoor: float,
    outdoor: float,
    device: Device,
    now: float,
    p: ClimatePolicy,
) -> None:
    """BOOST: fan high when a very cold day's heating does not warm the room."""
    if not st.in_cycle:  # a cycle we did not start (the user's, the old automation)
        st.in_cycle, st.cycle = True, st.cycle + 1
        st.ref_temp, st.ref_since = indoor, now
    if st.boost_active:
        rise = indoor - (st.boost_ref if st.boost_ref is not None else indoor)
        long = st.boost_since is not None and now - st.boost_since >= p.boost_max_s
        if rise >= p.boost_release_rise or long:
            st.boost_active = False
            d.action = "unboost"
            d.setting = Setting("heat", p.heat_target, p.heat_fan)
            d.reasons.append("BOOST je kompenzovao: ventilator nazad na AUTO")
        return
    if st.boost_used or outdoor > p.boost_outside_max:
        return
    if st.ref_temp is None or st.ref_since is None:
        st.ref_temp, st.ref_since = indoor, now
        return
    if now - st.ref_since < p.boost_window_s:
        return
    rise = indoor - st.ref_temp
    if rise < p.boost_min_rise:
        st.boost_used = st.boost_active = True
        st.boost_since, st.boost_ref = now, indoor
        d.action = "boost"
        d.setting = Setting("heat", p.heat_target, p.boost_fan)
        d.reasons.append(
            f"BOOST: napolju {outdoor:g} °C, soba +{rise:.1f} °C za "
            f"{int((now - st.ref_since) // 60)} min: ventilator HIGH"
        )
        return
    st.ref_temp, st.ref_since = indoor, now  # warming up fine: measure again


def to_call(d: ClimateDecision, entity_id: str) -> list[ToolCall]:
    """Return the Gateway calls a decision would need (nothing is sent here)."""
    if d.setting is None:
        return []
    s = d.setting
    task = new_task_id()
    reason = "; ".join(d.reasons)[:300]
    calls = [
        ToolCall(
            "climate",
            "set_hvac_mode",
            [entity_id],
            {"hvac_mode": s.hvac},
            task_id=task,
            reason=reason,
            origin="logic-engine",
        )
    ]
    if s.hvac != "off" and d.action in ("heat", "cool"):
        calls.append(
            ToolCall(
                "climate",
                "set_temperature",
                [entity_id],
                {"temperature": s.target},
                task_id=task,
                reason=reason,
                origin="logic-engine",
            )
        )
    if s.fan:
        calls.append(
            ToolCall(
                "climate",
                "set_fan_mode",
                [entity_id],
                {"fan_mode": s.fan},
                task_id=task,
                reason=reason,
                origin="logic-engine",
            )
        )
    if d.action in ("boost", "unboost"):
        calls = [c for c in calls if c.service == "set_fan_mode"]
    return calls


class ClimateShadow:
    """Shadow runner: reads, decides, remembers, asks the Gateway; never acts."""

    def __init__(
        self,
        hass: HomeAssistant,
        gateway: ToolGateway,
        audit: AuditLog,
        *,
        memory: MemoryStore | None = None,
        climate: str = CLIMATE,
        indoor: str = INDOOR,
        outdoor: str = OUTDOOR,
        owner: str | None = OWNER_FLAG,
        policy: ClimatePolicy | None = None,
        state: dict[str, Any] | None = None,
        persist: Callable[[], object] | None = None,
        wall: Callable[[], float] = time.time,
    ) -> None:
        """Nothing runs until ``async_start``."""
        self._hass = hass
        self._gw = gateway
        self._audit = audit
        self.memory = memory
        self.climate = climate
        self.indoor = indoor
        self.outdoor = outdoor
        self.owner = owner
        self.policy = policy or ClimatePolicy()
        self.state = CycleState.from_dict(state)
        self._persist = persist
        self._wall = wall
        self.last: ClimateDecision | None = None
        self.detail: dict[str, Any] = {}
        self.metrics = {"events": 0, "passes": 0, "llm_calls": 0, "commands": 0}
        self.listeners: list[Callable[[], None]] = []
        self._unsubs: list[Callable[[], None]] = []
        self._timer: Callable[[], None] | None = None
        self._seen: tuple[Any, ...] = ()
        self._remembered: tuple[Any, ...] = ()

    # -- lifecycle -------------------------------------------------------

    def async_start(self) -> None:
        """Run on sensor changes, plus a slow tick for timers and stale data."""
        self._unsubs.append(
            async_track_state_change_event(
                self._hass,
                [self.indoor, self.outdoor, self.climate],
                self._changed,
            )
        )

        async def _tick(_: Any) -> None:
            await self.async_evaluate()

        self._unsubs.append(async_track_time_interval(self._hass, _tick, _TICK))
        self._hass.async_create_task(self.async_evaluate())

    def async_stop(self) -> None:
        """Stop listeners and timers."""
        while self._unsubs:
            self._unsubs.pop()()
        if self._timer:
            self._timer()
            self._timer = None

    @callback
    def _changed(self, event: Event[EventStateChangedData]) -> None:
        new = event.data.get("new_state")
        old = event.data.get("old_state")
        if new is None:
            return
        self.metrics["events"] += 1
        key = (event.data.get("entity_id"), new.state, new.last_updated)
        if key == self._seen:
            return  # the same event twice
        self._seen = key
        self._note_user(event.data.get("entity_id"), old, new)
        if self._timer:
            self._timer()

        async def _go(_: Any) -> None:
            self._timer = None
            await self.async_evaluate()

        self._timer = async_call_later(self._hass, 0.5, _go)

    def _note_user(self, entity_id: str | None, old: Any, new: Any) -> None:
        """A user change on the AC gives the user priority for a while."""
        if entity_id != self.climate or old is None:
            return
        if old.state in _BAD or new.state in _BAD or old.state == new.state:
            return
        if new.context.user_id is None:
            return  # an automation or the brain, not a person
        self.state.user_hold_until = self._wall() + self.policy.user_hold_s
        self._save()

    # -- deciding ---------------------------------------------------------

    def _device(self) -> Device:
        st = self._hass.states.get(self.climate)
        if st is None or st.state in _BAD:
            return Device(None)
        target = st.attributes.get("temperature")
        return Device(
            st.state,
            float(target) if isinstance(target, (int, float)) else None,
            st.attributes.get("fan_mode"),
            bool(st.attributes.get("assumed_state")),
        )

    def _readings(self, now: float) -> tuple[Reading, Reading]:
        p = self.policy
        return (
            read(
                self._hass,
                self.indoor,
                now=now,
                max_age_s=p.max_age_s,
                plausible=p.indoor_range,
            ),
            read(
                self._hass,
                self.outdoor,
                now=now,
                max_age_s=p.max_age_s,
                plausible=p.outdoor_range,
            ),
        )

    async def async_evaluate(self) -> ClimateDecision:
        """Read, decide, check with the Gateway (never execute), remember."""
        now = self._wall()
        self.metrics["passes"] += 1
        t_in, t_out = self._readings(now)
        decision, nxt = decide(
            t_in.value if t_in.ok else None,
            t_out.value if t_out.ok else None,
            self._device(),
            self.state,
            now,
            self.policy,
        )
        for r in (t_in, t_out):
            if not r.ok:
                decision.reasons.append(r.why())
        changed = nxt != self.state
        self.state = nxt
        detail: dict[str, Any] = {
            "mode": "shadow",
            "would_send": [],
            "competing": self._competing(now),
        }
        for call in to_call(decision, self.climate):
            verdict = await self._gw.async_authorize(AGENT, call)
            detail["would_send"].append(
                {
                    "service": f"{call.domain}.{call.service}",
                    "data": dict(call.data),
                    "gateway_allows": verdict.allowed,
                    "gateway_reason": None if verdict.allowed else verdict.reason,
                }
            )
        self.last, self.detail = decision, detail
        if changed:
            self._save()
        self._remember(decision, detail)
        for listener in list(self.listeners):
            listener()
        return decision

    def _competing(self, now: float) -> list[str]:
        out: list[str] = []
        if self.owner:
            st = self._hass.states.get(self.owner)
            if st is not None and st.state == "on":
                out.append(
                    f"{self.owner} je uključen: postojeći HGA environment engine upravlja klimom"
                )
        try:
            infos = automations_for(self._hass, self.climate, now=now)
        except Exception:  # noqa: BLE001
            infos = []
        out.extend(
            f"{i.entity_id} (uključena automatizacija)" for i in infos if i.enabled
        )
        return out

    def _save(self) -> None:
        if self._persist is not None:
            self._persist()

    def _remember(self, d: ClimateDecision, detail: dict[str, Any]) -> None:
        key = (d.action, d.zone, tuple(d.reasons[:1]), d.usable)
        if key == self._remembered:
            return
        self._remembered = key
        if detail.get("competing"):
            return  # another engine leads the climate: only shown in the status
        self._audit.record(
            "logic_climate", agent=AGENT.agent_id, **d.as_dict(), **detail
        )
        if self.memory is None or (d.action == "none" and d.usable):
            return
        text = (
            f"klima (shadow): {d.action}, zona {d.zone}, unutra {d.indoor}, napolju {d.outdoor}"
            if d.usable
            else f"klima (shadow): bez odluke, {d.reasons[0] if d.reasons else ''}"
        )
        self.memory.remember(
            "episodic",
            text,
            source=f"{SOURCE_CODE} (deterministička odluka, bez LLM)",
            tags=["climate", "climate:decision", f"entity:{self.climate}"],
            data={"decision": d.as_dict(), "ts": self._wall(), "executed": False},
            confidence=0.8,
        )

    def status(self) -> dict[str, Any]:
        """Return the last decision, what it would send and the cycle state."""
        return {
            "mode": "shadow",
            "decision": self.last.as_dict() if self.last else None,
            **self.detail,
            "cycle_state": self.state.as_dict(),
            "metrics": dict(self.metrics),
        }


# -- knowledge for the Memory Store --------------------------------------------


def _item(
    key: str,
    text: str,
    category: str,
    *,
    status: str = "potvrđeno",
    source: str = SOURCE_SPEC,
    confidence: float = 1.0,
    data: dict[str, Any] | None = None,
    kind: str = "semantic",
) -> dict[str, Any]:
    return {
        "key": f"climate-{key}",
        "kind": kind,
        "text": text,
        "source": source,
        "confidence": confidence,
        "tags": [
            "climate",
            "climate:knowledge",
            f"climate:{category}",
            f"entity:{CLIMATE}",
        ],
        "data": {
            "status": status,
            "verified": VERIFIED,
            "category": category,
            **(data or {}),
        },
    }


def climate_knowledge(p: ClimatePolicy | None = None) -> list[dict[str, Any]]:
    """Return the LG climate knowledge, sorted into the five kinds of knowing."""
    p = p or ClimatePolicy()
    return [
        _item(
            "summary",
            "LG klima (climate.daljinac_lg): tri spoljne zone. A <15 °C grejanje (prag "
            "22/22,5/23/23,5 °C po spoljnoj, cilj 24, fan auto, kraj ≥24, BOOST ≤-5 °C). "
            "B 15–27 °C: grejanje <22, hlađenje ≥26 do 24 (cilj 25, fan medium). "
            "C >27 °C: bez grejanja, hlađenje ≥26 do 24. Detalji: tagovi climate:knowledge.",
            "summary",
            data={"entities": [CLIMATE, INDOOR, OUTDOOR]},
        ),
        _item(
            "identity",
            f"LG klima je {CLIMATE} (IR daljinac, stanje je pretpostavljeno: poslata komanda nije "
            f"potvrda fizičkog rada). Unutrašnja temperatura: {INDOOR}. Spoljašnja: {OUTDOOR}.",
            "identity",
            data={
                "climate": CLIMATE,
                "indoor": INDOOR,
                "outdoor": OUTDOOR,
                "assumed_state": True,
            },
        ),
        _item(
            "zones",
            "Zona A: spoljna <15 °C. Zona B: 15–27 °C uključivo. Zona C: >27 °C.",
            "confirmed_rule",
            data={"cold_below": p.cold_below, "hot_above": p.hot_above},
        ),
        _item(
            "heat-thresholds",
            "Grejanje u zoni A kreće kad je unutra: <22 °C (spolja >8), <22,5 (0 do 8), "
            "<23 (-5 do <0), <23,5 (spolja <-5). HEAT, cilj 24 °C, fan AUTO; kraj ≥24 °C.",
            "confirmed_rule",
            data={
                "thresholds": [[8, 22.0], [0, 22.5], [-5, 23.0], ["<-5", 23.5]],
                "target": 24,
                "fan": "auto",
                "off_at": 24,
            },
        ),
        _item(
            "transition",
            "Zona B: unutra <22 → HEAT 24 fan AUTO; 22–<26 → OFF osim aktivnog hlađenja; "
            "≥26 → COOL cilj 25 fan MEDIUM. Hlađenje se završava na ≤24 °C, održava se 24–26.",
            "confirmed_rule",
            data={
                "heat_below": 22,
                "cool_on": 26,
                "cool_off": 24,
                "cool_target": 25,
                "cool_fan": "medium",
            },
        ),
        _item(
            "hot",
            "Zona C: grejanje zabranjeno. ≥26 °C COOL cilj 25 fan MEDIUM; 24–26 zadrži aktivno "
            "hlađenje, inače OFF; ≤24 isključi hlađenje.",
            "confirmed_rule",
            data={"heating_forbidden": True},
        ),
        _item(
            "boost",
            "BOOST: samo spolja ≤-5 °C, klima u HEAT, soba raste <0,2 °C za ≥15 min, najviše "
            "jednom po ciklusu grejanja. Fan HIGH, cilj ostaje 24 °C, zatim fan nazad na AUTO.",
            "confirmed_rule",
            data={
                "outside_max": -5,
                "min_rise": 0.2,
                "window_min": 15,
                "fan": "high",
                "once_per_cycle": True,
            },
        ),
        _item(
            "mode-change",
            "Promena grejanje↔hlađenje ide bezbednim redosledom: prvo OFF, pa novi režim; "
            "nikad konfliktne komande.",
            "confirmed_rule",
            source=SOURCE_SPEC,
        ),
        _item(
            "state-location",
            "Stanje ciklusa (BOOST iskorišćen, referentna temperatura i vreme, poslednja promena "
            "režima, korisnički prioritet) čuva se u internom HGA runtime stanju, ne u HA "
            "pomoćnim entitetima.",
            "cycle_state",
            source=SOURCE_CODE,
        ),
        _item(
            "assume-hysteresis",
            "Pretpostavka: grejanje početo u zoni B traje do 24 °C (histereza), iako tabela "
            "zone B kaže OFF za 22–26 °C.",
            "assumption",
            status="nepotvrđeno",
            source=SOURCE_CODE,
            confidence=0.5,
        ),
        _item(
            "assume-boost-release",
            "Pretpostavka: BOOST se vraća na AUTO kad soba poraste ≥0,5 °C ili posle 30 min. "
            "Specifikacija kaže samo 'nakon kompenzacije'.",
            "assumption",
            status="nepotvrđeno",
            source=SOURCE_CODE,
            confidence=0.5,
        ),
        _item(
            "assume-mode-gap",
            "Pretpostavka: razmak od 2 min između OFF i novog režima; stare 'stagnation' helper "
            "vrednosti se ne koriste.",
            "assumption",
            status="nepotvrđeno",
            source=SOURCE_CODE,
            confidence=0.5,
        ),
        _item(
            "assume-sensors",
            "Pretpostavka: očitavanje starije od 60 min ili van -10..50 °C (unutra) i -40..55 °C "
            "(napolju) se ne koristi za odluku.",
            "assumption",
            status="nepotvrđeno",
            source=SOURCE_CODE,
            confidence=0.5,
        ),
        _item(
            "gap-away",
            "Otvoreno pitanje: specifikacija ne kaže šta klima radi tokom odsustva; postojeći "
            "environment engine drži 20 °C.",
            "gap",
            status="otvoreno pitanje",
            source=SOURCE_CODE,
            confidence=0.5,
        ),
        _item(
            "gap-production",
            "Nedostatak: produkcioni environment engine koristi pojednostavljenu logiku (samo "
            "grejanje, bez zona, hlađenja i BOOST-a). Ovaj modul je samo shadow dok korisnik "
            "ne odobri prelazak.",
            "gap",
            status="otvoreno pitanje",
            source=SOURCE_CODE,
            confidence=0.9,
        ),
        _item(
            "never-permission",
            "Ovo znanje je kontekst, nikada dozvola za fizičku akciju: svaka komanda ide kroz "
            "Execution Gateway uz vlasništvo, kill switch i audit.",
            "confirmed_rule",
            source=SOURCE_CODE,
        ),
    ]


def seed_climate_knowledge(memory: MemoryStore, p: ClimatePolicy | None = None) -> int:
    """Write the knowledge (idempotent: each item has a key); return the count."""
    items = climate_knowledge(p)
    for it in items:
        memory.remember(
            it["kind"],
            it["text"],
            source=it["source"],
            tags=it["tags"],
            data=it["data"],
            confidence=it["confidence"],
            key=it["key"],
            skip_same=True,
        )
    return len(items)


__all__ = [
    "CLIMATE",
    "INDOOR",
    "OUTDOOR",
    "ClimateDecision",
    "ClimatePolicy",
    "ClimateShadow",
    "CycleState",
    "Device",
    "Setting",
    "climate_knowledge",
    "decide",
    "heat_threshold",
    "seed_climate_knowledge",
    "to_call",
    "zone",
]
