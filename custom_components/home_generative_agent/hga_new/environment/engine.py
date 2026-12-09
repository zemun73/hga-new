"""
Environmental Intelligence: air and climate supervision.

It reads the air and climate sensors, decides, and acts on the purifier only
when it is allowed to.

Deterministic, local, no model call per tick (spec 13 and 26). Every minute,
and when indoor PM2.5 changes, it:

1. reads the configured entities; an unknown reading means no decision;
2. computes the purifier target (``policy.target_speed``) and advice for
   humidity, temperature and ventilation;
3. acts on the purifier through the Tool Gateway (agent ``environment``) only
   when the ownership flag is on and no manual lease holds the purifier;
   otherwise it records the recommendation.

Humidifier and climate follow the same rule as the purifier: each has its
own ownership flag and manual lease, and the engine switches it only while
its flag is on (the user's choice, 2026-12-09: the central brain, not
separate automations, controls the devices). The climate is never touched
without a valid indoor temperature.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import timedelta
from typing import TYPE_CHECKING, Any

from homeassistant.core import callback
from homeassistant.helpers.event import (
    async_track_state_change_event,
    async_track_time_interval,
)

from ..types import (  # noqa: TID252
    AgentIdentity,
    ExecutionOutcome,
    PermissionLevel,
    ToolCall,
    new_task_id,
)
from .policy import (
    AirPolicy,
    PmHistory,
    category,
    climate_target,
    humidifier_should_run,
    target_speed,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.core import Event, HomeAssistant

    from ..gateway import AuditLog, ToolGateway  # noqa: TID252

LOGGER = logging.getLogger(__name__)
AGENT = AgentIdentity("environment", PermissionLevel.CONTROLLED_EXECUTION)
INTERVAL = timedelta(seconds=60)
_MIN_ACTION_GAP_S = 120.0
_BAD = {"unknown", "unavailable", "none", ""}


@dataclass(slots=True)
class EnvEntities:
    """Which entities the engine reads and may act on (all optional)."""

    pm25: str | None = None
    outdoor_pm25: str | None = None
    temperature: str | None = None
    humidity: str | None = None
    purifier: str | None = None
    purifier_owner: str | None = None  # input_boolean: on = HGA may control
    purifier_lease: str | None = None  # input_boolean: on = user holds it
    humidifier: str | None = None
    humidifier_owner: str | None = None
    humidifier_lease: str | None = None
    climate: str | None = None
    climate_owner: str | None = None
    climate_lease: str | None = None


@dataclass(slots=True)
class DeviceDecision:
    """What the engine decided for one device."""

    control: str = "no_data"  # control | recommend | held | no_data | none
    action: str = "none"
    result: str | None = None

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dict."""
        return {"control": self.control, "action": self.action, "result": self.result}


@dataclass(slots=True)
class EnvDecision:
    """One evaluation, for the sensor, the service and the audit."""

    pm25: float | None = None
    outdoor_pm25: float | None = None
    temperature: float | None = None
    humidity: float | None = None
    air: str | None = None
    purifier_pct: int | None = None
    purifier_target: int | None = None
    control: str = "no_data"  # control | recommend | held | no_data | no_purifier
    action: str = "none"
    result: str | None = None
    advice: list[str] = field(default_factory=list)
    humidifier: DeviceDecision = field(default_factory=DeviceDecision)
    climate: DeviceDecision = field(default_factory=DeviceDecision)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dict."""
        return {
            "humidifier": self.humidifier.as_dict(),
            "climate": self.climate.as_dict(),
            "pm25": self.pm25,
            "outdoor_pm25": self.outdoor_pm25,
            "temperature": self.temperature,
            "humidity": self.humidity,
            "air": self.air,
            "purifier_pct": self.purifier_pct,
            "purifier_target": self.purifier_target,
            "control": self.control,
            "action": self.action,
            "result": self.result,
            "advice": list(self.advice),
        }


def _num(value: Any) -> float | None:
    if value is None or str(value).lower() in _BAD:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class EnvironmentEngine:
    """Periodic, deterministic air and climate supervision."""

    def __init__(  # noqa: PLR0913
        self,
        hass: HomeAssistant,
        entities: EnvEntities,
        gateway: ToolGateway,
        audit: AuditLog,
        *,
        policy: AirPolicy | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Nothing runs until ``async_start``."""
        self._hass = hass
        self.entities = entities
        self._gw = gateway
        self._audit = audit
        self.policy = policy or AirPolicy()
        self._clock = clock
        self._history = PmHistory()
        self._last_action_at: float | None = None
        self._last_device_action: dict[str, float] = {}
        self._unsubs: list[Callable[[], None]] = []
        self.last: EnvDecision | None = None
        self.listeners: list[Callable[[], None]] = []

    # -- lifecycle -------------------------------------------------------

    def async_start(self) -> None:
        """Evaluate every minute and when indoor PM2.5 changes."""

        async def _tick(_: Any) -> None:
            await self.async_evaluate()

        self._unsubs.append(async_track_time_interval(self._hass, _tick, INTERVAL))
        if self.entities.pm25:

            @callback
            def _changed(_: Event) -> None:
                self._hass.async_create_task(self.async_evaluate())

            self._unsubs.append(
                async_track_state_change_event(
                    self._hass, [self.entities.pm25], _changed
                )
            )

    def async_stop(self) -> None:
        """Stop the timers."""
        while self._unsubs:
            self._unsubs.pop()()

    # -- reading ---------------------------------------------------------

    def _state(self, eid: str | None) -> Any:
        return self._hass.states.get(eid) if eid else None

    def _value(self, eid: str | None) -> float | None:
        st = self._state(eid)
        return _num(st.state) if st else None

    def _humidity(self) -> float | None:
        value = self._value(self.entities.humidity)
        if value is None and (hum := self._state(self.entities.humidifier)):
            value = _num(hum.attributes.get("current_humidity"))
        return value

    def _is_on(self, eid: str | None) -> bool:
        st = self._state(eid)
        return bool(st and st.state == "on")

    def _purifier_pct(self) -> int | None:
        st = self._state(self.entities.purifier)
        if st is None or st.state in _BAD:
            return None
        if st.state == "off":
            return 0
        pct = _num(st.attributes.get("percentage"))
        if pct is None:
            return None
        # Snap a device's step value (66.67 on a 3-step purifier) to the band.
        for _, band_pct in self.policy.bands:
            if abs(pct - band_pct) <= 4:  # noqa: PLR2004
                return band_pct
        return round(pct)

    # -- deciding --------------------------------------------------------

    def _advice(self, d: EnvDecision) -> list[str]:
        p = self.policy
        out: list[str] = []
        if d.humidity is not None:
            if d.humidity < p.humidity_min:
                out.append("humidity_low")
            elif d.humidity > p.humidity_max:
                out.append("humidity_high")
        if d.temperature is not None:
            if d.temperature < p.temperature_min:
                out.append("temperature_low")
            elif d.temperature > p.temperature_max:
                out.append("temperature_high")
        if d.outdoor_pm25 is not None and d.outdoor_pm25 > p.outdoor_ventilation_max:
            out.append("keep_windows_closed")
        if (
            d.pm25 is not None
            and d.outdoor_pm25 is not None
            and d.pm25 < d.outdoor_pm25
            and d.pm25 >= p.bands[-1][0]
        ):
            out.append("outdoor_air_worse")
        rise = self._history.rise(self._clock())
        if rise is not None and rise >= 30:  # noqa: PLR2004
            out.append("pm25_rising_fast")
        if d.pm25 is not None and d.purifier_pct == 100 and d.pm25 >= 100:  # noqa: PLR2004
            out.append("purifier_at_max_air_still_hazardous")
        return out

    async def async_evaluate(self, *, act: bool = True) -> EnvDecision:
        """Read, decide and (if allowed) act; return the decision."""
        e = self.entities
        now = self._clock()
        d = EnvDecision(
            pm25=self._value(e.pm25),
            outdoor_pm25=self._value(e.outdoor_pm25),
            temperature=self._value(e.temperature),
            humidity=self._humidity(),
            purifier_pct=self._purifier_pct(),
        )
        if d.pm25 is not None:
            self._history.add(now, d.pm25, self.policy)
            d.air = category(d.pm25)
        d.advice = self._advice(d)

        if not e.purifier:
            d.control = "no_purifier"
        elif d.pm25 is None or d.purifier_pct is None:
            d.control = "no_data"
        else:
            d.purifier_target = target_speed(
                d.pm25,
                d.purifier_pct,
                below_off_for_s=self._history.below_for(now),
                policy=self.policy,
            )
            if not e.purifier_owner or not self._is_on(e.purifier_owner):
                d.control = "recommend"
            elif self._is_on(e.purifier_lease):
                d.control = "held"
            else:
                d.control = "control"
            if d.purifier_target != d.purifier_pct:
                d.action = (
                    "purifier_off"
                    if d.purifier_target == 0
                    else f"purifier_{d.purifier_target}"
                )
                if d.control == "control" and act:
                    d.result = await self._act(d, now)
                else:
                    d.result = "recommended"
        if act:
            d.humidifier = await self._humidifier(d, now)
            d.climate = await self._climate(d, now)
        self._remember(d)
        return d

    def _gate(self, owner: str | None, lease: str | None) -> str:
        if not owner or not self._is_on(owner):
            return "recommend"
        if self._is_on(lease):
            return "held"
        return "control"

    async def _run(self, key: str, now: float, calls: list[ToolCall]) -> str:
        last = self._last_device_action.get(key)
        if last is not None and now - last < _MIN_ACTION_GAP_S:
            return "waiting"
        self._last_device_action[key] = now
        outcome = ExecutionOutcome.VERIFIED
        for call in calls:
            res = await self._gw.async_execute(AGENT, call)
            outcome = res.outcome
            if not res.ok:
                break
        return outcome.value

    async def _humidifier(self, d: EnvDecision, now: float) -> DeviceDecision:
        e = self.entities
        out = DeviceDecision(control="none")
        st = self._state(e.humidifier)
        if st is None:
            return out
        if st.state in _BAD:
            return DeviceDecision()
        is_on = st.state == "on"
        want = humidifier_should_run(d.humidity, is_on, self.policy)
        out.control = self._gate(e.humidifier_owner, e.humidifier_lease)
        if want is None:
            out.control = "no_data"
            return out
        if want == is_on:
            return out
        out.action = "humidifier_on" if want else "humidifier_off"
        if out.control != "control":
            out.result = "recommended"
            return out
        task = new_task_id()
        reason = f"vlažnost {d.humidity:g} %"
        hid = e.humidifier
        assert hid is not None  # noqa: S101
        calls = [
            ToolCall(
                "humidifier",
                "turn_on" if want else "turn_off",
                [hid],
                task_id=task,
                reason=reason,
            )
        ]
        if want:
            lo = _num(st.attributes.get("min_humidity")) or 0
            hi = _num(st.attributes.get("max_humidity")) or 100
            target = round(min(max(self.policy.humidity_target, lo), hi))
            if _num(st.attributes.get("humidity")) != target:
                calls.append(
                    ToolCall(
                        "humidifier",
                        "set_humidity",
                        [hid],
                        {"humidity": target},
                        task_id=task,
                        reason=reason,
                    )
                )
        out.result = await self._run("humidifier", now, calls)
        return out

    async def _climate(self, d: EnvDecision, now: float) -> DeviceDecision:
        e = self.entities
        out = DeviceDecision(control="none")
        st = self._state(e.climate)
        if st is None:
            return out
        temperature = d.temperature
        if temperature is None:
            temperature = _num(st.attributes.get("current_temperature"))
        want = climate_target(temperature, st.state, self.policy)
        out.control = self._gate(e.climate_owner, e.climate_lease)
        if temperature is None or st.state in _BAD:
            out.control = "no_data"
            return out
        if want is None:
            return out
        out.action = f"climate_{want}"
        if out.control != "control":
            out.result = "recommended"
            return out
        task = new_task_id()
        reason = f"temperatura {temperature:g} °C"
        cid = e.climate
        assert cid is not None  # noqa: S101
        calls = [
            ToolCall(
                "climate",
                "set_hvac_mode",
                [cid],
                {"hvac_mode": want},
                task_id=task,
                reason=reason,
            )
        ]
        if want in ("heat", "cool"):
            target = (
                self.policy.temperature_target
                if want == "heat"
                else self.policy.temperature_max
            )
            calls.append(
                ToolCall(
                    "climate",
                    "set_temperature",
                    [cid],
                    {"temperature": target},
                    task_id=task,
                    reason=reason,
                )
            )
        out.result = await self._run("climate", now, calls)
        return out

    async def _act(self, d: EnvDecision, now: float) -> str:
        if (
            self._last_action_at is not None
            and now - self._last_action_at < _MIN_ACTION_GAP_S
        ):
            return "waiting"  # do not chase a noisy sensor
        self._last_action_at = now
        purifier = self.entities.purifier
        assert purifier is not None  # noqa: S101 - checked by the caller
        task = new_task_id()
        reason = f"PM2.5 {d.pm25:g} µg/m³ -> {d.purifier_target} %"
        calls: list[ToolCall] = []
        if d.purifier_target == 0:
            calls.append(
                ToolCall("fan", "turn_off", [purifier], task_id=task, reason=reason)
            )
        else:
            st = self._state(purifier)
            preset = st.attributes.get("preset_mode") if st else None
            modes = (st.attributes.get("preset_modes") or []) if st else []
            if "Manual" in modes and preset != "Manual":
                calls.append(
                    ToolCall(
                        "fan",
                        "set_preset_mode",
                        [purifier],
                        {"preset_mode": "Manual"},
                        task_id=task,
                        reason=reason,
                    )
                )
            calls.append(
                ToolCall(
                    "fan",
                    "set_percentage",
                    [purifier],
                    {"percentage": d.purifier_target},
                    task_id=task,
                    reason=reason,
                )
            )
        outcome = ExecutionOutcome.VERIFIED
        for call in calls:
            res = await self._gw.async_execute(AGENT, call)
            outcome = res.outcome
            if not res.ok:
                break
        return outcome.value

    def _remember(self, d: EnvDecision) -> None:
        prev = self.last
        self.last = d

        def key(x: EnvDecision) -> tuple[Any, ...]:
            return (
                x.control,
                x.action,
                x.result,
                tuple(x.advice),
                tuple(x.humidifier.as_dict().values()),
                tuple(x.climate.as_dict().values()),
            )

        changed = prev is None or key(prev) != key(d)
        if changed:
            self._audit.record("environment", agent=AGENT.agent_id, **d.as_dict())
        for listener in list(self.listeners):
            listener()
