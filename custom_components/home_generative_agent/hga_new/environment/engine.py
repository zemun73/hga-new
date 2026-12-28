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
separate automations, controls the devices).

The rules are the ones of the automations it replaced (see ``policy``):
purifier and humidifier pause while the away switch is on, the climate then
holds the away temperature; an off purifier is run briefly every 30 minutes
for a fresh reading; PM2.5 above the alert level raises one notification.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from datetime import timedelta
from typing import TYPE_CHECKING, Any, cast

from homeassistant.core import EventStateChangedData, callback
from homeassistant.helpers.event import (
    async_track_state_change_event,
    async_track_time_interval,
)
from homeassistant.util import dt as dt_util

from ..air_brain import AirBrain, AirFacts  # noqa: TID252
from ..climate_brain import (  # noqa: TID252
    COMFORT_HIGH,
    COMFORT_LOW,
    ClimateBrain,
    Facts,
)
from ..devices import dev  # noqa: TID252
from ..nano import words  # noqa: TID252
from ..nano.act import bucket, capabilities  # noqa: TID252
from ..nano.guard import OutcomeGuard  # noqa: TID252
from ..nano.lead import AIR_SWITCH, LeadLog, answer, leads  # noqa: TID252
from ..nano.shadow import time_word  # noqa: TID252
from ..report import telegram_notifier  # noqa: TID252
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
    climate_plan,
    fan_plan,
    heat_threshold,
    humidifier_air_blocked,
    humidifier_plan,
    night_cap,
    target_speed,
)
from .smoke import SmokeWatch

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.core import Event, HomeAssistant

    from ..gateway import AuditLog, ToolGateway  # noqa: TID252
    from ..memory import MemoryStore  # noqa: TID252

LOGGER = logging.getLogger(__name__)
AGENT = AgentIdentity("environment", PermissionLevel.CONTROLLED_EXECUTION)
# The humidifier's own "no water" and "no tank" sensors.
WATER_SENSORS = (
    dev("binary_sensor.deerma_jsq2w_fd7c_water_shortage_fault"),
    dev("binary_sensor.deerma_jsq2w_fd7c_the_tank_filed"),
)
INTERVAL = timedelta(seconds=60)
COMFORT_OFF_RESEND_S = 900  # blind (IR) unit: say "off" again every 15 min at 24 °C+
_MIN_ACTION_GAP_S = 120.0
_MANUAL_HOLD_S = 1800.0  # hands off a device the user just touched
_SELF_WINDOW_S = 15.0  # a change this soon after our own command is ours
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
    outdoor_temperature: str | None = None
    humidifier_level: str | None = None  # select with the fan levels
    away: str | None = None  # input_boolean: on = nobody home


@dataclass(slots=True)
class DeviceDecision:
    """What the engine decided for one device."""

    control: str = "no_data"  # control | recommend | held | no_data | none
    action: str = "none"
    result: str | None = None
    fan: str | None = None  # outcome of the last fan-speed command, if any

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dict."""
        out = {"control": self.control, "action": self.action, "result": self.result}
        if self.fan is not None:
            out["fan"] = self.fan
        return out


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
    outdoor_temperature: float | None = None
    away: bool = False
    alert: str | None = None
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
            "outdoor_temperature": self.outdoor_temperature,
            "away": self.away,
            "alert": self.alert,
        }


def _num(value: Any) -> float | None:
    if value is None or str(value).lower() in _BAD:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _snap(pct: float, step: float) -> int:
    """
    Round ``pct`` up to the device's next step, as Home Assistant does.

    The result is rounded down to a whole percent: Home Assistant rounds a
    request up, so 67 on a three-step fan would run the third step.
    """
    return min(100, int(math.ceil(pct / step - 0.01) * step + 0.001))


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
        memory: MemoryStore | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
    ) -> None:
        """Nothing runs until ``async_start``."""
        self._hass = hass
        self.entities = entities
        self._gw = gateway
        self._audit = audit
        self.policy = policy or AirPolicy()
        self.memory = memory
        self._clock = clock
        self._wall = wall
        self._manual_at: dict[str, float] = {}  # device -> when the user touched it
        self._acted: dict[str, float] = {}  # device -> when we last commanded it
        self._history = PmHistory()
        self._last_action_at: float | None = None
        self._last_device_action: dict[str, float] = {}
        self._comfort_off_at: float | None = None  # last "off" sent at the 24 °C rule
        self._away_seen = False  # the away switch was on: restore the setpoint after
        self._last_probe_at: float | None = None
        self._last_running_at: float | None = None
        # (time, indoor °C, how many times) "heat" was sent to an IR-driven AC
        self._heat_sent: tuple[float, float, int] | None = None
        self._fan_want: tuple[str, str] | None = None
        self._fan_at: float | None = None
        self._heat_resend = False
        self._alerted = False
        self.brain: ClimateBrain | None = None  # the AI that decides the climate
        self.air_brain: AirBrain | None = None  # the AI for purifier/humidifier
        self.nano: Any = None  # asks the Nano server one line
        self.nano_log = LeadLog()
        self.nano_guard = OutcomeGuard()
        self._dust_block = False  # the air is too dusty for the humidifier
        self._danger_since: float | None = None
        self._danger_told: float | None = None
        self._extreme_since: float | None = None
        self._extreme_told: float | None = None
        self.smoke = SmokeWatch()
        self._lead = False  # Nano outranks the rules in this evaluation
        self._unsubs: list[Callable[[], None]] = []
        self.last: EnvDecision | None = None
        self.listeners: list[Callable[[], None]] = []

    def smoke_minutes_ago(self) -> int | None:
        """Return how long ago smoke began, within the last hour."""
        at = self.smoke.last_at
        ago = None if at is None else self._clock() - at
        return None if ago is None or ago > 3600 else max(1, round(ago / 60))  # noqa: PLR2004

    def guard_now(self) -> float:
        """Return the time on the clock the outcome guard uses."""
        return self._clock()

    # -- lifecycle -------------------------------------------------------

    def async_start(self) -> None:
        """Evaluate every minute and when indoor PM2.5 changes."""

        async def _tick(_: Any) -> None:
            await self.async_evaluate()

        self._unsubs.append(async_track_time_interval(self._hass, _tick, INTERVAL))
        devices = [
            e
            for e in (
                self.entities.purifier,
                self.entities.humidifier,
                self.entities.climate,
            )
            if e
        ]
        if devices:
            self._unsubs.append(
                async_track_state_change_event(self._hass, devices, self._touched)
            )
        if self.entities.pm25:

            @callback
            def _changed(_: Event[EventStateChangedData]) -> None:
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

    @callback
    def _touched(self, event: Event[EventStateChangedData]) -> None:
        """Note when the user (not this engine, not the device) changed a device."""
        eid = event.data.get("entity_id", "")
        old, new = event.data.get("old_state"), event.data.get("new_state")
        if old is None or new is None or old.state in _BAD or new.state in _BAD:
            return  # coming back from "unavailable" is not the user
        keys = ("percentage", "preset_mode", "hvac_mode", "temperature", "mode")
        same = old.state == new.state and all(
            old.attributes.get(k) == new.attributes.get(k) for k in keys
        )
        now = self._wall()
        acted = self._acted.get(eid)
        if same or (acted is not None and 0 <= now - acted < _SELF_WINDOW_S):
            return
        self._manual_at[eid] = now

    def release_holds(self) -> None:
        """Forget the "user touched it" holds (the old absence automations did)."""
        self._manual_at.clear()
        self._last_device_action.clear()
        # An off purifier does not refresh its own PM sensor, so the engine only
        # probes it every 30 minutes. Coming back is a reason to look right now.
        self._last_probe_at = None
        self._last_running_at = None

    def recently_commanded(self, eid: str, within_s: float) -> bool:
        """Return whether this engine commanded ``eid`` in the last ``within_s``."""
        at = self._acted.get(eid)
        return at is not None and 0 <= self._wall() - at < within_s

    def _mark(self, call: ToolCall) -> None:
        for eid in call.entity_ids:
            self._acted[eid] = self._wall()

    # -- reading ---------------------------------------------------------

    def _state(self, eid: str | None) -> Any:
        return self._hass.states.get(eid) if eid else None

    def _value(self, eid: str | None) -> float | None:
        st = self._state(eid)
        return _num(st.state) if st else None

    def _humidity(self) -> float | None:
        # The configured room sensor is the only source (the user's choice,
        # 2026-12-09: the IR T&H sensor). The humidifier's own reading, taken
        # next to its mist, is used only when no sensor is configured.
        if self.entities.humidity:
            return self._value(self.entities.humidity)
        hum = self._state(self.entities.humidifier)
        return _num(hum.attributes.get("current_humidity")) if hum else None

    def _is_on(self, eid: str | None) -> bool:
        st = self._state(eid)
        return bool(st and st.state == "on")

    def _purifier_pct(self) -> int | None:  # noqa: PLR0911
        st = self._state(self.entities.purifier)
        if st is None or st.state in _BAD:
            return None
        if st.state == "off":
            return 0
        pct = _num(st.attributes.get("percentage"))
        if pct is None:
            return None
        step = _num(st.attributes.get("percentage_step"))
        if step and step > 1:
            # A stepped purifier (3 levels: 33/67/100) cannot run at 50 or 75:
            # Home Assistant rounds a request up to the next level. The band
            # whose request lands on the current level is the current band.
            level = _snap(pct, step)
            for _, band_pct in self.policy.bands:
                if _snap(band_pct, step) == level:
                    return band_pct
            return level
        # Snap a device's step value (66.67) to the band.
        for _, band_pct in self.policy.bands:
            if abs(pct - band_pct) <= 4:  # noqa: PLR2004
                return band_pct
        return round(pct)

    def _device_pct(self, pct: int) -> int:
        """Return the percentage the purifier really runs at for ``pct``."""
        st = self._state(self.entities.purifier)
        step = _num(st.attributes.get("percentage_step")) if st else None
        return _snap(pct, step) if step and step > 1 else pct

    # -- deciding --------------------------------------------------------

    def _advice(self, d: EnvDecision) -> list[str]:
        p = self.policy
        out: list[str] = []
        if d.humidity is not None:
            if d.humidity < p.humidity_levels[-1][0]:
                out.append("humidity_low")
            elif d.humidity > p.humidity_off_at + 10:
                out.append("humidity_high")
        if d.temperature is not None:
            low = (
                heat_threshold(d.outdoor_temperature, p)
                if d.outdoor_temperature is not None
                else p.heat_thresholds[0][1]
            )
            if d.temperature < low:
                out.append("temperature_low")
            elif d.temperature > p.heat_off_at + 2:
                out.append("temperature_high")
        cleaner_outside = (
            d.pm25 is not None
            and d.outdoor_pm25 is not None
            and d.pm25 >= p.airing_above
            and d.outdoor_pm25 <= d.pm25 / 2
        )
        if cleaner_outside:
            out.append("air_the_room_briefly")
        elif d.outdoor_pm25 is not None and d.outdoor_pm25 > p.outdoor_ventilation_max:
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
        top = p.bands[0][1]
        if d.pm25 is not None and d.purifier_pct == top and d.pm25 >= 100:  # noqa: PLR2004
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
            outdoor_temperature=self._value(e.outdoor_temperature),
            humidity=self._humidity(),
            purifier_pct=self._purifier_pct(),
            away=self._is_on(e.away),
        )
        # A purifier that is off does not refresh its own PM sensor: such a
        # reading is stale and decides nothing until the next probe.
        fresh = d.purifier_pct != 0 or not e.purifier
        if d.purifier_pct:
            self._last_running_at = now
        if d.pm25 is not None:
            d.air = category(d.pm25)
            if fresh:
                self._history.add(now, d.pm25, self.policy)
                if self.smoke.feed(now, d.pm25, self.policy):
                    self._audit.record("smoke", agent=AGENT.agent_id, pm25=d.pm25)
                    # The smoke is not Nano's doing: do not judge it by that.
                    self.nano_guard.forget()
        d.advice = self._advice(d)
        self._lead = (
            act
            and self.nano is not None
            and not d.away
            and leads(self._hass, AIR_SWITCH, self._wall())
            and not self.nano_guard.paused(now)
        )
        if act and self.nano_guard.review(now, d.pm25 if fresh else None):
            self._lead = False
            await self._say_paused()
        if self._lead:
            d.advice.append("nano_leads")
        elif act:
            await self._ai_air(d, now)
        await self._purifier(d, now, act=act, fresh=fresh)
        if act:
            if fresh:
                d.alert = await self._pm_alert(d)
                await self._pm_danger(d, now)
                await self._airing(d, now)
            d.humidifier = await self._humidifier(d, now)
            d.climate = await self._climate(d, now)
            fan = (
                await self._fan_apply(now)
                if d.climate.action != "climate_off"
                else None
            )
            if fan is not None:
                d.climate.fan = fan
        self._learn_from_experience(d)
        self._remember(d)
        return d

    def _actions(self, d: EnvDecision) -> list[tuple[str, str | None]]:
        return [
            (a, r)
            for a, r in (
                (d.action, d.result),
                (d.humidifier.action, d.humidifier.result),
                (d.climate.action, d.climate.result),
            )
            if a != "none"
        ]

    def _learn_from_experience(self, d: EnvDecision) -> None:
        """Recall earlier outcomes of the same action (cycle steps 3 and 9)."""
        if self.memory is None:
            return
        for action, result in self._actions(d):
            if result in (None, "recommended", "waiting"):
                continue
            past = self.memory.recall_quiet(
                action,
                kind="episodic",
                tags=["environment", f"action:{action}"],
                limit=3,
            )
            failed = [
                m
                for m in past
                if m.data.get("result") != "verified"
                and m.data.get("result") != "executed"
            ]
            if len(past) == 3 and len(failed) == 3:  # noqa: PLR2004
                d.advice.append(f"{action}_failed_before")
            ok = result in ("verified", "executed")
            self.memory.remember(
                "episodic",
                f"{action}: {result} (PM2.5 {d.pm25}, vlažnost {d.humidity}, "
                f"temperatura {d.temperature})",
                source="environment engine",
                tags=["environment", f"action:{action}"],
                data={"result": result, "pm25": d.pm25, "ok": ok},
                confidence=0.9 if ok else 0.5,
            )

    async def _purifier(  # noqa: PLR0912
        self, d: EnvDecision, now: float, *, act: bool, fresh: bool
    ) -> None:
        e = self.entities
        if not e.purifier:
            d.control = "no_purifier"
            return
        if d.purifier_pct is None:
            d.control = "no_data"
            return
        d.control = self._gate(e.purifier_owner, e.purifier_lease, e.purifier)
        if d.away:
            d.control = "away"
            return
        probing = (
            self._last_probe_at is not None
            and now - self._last_probe_at < self.policy.probe_wait_s
        )
        if not fresh:
            last = max(
                (t for t in (self._last_probe_at, self._last_running_at) if t),
                default=None,
            )
            due = last is None or now - last >= self.policy.probe_interval_s
            if not due:
                return
            d.purifier_target = self.policy.bands[-1][1]
            d.action = "purifier_probe"
        elif d.pm25 is None:
            d.control = "no_data"
            return
        else:
            d.purifier_target = target_speed(
                d.pm25,
                d.purifier_pct,
                below_off_for_s=self._history.below_for(now),
                policy=self.policy,
            )
            d.purifier_target = self._ai_purifier(d, now, d.purifier_target)
            if self._lead and d.control == "control":
                d.purifier_target = await self._nano_purifier(d, now, d.purifier_target)
            if self.smoke.boosting(now, self.policy):
                d.purifier_target = max(d.purifier_target, self.policy.bands[0][1])
                d.advice.append("smoke_purifier_boost")
            if probing and d.purifier_target == 0:
                d.purifier_target = d.purifier_pct  # wait for a fresh reading
            hour = dt_util.as_local(dt_util.utc_from_timestamp(self._wall())).hour
            d.purifier_target = night_cap(d.purifier_target, hour, self.policy)
            if d.purifier_target == d.purifier_pct:
                return
            d.action = (
                "purifier_off"
                if d.purifier_target == 0
                else f"purifier_{d.purifier_target}"
            )
        if d.control == "control" and act:
            if d.action == "purifier_probe":
                self._last_probe_at = now
                self._last_action_at = None  # a probe is never "too soon"
            d.result = await self._act(d, now)
        else:
            d.result = "recommended"

    async def _pm_alert(self, d: EnvDecision) -> str | None:
        p = self.policy
        if d.pm25 is None:
            return None
        if d.pm25 < p.pm_alert_rearm_below:
            self._alerted = False
            return None
        if d.pm25 <= p.pm_alert_above or self._alerted:
            return None
        self._alerted = True
        call = ToolCall(
            "persistent_notification",
            "create",
            [],
            {
                "notification_id": "hga_new_pm25",
                "title": "HGA NEW - kvalitet vazduha",
                "message": (
                    f"PM2.5 je {d.pm25:g} µg/m³ (prag {p.pm_alert_above:g}). "
                    f"Prečišćivač: {d.purifier_pct} %."
                ),
            },
            task_id=new_task_id(),
            reason=f"PM2.5 {d.pm25:g} > {p.pm_alert_above:g}",
        )
        self._mark(call)
        res = await self._gw.async_execute(AGENT, call)
        return res.outcome.value

    async def _tell(self, notification_id: str, title: str, text: str) -> None:
        """Show a message in Home Assistant and send it to Telegram."""
        calls = [
            ToolCall(
                "persistent_notification",
                "create",
                [],
                {"notification_id": notification_id, "title": title, "message": text},
                task_id=new_task_id(),
                reason=title,
            )
        ]
        entity, _ = telegram_notifier(self._hass)
        if entity is not None:
            calls.append(
                ToolCall(
                    "notify",
                    "send_message",
                    [entity],
                    {"message": text},
                    task_id=new_task_id(),
                    reason=title,
                )
            )
        for call in calls:
            await self._gw.async_execute(AGENT, call)

    async def _pm_danger(self, d: EnvDecision, now: float) -> None:
        """Send it to the phone when the air stays dangerous for some minutes."""
        p = self.policy
        if d.pm25 is None:
            return
        await self._pm_extreme(d, now)
        if d.pm25 < p.pm_danger_over_below:
            self._danger_since = None
        elif self._danger_since is None and d.pm25 >= p.pm_danger_above:
            self._danger_since = now
        if self._danger_since is None or d.pm25 < p.pm_danger_above:
            return
        if now - self._danger_since < p.pm_danger_after_s or (
            self._danger_told is not None
            and now - self._danger_told < p.pm_danger_repeat_s
        ):
            return
        self._danger_told = now
        hours = (now - self._danger_since) / 3600
        text = f"Vazduh u stanu je loš već {hours:.0f} h: PM2.5 je {d.pm25:g} µg/m³."
        if d.outdoor_pm25 is not None:
            text += f" Napolju je {d.outdoor_pm25:.0f}."
            if d.outdoor_pm25 < d.pm25 / 2:
                text += " Provetri kratko."
        await self._tell("hga_new_pm25_danger", "HGA NEW - opasan vazduh", text)

    async def _pm_extreme(self, d: EnvDecision, now: float) -> None:
        """Warn at once about air that no cigarette makes."""
        p = self.policy
        if d.pm25 is None or d.pm25 < p.pm_extreme_above:
            self._extreme_since = None
            return
        if self._extreme_since is None:
            self._extreme_since = now
        if now - self._extreme_since < p.pm_extreme_after_s or (
            self._extreme_told is not None and now - self._extreme_told < 3600  # noqa: PLR2004
        ):
            return
        self._extreme_told = now
        await self._tell(
            "hga_new_pm25_extreme",
            "HGA NEW - proveri stan",
            f"PM2.5 je {d.pm25:g} µg/m³, mnogo više nego obično. "
            "Proveri odmah da li nešto gori ili dimi.",
        )

    async def _airing(self, d: EnvDecision, now: float) -> None:
        """Suggest opening the window for some minutes, and closing it again."""
        if d.pm25 is None or d.away:
            return
        hour = dt_util.as_local(dt_util.utc_from_timestamp(self._wall())).hour
        say = self.smoke.airing(
            now,
            d.pm25,
            d.outdoor_pm25,
            self.policy,
            quiet=hour >= 23 or hour < 7,  # noqa: PLR2004
        )
        if say is None:
            return
        if say.open:
            text = (
                f"Otvori prozor na 10 minuta: PM2.5 je unutra {say.pm:g}, "
                f"a napolju {say.outdoor:.0f}. Javiću kad da ga zatvoriš."
            )
        else:
            text = f"Ako si otvorio prozor, zatvori ga. PM2.5 je sada {say.pm:g}."
        await self._tell("hga_new_airing", "HGA NEW - provetravanje", text)

    async def _say_paused(self) -> None:
        self._audit.record("nano_paused", agent=AGENT.agent_id, area="air")
        await self._tell(
            "hga_new_nano_air",
            "HGA NEW - Nano",
            "Vazduh se pogoršao posle više Nanovih odluka. "
            "Narednih 6 sati vazduh i klimu vode pravila.",
        )

    def _gate(
        self, owner: str | None, lease: str | None, device: str | None = None
    ) -> str:
        if not owner or not self._is_on(owner):
            return "recommend"
        if self._is_on(lease):
            return "held"
        touched = self._manual_at.get(device or "")
        if touched is not None and 0 <= self._wall() - touched < _MANUAL_HOLD_S:
            return "held"  # the engine keeps its own lease; no automation needed
        return "control"

    async def _run(self, key: str, now: float, calls: list[ToolCall]) -> str:
        last = self._last_device_action.get(key)
        if last is not None and now - last < _MIN_ACTION_GAP_S:
            return "waiting"
        self._last_device_action[key] = now
        outcome = ExecutionOutcome.VERIFIED
        for call in calls:
            self._mark(call)
            res = await self._gw.async_execute(AGENT, call)
            outcome = res.outcome
            if not res.ok:
                break
        return outcome.value

    def _water_blocks(self, d: EnvDecision, out: DeviceDecision) -> bool:
        """Leave the humidifier alone while it has no water, or may have none."""
        water = [self._state(s) for s in WATER_SENSORS]
        if any(w is not None and w.state == "on" for w in water):
            # Without water it switches itself off again: ask for water instead.
            out.control = "no_water"
            d.advice.append("humidifier_no_water")
        elif any(w is not None and w.state in _BAD for w in water):
            # Just restarted: whether it has water is not known yet.
            out.control = "water_unknown"
        else:
            return False
        return True

    async def _humidifier(  # noqa: PLR0911, PLR0912
        self, d: EnvDecision, now: float
    ) -> DeviceDecision:
        e = self.entities
        out = DeviceDecision(control="none")
        st = self._state(e.humidifier)
        if st is None:
            return out
        if st.state in _BAD:
            return DeviceDecision()
        is_on = st.state == "on"
        out.control = self._gate(e.humidifier_owner, e.humidifier_lease, e.humidifier)
        if d.away:
            out.control = "away"
            return out
        if self._water_blocks(d, out):
            return out
        run, level = humidifier_plan(d.humidity, is_on, self.policy)
        if run is None:
            out.control = "no_data"
            return out
        lvl = self._state(e.humidifier_level)
        # A purifier that is off does not refresh the dust sensor inside it.
        self._dust_block = humidifier_air_blocked(
            None if d.purifier_pct == 0 else d.pm25, self._dust_block, self.policy
        )
        if self._dust_block:  # before any model: nobody may add dust now
            run, level = False, None
            d.advice.append("humidifier_waits_for_clean_air")
        else:
            run, level = self._ai_humidifier(d, now, run, level, lvl)
            if self._lead and out.control == "control":
                run, level = await self._nano_humidifier(d, now, is_on, run, level)
        current_level = lvl.state if lvl is not None else None
        options = (lvl.attributes.get("options") or []) if lvl is not None else []
        change_level = (
            run
            and level is not None
            and level != current_level
            and (not options or level in options)
            and e.humidifier_level is not None
        )
        if run == is_on and not change_level:
            return out
        if run != is_on:
            out.action = "humidifier_on" if run else "humidifier_off"
        if change_level:
            out.action = (
                f"humidifier_{level}"
                if out.action == "none"
                else f"{out.action}_{level}"
            )
        if out.control != "control":
            out.result = "recommended"
            return out
        task = new_task_id()
        reason = (
            f"PM2.5 {d.pm25:g}, ovlaživač čeka čist vazduh"
            if self._dust_block and d.pm25 is not None
            else f"vlažnost {d.humidity:g} %"
        )
        hid = e.humidifier
        assert hid is not None  # noqa: S101
        calls: list[ToolCall] = []
        if run != is_on:
            calls.append(
                ToolCall(
                    "humidifier",
                    "turn_on" if run else "turn_off",
                    [hid],
                    task_id=task,
                    reason=reason,
                )
            )
        if change_level:
            assert e.humidifier_level is not None  # noqa: S101
            calls.append(
                ToolCall(
                    "select",
                    "select_option",
                    [e.humidifier_level],
                    {"option": level},
                    task_id=task,
                    reason=reason,
                )
            )
        out.result = await self._run("humidifier", now, calls)
        return out

    async def _climate(self, d: EnvDecision, now: float) -> DeviceDecision:  # noqa: PLR0911, PLR0912
        e = self.entities
        out = DeviceDecision(control="none")
        st = self._state(e.climate)
        if st is None:
            return out
        indoor = d.temperature
        if indoor is None and not e.temperature:  # the sensor is the only source
            indoor = _num(st.attributes.get("current_temperature"))
        out.control = self._gate(e.climate_owner, e.climate_lease, e.climate)
        if st.state in _BAD or indoor is None or d.outdoor_temperature is None:
            out.control = "no_data"
            return out
        if await self._hard_comfort_off(st, indoor, now, out):
            return out
        if (
            self._lead
            and out.control == "control"
            # after an absence the rules first put the setpoint back
            and not (
                self._away_seen
                and _num(st.attributes.get("temperature"))
                == self.policy.away_temperature
            )
            and await self._climate_nano(d, st, indoor, now, out)
        ):
            return out
        if self.brain is not None and not d.away and out.control == "control":
            handled = await self._climate_ai(d, st, indoor, now, out)
            if handled:
                return out
        if st.state == "heat" and out.control in ("control", "recommend"):
            self._fan(d, st, indoor, out)
        want = climate_plan(
            indoor,
            d.outdoor_temperature,
            heating=st.state == "heat",
            away=d.away,
            policy=self.policy,
        )
        p = self.policy
        set_t = _num(st.attributes.get("temperature"))
        if want == "away" and set_t == p.away_temperature:
            want = None
        if self._back_from_away(d, st, set_t):
            want = "heat"
        blind = bool(st.attributes.get("assumed_state"))
        self._heat_resend = False
        if want is None and blind and st.state == "heat":
            want = self._heat_effect(d, indoor, now)
        elif want != "heat":
            self._heat_sent = None
        if want is None:
            return out
        out.action = f"climate_{want}"
        if out.control != "control":
            out.result = "recommended"
            return out
        task = new_task_id()
        reason = f"unutra {indoor:g} °C, napolju {d.outdoor_temperature:g} °C" + (
            ", odsustvo" if d.away else ""
        )
        cid = e.climate
        assert cid is not None  # noqa: S101
        calls: list[ToolCall] = []
        if want in ("heat", "off"):
            calls.append(
                ToolCall(
                    "climate",
                    "set_hvac_mode",
                    [cid],
                    {"hvac_mode": want},
                    task_id=task,
                    reason=reason,
                )
            )
        if want in ("heat", "away"):
            calls.append(
                ToolCall(
                    "climate",
                    "set_temperature",
                    [cid],
                    {
                        "temperature": p.heat_setpoint
                        if want == "heat"
                        else p.away_temperature
                    },
                    task_id=task,
                    reason=reason,
                )
            )
        out.result = await self._run("climate", now, calls)
        if blind and want == "heat" and out.result in ("executed", "verified"):
            times = (
                self._heat_sent[2] + 1 if self._heat_resend and self._heat_sent else 1
            )
            self._heat_sent = (now, indoor, times)
        return out

    # -- Nano leads ------------------------------------------------------

    def _nano_device(self, kind: str, st: Any) -> dict[str, Any]:
        """Describe one device in the words the model was trained on."""
        hour = dt_util.as_local(dt_util.utc_from_timestamp(self._wall())).hour
        sun = self._hass.states.get("sun.sun")
        return {
            "kind": kind,
            "caps": capabilities(kind, dict(st.attributes)),
            "state": "off" if st.state == "off" else "on",
            "home": True,
            "time": time_word(hour, sun_up=sun is None or sun.state != "below_horizon"),
        }

    async def _nano_purifier(self, d: EnvDecision, now: float, rule: int) -> int:
        """Return Nano's purifier speed; in bad air never below the rule's."""
        eid = self.entities.purifier
        st = self._state(eid)
        if eid is None or st is None or d.pm25 is None or d.purifier_pct is None:
            return rule
        device = self._nano_device("fan", st)
        real = _num(st.attributes.get("percentage")) if d.purifier_pct else 0.0
        words.purifier(device, d.pm25, real or 0.0, self._history.below_for(now))
        got = await answer(self.nano, device)
        if got is None:
            return rule
        command, value = got
        lowest = self.policy.bands[-1][1]
        current = d.purifier_pct
        if command == "off":
            want = 0
        elif command in ("on", "set") and value is not None:
            want = words.speed(value, d.pm25) or value
        elif command == "on":
            want = current or lowest
        else:
            want = current
        if d.pm25 >= self.policy.bands[0][0]:  # bad air: never below the rule
            want = max(want, rule)
        elif d.pm25 >= self.policy.pm_alert_above:
            want = max(want, lowest)
        if self._device_pct(want) == self._device_pct(current):
            want = current  # the same step of the device: nothing to send
        said = command if value is None else f"{command} {value}"
        self.nano_guard.compare(same=want == rule)
        if want < rule:  # less cleaning than the rule: did the air stay fine?
            self.nano_guard.start(eid, now, d.pm25)
        if want != current or rule != current:
            self.nano_log.add(eid, said, f"{current}->{want} (pravilo {rule})", device)
        return want

    async def _nano_humidifier(
        self,
        d: EnvDecision,
        now: float,
        is_on: bool,  # noqa: FBT001
        run: bool,  # noqa: FBT001
        level: str | None,
    ) -> tuple[bool, str | None]:
        """Return Nano's (run, level); a wet room always switches it off."""
        eid = self.entities.humidifier
        st = self._state(eid)
        if eid is None or st is None or d.humidity is None:
            return run, level
        if d.humidity >= self.policy.humidity_off_at + 5:
            return False, None
        device = self._nano_device("humidifier", st)
        device["hum"] = bucket("humidity", d.humidity)
        got = await answer(self.nano, device)
        if got is None:
            return run, level
        command = got[0]
        want = {"on": True, "set": True, "off": False}.get(command, is_on)
        self.nano_guard.compare(same=want == run)
        if want and not run:
            self.nano_guard.start(eid, now, d.pm25)
        if want != is_on or run != is_on:
            rule = "on" if run else "off"
            self.nano_log.add(
                eid, command, f"{'on' if want else 'off'} (pravilo {rule})", device
            )
        return want, level if want and command != "keep" else None

    async def _climate_nano(
        self, d: EnvDecision, st: Any, indoor: float, now: float, out: DeviceDecision
    ) -> bool:
        """Let Nano decide the climate; False means the rules do."""
        cid = self.entities.climate
        outdoor = d.outdoor_temperature
        if cid is None or outdoor is None:
            return False
        device = self._nano_device("climate", st)
        words.climate(device, st, indoor, outdoor)
        got = await answer(self.nano, device)
        if got is None:
            return False
        command, value = got
        verb, fan = words.split(command)
        task = new_task_id()
        reason = f"Nano: {command} (unutra {indoor:g}, napolju {outdoor:g})"

        def call(service: str, data: dict[str, Any]) -> ToolCall:
            return ToolCall(
                "climate", service, [cid], data, task_id=task, reason=reason
            )

        calls: list[ToolCall] = []
        if verb == "off" and st.state != "off":
            calls.append(call("set_hvac_mode", {"hvac_mode": "off"}))
        elif verb == "heat" and (st.state == "heat" or indoor < words.HEAT_BELOW):
            if st.state != "heat":
                calls.append(call("set_hvac_mode", {"hvac_mode": "heat"}))
            if value is not None and _num(st.attributes.get("temperature")) != value:
                calls.append(call("set_temperature", {"temperature": value}))
            fans = st.attributes.get("fan_modes") or ()
            if fan in fans and fan != st.attributes.get("fan_mode"):
                calls.append(call("set_fan_mode", {"fan_mode": fan}))
        if not calls:
            return True
        out.action = "climate_nano"
        out.result = await self._run("climate", now, calls)
        self.nano_log.add(cid, f"{command} {value or ''}".strip(), out.result, device)
        return True

    async def _ai_air(self, d: EnvDecision, now: float) -> None:
        """Ask the air brain (when it is time) and note its reason."""
        brain = self.air_brain
        e = self.entities
        if brain is None or d.away or not (e.purifier or e.humidifier):
            return
        brain.observe(now, d.pm25, d.humidity)
        pst = self._state(e.purifier)
        hst = self._state(e.humidifier)
        lvl = self._state(e.humidifier_level)
        speeds = tuple(sorted({0, *(pct for _, pct in self.policy.bands)}))
        facts = AirFacts(
            pm25=d.pm25,
            outdoor_pm25=d.outdoor_pm25,
            humidity=d.humidity,
            temperature=d.temperature,
            purifier_pct=d.purifier_pct if pst is not None else None,
            purifier_speeds=speeds if pst is not None else (),
            humidifier_on=(hst.state == "on") if hst is not None else None,
            humidifier_levels=tuple(
                str(o) for o in ((lvl.attributes.get("options") or []) if lvl else [])
            ),
            humidifier_level=lvl.state if lvl is not None else None,
            hour=time.localtime(self._wall()).tm_hour,
        )
        await brain.turn(facts, now)
        if brain.owns(now) and brain.plan is not None and brain.plan.why:
            d.advice.append(f"air_ai: {brain.plan.why}")

    def _ai_purifier(self, d: EnvDecision, now: float, rule: int) -> int:
        """Return the AI's purifier speed inside the owner's limits, else ``rule``."""
        brain = self.air_brain
        plan = brain.plan if brain is not None and brain.owns(now) else None
        if plan is None or plan.purifier_pct is None or d.pm25 is None:
            return rule
        p = self.policy
        want = plan.purifier_pct
        lowest = p.bands[-1][1]
        if d.pm25 >= p.bands[0][0]:  # bad air: never below the rule
            want = max(want, rule)
        elif d.pm25 >= p.pm_alert_above:
            want = max(want, lowest)
        return want

    def _ai_humidifier(
        self,
        d: EnvDecision,
        now: float,
        run: bool,  # noqa: FBT001
        level: str | None,
        lvl: Any,
    ) -> tuple[bool, str | None]:
        """Return the AI's (run, level) inside the owner's limits, else the rule's."""
        brain = self.air_brain
        plan = brain.plan if brain is not None and brain.owns(now) else None
        if plan is None or d.humidity is None:
            return run, level
        if d.humidity >= self.policy.humidity_off_at + 5:
            return False, None
        if plan.humidifier is not None:
            run = plan.humidifier
        options = (lvl.attributes.get("options") or []) if lvl is not None else []
        if plan.humidifier_level and plan.humidifier_level in options:
            level = plan.humidifier_level
        return run, level if run else None

    async def _climate_ai(  # noqa: PLR0911, PLR0912
        self, d: EnvDecision, st: Any, indoor: float, now: float, out: DeviceDecision
    ) -> bool:
        """
        Let the AI decide the climate; return False to use the fixed rules.

        The model decides mode, setpoint and fan and when to look again; the
        plan was checked against the device and goes through the Gateway.
        """
        brain = self.brain
        cid = self.entities.climate
        outdoor = d.outdoor_temperature
        if brain is None or cid is None or outdoor is None:
            return False
        brain.observe(now, indoor, outdoor)
        a = st.attributes
        lo, hi = _num(a.get("min_temp")), _num(a.get("max_temp"))
        facts = Facts(
            indoor=indoor,
            outdoor=outdoor,
            hvac_mode=str(st.state),
            setpoint=_num(a.get("temperature")),
            fan_mode=a.get("fan_mode"),
            hvac_modes=tuple(a.get("hvac_modes") or ()),
            fan_modes=tuple(a.get("fan_modes") or ()),
            min_temp=lo if lo is not None else 16.0,
            max_temp=hi if hi is not None else 30.0,
            hour=time.localtime(self._wall()).tm_hour,
            humidity=d.humidity,
        )
        if indoor >= COMFORT_HIGH and st.state != "off":
            out.action = "climate_off"
            out.result = await self._comfort_off(cid, indoor, now)
            return True
        setpoint = facts.setpoint
        if (
            st.state == "heat"
            and indoor < COMFORT_LOW
            and setpoint is not None
            and setpoint < COMFORT_HIGH <= facts.max_temp
        ):
            # Owner's rule: a cold room is heated towards 24 °C, so a lower
            # setpoint (the unit would just idle) is raised, model or no model.
            out.action = "climate_heat_floor"
            out.result = await self._run(
                "climate",
                now,
                [
                    ToolCall(
                        "climate",
                        "set_temperature",
                        [cid],
                        {"temperature": COMFORT_HIGH},
                        task_id=new_task_id(),
                        reason=(
                            f"pravilo: u stanu {indoor:g} °C, zadata {setpoint:g} "
                            f"je preniska, podižem na {COMFORT_HIGH:g}"
                        ),
                    )
                ],
            )
            return True
        turn = await brain.turn(facts, now)
        if turn.kind == "idle":
            return brain.owns(now)
        if turn.kind == "failed" or turn.plan is None:
            return False
        plan = turn.plan
        if plan.why:
            d.advice.append(f"climate_ai: {plan.why}")
        if not plan.changes:
            out.action = "climate_ai_keep"
            out.result = "verified"
            return True
        task = new_task_id()
        reason = f"AI: {plan.why or 'odluka'} (unutra {indoor:g}, napolju {outdoor:g})"
        calls: list[ToolCall] = []
        mode = plan.hvac_mode
        if mode is not None and (plan.resend or mode != st.state):
            calls.append(
                ToolCall(
                    "climate",
                    "set_hvac_mode",
                    [cid],
                    {"hvac_mode": mode},
                    task_id=task,
                    reason=reason,
                )
            )
        if plan.temperature is not None and (
            plan.resend or plan.temperature != facts.setpoint
        ):
            calls.append(
                ToolCall(
                    "climate",
                    "set_temperature",
                    [cid],
                    {"temperature": plan.temperature},
                    task_id=task,
                    reason=reason,
                )
            )
        if plan.fan_mode is not None and (
            plan.resend or plan.fan_mode != facts.fan_mode
        ):
            calls.append(
                ToolCall(
                    "climate",
                    "set_fan_mode",
                    [cid],
                    {"fan_mode": plan.fan_mode},
                    task_id=task,
                    reason=reason,
                )
            )
        out.action = "climate_ai"
        if not calls:
            out.result = "verified"
            return True
        out.result = await self._run("climate", now, calls)
        if out.result == "waiting":
            brain.defer(now)
        else:
            brain.record(now, indoor, plan, out.result)
        return True

    async def _hard_comfort_off(
        self, st: Any, indoor: float, now: float, out: DeviceDecision
    ) -> bool:
        """
        Owner's rule, whoever started the climate: at 24 °C it goes off.

        It does not wait for the model or for who holds the unit. An IR remote
        gives no feedback, so "off" in Home Assistant may be only an assumption
        (someone used the real remote): while the room stays at 24 °C or more,
        "off" is sent again every ``COMFORT_OFF_RESEND_S``.
        """
        cid = self.entities.climate
        if cid is None or indoor < COMFORT_HIGH:
            return False
        blind = bool(st.attributes.get("assumed_state"))
        last = self._comfort_off_at
        resend = blind and (last is None or now - last >= COMFORT_OFF_RESEND_S)
        if st.state == "off" and not resend:
            return False
        out.action = "climate_off"
        out.result = await self._comfort_off(cid, indoor, now)
        self._comfort_off_at = now
        return True

    async def _comfort_off(self, cid: str, indoor: float, now: float) -> str:
        """Owner's rule: at 24 °C the climate goes off, model or no model."""
        call = ToolCall(
            "climate",
            "set_hvac_mode",
            [cid],
            {"hvac_mode": "off"},
            task_id=new_task_id(),
            reason=f"pravilo: u stanu {indoor:g} °C, gasim klimu",
        )
        return await self._run("climate", now, [call])

    def _back_from_away(self, d: EnvDecision, st: Any, set_t: float | None) -> bool:
        """Return True once: the away switch is off, the setpoint still the away one."""
        if d.away:
            self._away_seen = True
            return False
        if not self._away_seen or st.state != "heat":
            return False
        # The old absence automation lowered the setpoint and the unit is still
        # "heat": nothing else would raise it again.
        self._away_seen = False
        return set_t == self.policy.away_temperature

    def _fan(self, d: EnvDecision, st: Any, indoor: float, out: DeviceDecision) -> None:
        """Pick the fan speed while heating (medium, high or auto only)."""
        setpoint = _num(st.attributes.get("temperature"))
        if setpoint is None:
            return
        cur = st.attributes.get("fan_mode")
        want = fan_plan(
            indoor,
            setpoint,
            str(cur) if cur is not None else None,
            away=d.away,
            policy=self.policy,
        )
        if want is None:
            self._fan_want = None
            return
        d.advice.append(f"climate_fan_{want}")
        if out.control != "control":
            return
        self._fan_want = (want, f"unutra {indoor:g} °C, zadato {setpoint:g} °C")

    async def _fan_apply(self, now: float) -> str | None:
        """Send the wanted fan speed through the Gateway, at most every 10 min."""
        want = self._fan_want
        self._fan_want = None
        cid = self.entities.climate
        if want is None or cid is None:
            return None
        last = self._fan_at
        if last is not None and now - last < self.policy.fan_min_interval_s:
            return "waiting"
        self._fan_at = now
        mode, reason = want
        call = ToolCall(
            "climate",
            "set_fan_mode",
            [cid],
            {"fan_mode": mode},
            task_id=new_task_id(),
            reason=reason,
        )
        self._mark(call)
        res = await self._gw.async_execute(AGENT, call)
        return res.outcome.value

    def _heat_effect(self, d: EnvDecision, indoor: float, now: float) -> str | None:
        """
        Check that heating sent by IR actually warms the room.

        An IR remote gives no feedback, so the room sensor is the proof. No
        rise within the window: send "heat" once more; still nothing after
        that: only advise (the AC may be off at the wall or the remote may
        not reach it).
        """
        p = self.policy
        if self._heat_sent is None:
            return None
        sent_at, start, times = self._heat_sent
        if indoor - start >= p.heat_effect_min_rise:
            self._heat_sent = None  # it works
            return None
        if now - sent_at < p.heat_effect_window_s:
            return None
        if times < 2:  # noqa: PLR2004
            d.advice.append("climate_no_effect_resending")
            self._heat_resend = True
            return "heat"
        d.advice.append("climate_no_effect")
        return None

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
        reason = (
            f"provera vazduha -> {d.purifier_target} %"
            if d.action == "purifier_probe"
            else f"PM2.5 {d.pm25:g} µg/m³ -> {d.purifier_target} %"
        )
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
                    {"percentage": self._device_pct(cast("int", d.purifier_target))},
                    task_id=task,
                    reason=reason,
                )
            )
        outcome = ExecutionOutcome.VERIFIED
        for call in calls:
            self._mark(call)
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
