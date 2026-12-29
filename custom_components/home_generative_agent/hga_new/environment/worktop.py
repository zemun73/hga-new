"""
Kitchen work light, run by the brain: vibration or a stay switches it on.

It takes over the two automations "Vibracija pali/gasi radno svetlo kuhinja",
which stepped aside once the brain owned the light (the user's rule,
2026-12-29):

- on when the vibration sensor reports a vibration, or when the presence sensor
  has seen somebody in the kitchen for two minutes;
- off once there has been neither a vibration nor anybody for two minutes.

The light is only switched at the moment one of these becomes true, so a light
switched by hand or by voice is not fought over.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

from homeassistant.const import EVENT_STATE_CHANGED
from homeassistant.core import EventStateChangedData, callback
from homeassistant.helpers.event import async_track_time_interval
from homeassistant.util import dt as dt_util

from ..devices import dev  # noqa: TID252
from ..types import ToolCall, new_task_id  # noqa: TID252
from .lights import AGENT, BUDGET_POOL

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.core import Event, HomeAssistant

    from ..gateway import AuditLog, ToolGateway  # noqa: TID252

INTERVAL = timedelta(seconds=15)
DEFAULT_LIGHT = dev("light.radno_svetlo_kuhinja")
DEFAULT_VIBRATION = dev("binary_sensor.senzor_vibracije_vibration")
DEFAULT_PRESENCE = dev("binary_sensor.senzor_prisutnosti_kuhinja_occupancy")
OWNER_FLAG = dev("input_boolean.hga_preuzima_light_radno_svetlo_kuhinja")

STAY_S = 120.0  # somebody stays this long: on
QUIET_S = 120.0  # neither vibration nor presence this long: off
FRESH_S = 90.0  # later than this the moment has passed


@dataclass
class WorktopContext:
    """Everything the decision needs, read once."""

    state: str | None  # the light: on | off | None
    vibration: str | None
    presence: str | None
    vibration_for_s: float = 0.0  # how long the vibration sensor has held
    presence_for_s: float = 0.0  # how long the presence sensor has held


@dataclass
class WorktopPlan:
    """What to do: nothing, on or off."""

    action: str  # none | on | off
    reasons: list[str] = field(default_factory=list)


def decide(ctx: WorktopContext) -> WorktopPlan:
    """Pure decision with reasons; no side effects."""
    if ctx.state == "off":
        if ctx.vibration == "on" and ctx.vibration_for_s <= FRESH_S:
            return WorktopPlan("on", ["vibracija na radnoj ploči"])
        if ctx.presence == "on" and STAY_S <= ctx.presence_for_s <= STAY_S + FRESH_S:
            return WorktopPlan("on", ["neko je u kuhinji duže od 2 minuta"])
        return WorktopPlan("none", ["nema razloga za paljenje"])
    if ctx.state != "on" or ctx.presence != "off" or ctx.vibration == "on":
        return WorktopPlan("none", ["ne diram"])
    # The later of the two sensors to fall quiet decides.
    quiet = ctx.presence_for_s
    if ctx.vibration == "off":
        quiet = min(quiet, ctx.vibration_for_s)
    if QUIET_S <= quiet <= QUIET_S + FRESH_S:
        return WorktopPlan("off", ["2 minuta bez vibracije i bez prisustva"])
    return WorktopPlan("none", ["čekam da istekne 2 minuta mira"])


class WorktopLightEngine:
    """Switches the kitchen work light while the brain owns it."""

    def __init__(
        self,
        hass: HomeAssistant,
        gateway: ToolGateway,
        audit: AuditLog,
        *,
        utcnow: Callable[[], datetime] = dt_util.utcnow,
    ) -> None:
        """Nothing runs until ``async_start``."""
        self._hass = hass
        self._gw = gateway
        self._audit = audit
        self._utcnow = utcnow
        self._unsubs: list[Callable[[], None]] = []
        self.last: WorktopPlan | None = None

    def has_light(self) -> bool:
        """Return whether the light and both sensors exist in this home."""
        return all(
            self._hass.states.get(e) is not None
            for e in (DEFAULT_LIGHT, DEFAULT_VIBRATION, DEFAULT_PRESENCE)
        )

    def async_start(self) -> None:
        """Evaluate every 15 seconds and at once when a sensor changes."""

        async def _tick(_: Any) -> None:
            await self.async_evaluate()

        self._unsubs.append(async_track_time_interval(self._hass, _tick, INTERVAL))
        self._unsubs.append(
            self._hass.bus.async_listen(
                EVENT_STATE_CHANGED, self._changed, event_filter=self._is_sensor
            )
        )

    def async_stop(self) -> None:
        """Stop the timer and the listener."""
        while self._unsubs:
            self._unsubs.pop()()

    @callback
    def _is_sensor(self, data: Any) -> bool:
        return data.get("entity_id") in (DEFAULT_VIBRATION, DEFAULT_PRESENCE)

    @callback
    def _changed(self, _event: Event[EventStateChangedData]) -> None:
        self._hass.async_create_task(self.async_evaluate())

    def _read(self, eid: str) -> tuple[str | None, float]:
        """Return on/off (or None) and for how long it has been so."""
        st = self._hass.states.get(eid)
        if st is None or st.state not in ("on", "off"):
            return None, 0.0
        return st.state, max(0.0, (self._utcnow() - st.last_changed).total_seconds())

    async def async_evaluate(self) -> WorktopPlan:
        """Read, decide and (while the brain owns the light) switch."""
        state, _ = self._read(DEFAULT_LIGHT)
        vibration, vibration_for = self._read(DEFAULT_VIBRATION)
        presence, presence_for = self._read(DEFAULT_PRESENCE)
        plan = decide(
            WorktopContext(state, vibration, presence, vibration_for, presence_for)
        )
        self.last = plan
        if plan.action == "none" or self._read(OWNER_FLAG)[0] != "on":
            return plan
        res = await self._gw.async_execute(
            AGENT,
            ToolCall(
                "light",
                "turn_on" if plan.action == "on" else "turn_off",
                [DEFAULT_LIGHT],
                task_id=new_task_id(),
                reason="; ".join(plan.reasons),
                budget_pool=BUDGET_POOL,
            ),
        )
        self._audit.record(
            "worktop_light",
            agent=AGENT.agent_id,
            action=plan.action,
            reasons=plan.reasons,
            result=res.outcome.value,
        )
        return plan


__all__ = ["WorktopContext", "WorktopLightEngine", "WorktopPlan", "decide"]
