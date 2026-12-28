"""
Hallway light, run by the brain: on with presence, off two minutes after it.

It replaces the old automation "Hodnik prisutnost pali svetlo", which stepped
aside whenever the brain owned the light, and switched off at once. The rule is
the one the user chose (2026-12-10): the light goes on only when the presence
sensor sees somebody, and off two minutes after it stops seeing anybody. There
is no light-level, time-of-day or dimming condition.

The ownership flag and the Gateway are checked every time: without the flag
the brain only recommends, and the old automation keeps working. The manual
lease is deliberately NOT used here: the lease automation fires on every change
of this light, the brain's own included, so it would hold the brain off for half
an hour after each of its own switch-ons and the light would never go off. A
light switched off by hand while somebody stays in the hallway is left off: it
is only switched on when the presence has just begun.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

from homeassistant.const import EVENT_STATE_CHANGED
from homeassistant.core import EventStateChangedData, callback
from homeassistant.helpers.event import async_track_time_interval
from homeassistant.util import dt as dt_util

from ..devices import dev  # noqa: TID252
from ..light_brain import vet_plan  # noqa: TID252
from ..types import ExecutionOutcome, ToolCall, new_task_id  # noqa: TID252
from .lights import AGENT, BUDGET_POOL

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.core import Event, HomeAssistant

    from ..gateway import AuditLog, ToolGateway  # noqa: TID252
    from ..memory import MemoryStore  # noqa: TID252

LOGGER = logging.getLogger(__name__)
INTERVAL = timedelta(seconds=15)
SOURCE = "hallway light"
DEFAULT_LIGHT = dev("light.hodnik_svetlo")
DEFAULT_PRESENCE = dev("binary_sensor.senzor_prisutnosti_occupancy")
OWNER_FLAG = dev("input_boolean.hga_preuzima_light_hodnik_svetlo")
_BAD = {"unknown", "unavailable", "none", ""}
_MIN_ACTION_GAP_S = 20.0


@dataclass
class HallwayPolicy:
    """The fixed number."""

    off_after_s: float = 120.0  # two minutes without presence
    on_within_s: float = 90.0  # switched on only for a presence this fresh


@dataclass
class HallwayContext:
    """Everything the decision needs, read once."""

    state: str | None  # the light: on | off | None
    presence: str | None  # the sensor: on | off | None
    absent_for_s: float = 0.0  # how long the sensor has said "off"
    present_for_s: float = 0.0  # how long the sensor has said "on"


@dataclass
class HallwayPlan:
    """What to do: nothing, on or off."""

    action: str  # none | on | off
    reasons: list[str] = field(default_factory=list)


def decide(ctx: HallwayContext, policy: HallwayPolicy) -> HallwayPlan:  # noqa: PLR0911
    """Pure decision with reasons; no side effects."""
    if ctx.state not in ("on", "off"):
        return HallwayPlan("none", ["svetlo u hodniku nije dostupno"])
    if ctx.presence not in ("on", "off"):
        return HallwayPlan("none", ["senzor prisutnosti nije dostupan: ne diram"])
    if ctx.presence == "on":
        if ctx.state == "off":
            if ctx.present_for_s > policy.on_within_s:
                return HallwayPlan(
                    "none", ["svetlo je ugašeno ručno dok neko stoji u hodniku"]
                )
            return HallwayPlan("on", ["prisustvo u hodniku"])
        return HallwayPlan("none", ["prisustvo u hodniku, svetlo već gori"])
    if ctx.state == "off":
        return HallwayPlan("none", ["nema prisustva, svetlo je ugašeno"])
    if ctx.absent_for_s >= policy.off_after_s:
        gone = f"{ctx.absent_for_s:.0f}"
        return HallwayPlan("off", [f"nema prisustva {gone} s: gasim svetlo"])
    left = policy.off_after_s - ctx.absent_for_s
    return HallwayPlan("none", [f"nema prisustva, gasim za {left:.0f} s"])


@dataclass
class HallwayDecision:
    """The last decision, for the status and the audit log."""

    action: str
    reasons: list[str]
    state: str | None
    presence: str | None
    owned: bool
    control: str
    results: dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Return a plain dict."""
        return {
            "action": self.action,
            "reasons": list(self.reasons),
            "state": self.state,
            "presence": self.presence,
            "owned": self.owned,
            "control": self.control,
            "results": dict(self.results),
        }


class HallwayLightEngine:
    """Presence-driven control of the hallway light, explained and audited."""

    def __init__(  # noqa: PLR0913
        self,
        hass: HomeAssistant,
        gateway: ToolGateway,
        audit: AuditLog,
        *,
        memory: MemoryStore | None = None,
        policy: HallwayPolicy | None = None,
        light: str = DEFAULT_LIGHT,
        presence: str = DEFAULT_PRESENCE,
        utcnow: Callable[[], datetime] = dt_util.utcnow,
        clock: Callable[[], float] | None = None,
    ) -> None:
        """Nothing runs until ``async_start``."""
        self._hass = hass
        self._gw = gateway
        self._audit = audit
        self.memory = memory
        self.policy = policy or HallwayPolicy()
        self.light = light
        self.presence = presence
        self._utcnow = utcnow
        self._clock = clock or (lambda: self._utcnow().timestamp())
        self._last_action: dict[str, float] = {}
        self._unsubs: list[Callable[[], None]] = []
        self.brain: Any = None  # LightBrain: judges the rule's plan
        self.last: HallwayDecision | None = None
        self.listeners: list[Callable[[], None]] = []

    # -- lifecycle -------------------------------------------------------

    def has_light(self) -> bool:
        """Return whether the hallway light and its sensor exist in this home."""
        return (
            self._hass.states.get(self.light) is not None
            and self._hass.states.get(self.presence) is not None
        )

    def async_start(self) -> None:
        """Evaluate every 15 seconds and at once when the sensor changes."""

        async def _tick(_: Any) -> None:
            await self.async_evaluate()

        self._unsubs.append(async_track_time_interval(self._hass, _tick, INTERVAL))
        self._unsubs.append(
            self._hass.bus.async_listen(
                EVENT_STATE_CHANGED, self._changed, event_filter=self._is_sensor
            )
        )
        self._hass.async_create_task(self.async_evaluate())

    def async_stop(self) -> None:
        """Stop the timer and the listener."""
        while self._unsubs:
            self._unsubs.pop()()

    @callback
    def _is_sensor(self, data: Any) -> bool:
        return data.get("entity_id") == self.presence

    @callback
    def _changed(self, _event: Event[EventStateChangedData]) -> None:
        self._hass.async_create_task(self.async_evaluate())

    # -- reading -----------------------------------------------------------

    def _state(self, eid: str) -> str | None:
        st = self._hass.states.get(eid)
        return None if st is None or st.state in _BAD else st.state

    def _control(self) -> str:
        if self._state(OWNER_FLAG) != "on":
            return "recommend"
        return "control"

    def _since(self, wanted: str) -> float:
        st = self._hass.states.get(self.presence)
        if st is None or st.state != wanted:
            return 0.0
        return max(0.0, (self._utcnow() - st.last_changed).total_seconds())

    # -- deciding and acting -----------------------------------------------

    async def async_evaluate(self, *, act: bool = True) -> HallwayDecision:
        """Read, decide and (when allowed) switch; return the decision."""
        ctx = HallwayContext(
            state=self._state(self.light),
            presence=self._state(self.presence),
            absent_for_s=self._since("off"),
            present_for_s=self._since("on"),
        )
        plan = decide(ctx, self.policy)
        if self.brain is not None and plan.action != "none" and act:
            await vet_plan(
                self.brain,
                plan,
                area="hodnik",
                lamps=((self.light, ctx.state or ""),),
                lux=None,
                now=self._clock(),
                local_time=dt_util.now().time(),
                instant=(
                    "on",
                    "brighten",
                    "dim",
                    "off",
                ),  # presence decides, not the model
            )
        control = self._control()
        d = HallwayDecision(
            plan.action,
            list(plan.reasons),
            ctx.state,
            ctx.presence,
            control != "recommend",
            control,
        )
        if plan.action != "none" and act:
            await self._act(plan, d)
        self._remember(d)
        return d

    async def _act(self, plan: HallwayPlan, d: HallwayDecision) -> None:
        if d.control != "control":
            d.results = {
                self.light: "recommended" if d.control == "recommend" else "held"
            }
            return
        now = self._clock()
        last = self._last_action.get(plan.action)
        if last is not None and now - last < _MIN_ACTION_GAP_S:
            d.results = {self.light: "waiting"}
            return
        self._last_action[plan.action] = now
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
                f"hodnik_{plan.action}: {res.outcome.value}",
                source=f"{SOURCE} (izvršeno preko Gateway-a)",
                tags=["hallway", f"action:hallway_{plan.action}"],
                data={"result": res.outcome.value, "ok": ok},
                confidence=0.9 if ok else 0.5,
            )

    def _remember(self, d: HallwayDecision) -> None:
        prev = self.last
        self.last = d

        def key(x: HallwayDecision) -> tuple[Any, ...]:
            return (x.action, x.control, tuple(sorted(x.results.items())))

        if prev is None or key(prev) != key(d):
            self._audit.record("hallway_light", agent=AGENT.agent_id, **d.as_dict())
        for listener in list(self.listeners):
            listener()


__all__ = [
    "HallwayContext",
    "HallwayDecision",
    "HallwayLightEngine",
    "HallwayPlan",
    "HallwayPolicy",
    "decide",
]
