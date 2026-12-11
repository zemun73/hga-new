"""
Away switch: the brain switches off its lamps, and wakes up when it ends.

The two old absence automations leave every light the brain owns alone (so two
controllers never fight over one lamp). That left living room lamps 1 and 2 and
the four kitchen bulbs burning. When ``input_boolean.rezim_odsustva`` is turned
on, a few seconds later (the old automations have finished and the snapshot is
taken) the lights of this list that are on go off through the Tool Gateway.
Nothing else is touched, and nothing is switched on or restored here: the light
engines already keep out while the away switch is on.

When the away switch goes off again, the brain does not wait for its next minute:
it forgets the "somebody touched it" holds that the old automations caused (they
switched the purifier off, which looks like a hand) and lets the environment,
living room, kitchen, hallway and picture light engines decide at once.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

from .environment.kitchen import DEFAULT_BULBS
from .environment.lights import AGENT as LIGHTS_AGENT
from .types import ExecutionOutcome, ToolCall, new_task_id

if TYPE_CHECKING:
    from homeassistant.core import Event, HomeAssistant

    from .runtime import HgaNewRuntime

LOGGER = logging.getLogger(__name__)

AWAY_SWITCH = "input_boolean.rezim_odsustva"
LAMPS = ("light.lampa1", "light.lampa2", *DEFAULT_BULBS)
DELAY_S = 8.0
_GOOD = (
    ExecutionOutcome.VERIFIED,
    ExecutionOutcome.EXECUTED,
    ExecutionOutcome.DUPLICATE,
)


class AwayLights:
    """Switch the owned lamps off when the away switch goes on."""

    def __init__(self, hass: HomeAssistant, runtime: HgaNewRuntime) -> None:
        """Bind to the runtime."""
        self._hass = hass
        self._rt = runtime
        self.runs = 0
        self.returns = 0
        self.last_back: dict[str, Any] | None = None
        self.last: dict[str, Any] | None = None

    async def on_event(self, event: Event) -> None:
        """React to the away switch going from off to on (not a restore)."""
        new = event.data.get("new_state")
        old = event.data.get("old_state")
        if new is None or old is None or new.state == old.state:
            return
        if old.state == "off" and new.state == "on":
            await asyncio.sleep(DELAY_S)
            if (st := self._hass.states.get(AWAY_SWITCH)) is None or st.state != "on":
                return  # switched back meanwhile
            await self.run()
        elif old.state == "on" and new.state == "off":
            await asyncio.sleep(DELAY_S)
            if (st := self._hass.states.get(AWAY_SWITCH)) is None or st.state != "off":
                return
            await self.back()

    async def back(self) -> dict[str, Any]:
        """Coming back: forget the holds and let every engine look at the house now."""
        rt = self._rt
        if rt.environment is not None:
            rt.environment.release_holds()  # the old automations switched things off
        result: dict[str, Any] = {}
        for name in ("environment", "lights", "kitchen", "hallway", "picture_light"):
            engine = getattr(rt, name, None)
            if engine is None:
                continue
            try:
                decision = await engine.async_evaluate()
            except Exception:  # one engine must not stop the others
                LOGGER.debug("away: %s failed", name, exc_info=True)
                result[name] = "error"
                continue
            result[name] = getattr(decision, "action", None) or "none"
        self.returns += 1
        self.last_back = result
        rt.audit.record("away_back", **result)
        rt.notify()
        return result

    async def run(self) -> dict[str, Any]:
        """Switch off the listed lights that are on; return what happened."""
        on = [
            e
            for e in LAMPS
            if (st := self._hass.states.get(e)) is not None and st.state == "on"
        ]
        self.runs += 1
        result: dict[str, Any] = {"asked": on, "off": [], "failed": {}}
        if on:
            if self._rt.kitchen is not None:
                self._rt.kitchen.mark_command()
            out = await self._rt.gateway.async_execute(
                LIGHTS_AGENT,
                ToolCall(
                    "light",
                    "turn_off",
                    list(on),
                    task_id=new_task_id(),
                    reason="Režim odsustva: gasim lampe koje drži mozak",
                ),
            )
            if out.outcome in _GOOD:
                result["off"] = on
            else:
                result["failed"] = dict.fromkeys(
                    on, f"{out.outcome.value}: {out.detail}"[:120]
                )
        self._rt.audit.record("away_lights", **result)
        self.last = result
        return result

    def status(self) -> dict[str, Any]:
        """Return the state for the status service."""
        return {
            "runs": self.runs,
            "last": self.last,
            "returns": self.returns,
            "last_back": self.last_back,
        }
