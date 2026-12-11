"""
Away mode: the brain's own "Režim odsustva".

It listens to ``input_boolean.rezim_odsustva`` and does what the two old
absence automations did, but through the Tool Gateway, in one place and at once:

* switched on: remembers which lights are on (and how), switches them off (the
  picture light and the kitchen's main light stay as they are), switches the
  humidifier off and the purifier too unless the air is bad, and lets the
  environment engine hold the away temperature (20 °C) right away;
* switched off: puts back the lights that are not run by an engine of the
  brain (the lamps and kitchen bulbs come back by their own rules), then
  forgets the "somebody touched it" holds and lets every engine decide at once.
  The environment engine restores the 24 °C setpoint.

A restore after a restart (no earlier state) is not a decision, and the stored
snapshot survives a restart during the absence.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from homeassistant.helpers.storage import Store

from .environment.engine import AGENT as ENV_AGENT
from .environment.kitchen import DEFAULT_BULBS
from .environment.lights import AGENT as LIGHTS_AGENT
from .types import ExecutionOutcome, ToolCall, new_task_id

if TYPE_CHECKING:
    from homeassistant.core import Event, HomeAssistant

    from .runtime import HgaNewRuntime

LOGGER = logging.getLogger(__name__)

AWAY_SWITCH = "input_boolean.rezim_odsustva"
LAMPS = ("light.lampa1", "light.lampa2", *DEFAULT_BULBS)  # run by their own engines
KEEP_ON = ("light.svetlo_slika", "light.glavno_svetlo_kuhinja")
AIR_ALERT = 35.0  # µg/m³: above it the purifier keeps running while away
DELAY_S = 0.0
STORAGE_KEY = "home_generative_agent.hga_new_away"
STORAGE_VERSION = 1
_GOOD = (
    ExecutionOutcome.VERIFIED,
    ExecutionOutcome.EXECUTED,
    ExecutionOutcome.DUPLICATE,
)


class AwayLights:
    """The away mode (the name stays: status key ``away_lights``)."""

    def __init__(self, hass: HomeAssistant, runtime: HgaNewRuntime) -> None:
        """Bind to the runtime."""
        self._hass = hass
        self._rt = runtime
        self._store: Store = Store(hass, STORAGE_VERSION, STORAGE_KEY)
        self.snapshot: dict[str, dict[str, Any]] = {}
        self.runs = 0
        self.returns = 0
        self.last: dict[str, Any] | None = None
        self.last_back: dict[str, Any] | None = None

    async def async_load(self) -> None:
        """Load the snapshot of an absence that a restart interrupted."""
        data = await self._store.async_load()
        snap = data.get("snapshot") if isinstance(data, dict) else None
        self.snapshot = snap if isinstance(snap, dict) else {}

    def _save(self) -> None:
        self._store.async_delay_save(lambda: {"snapshot": dict(self.snapshot)}, 1)

    # -- the switch ------------------------------------------------------------

    async def on_event(self, event: Event) -> None:
        """React to the away switch changing (never to a restore)."""
        new = event.data.get("new_state")
        old = event.data.get("old_state")
        if new is None or old is None or new.state == old.state:
            return
        if old.state == "off" and new.state == "on":
            await self.run()
        elif old.state == "on" and new.state == "off":
            await self.back()

    # -- leaving -----------------------------------------------------------------

    def _bad_air(self) -> bool:
        env = self._rt.environment
        eid = env.entities.pm25 if env is not None else None
        st = self._hass.states.get(eid) if eid else None
        try:
            return st is not None and float(st.state) >= AIR_ALERT
        except ValueError:
            return False

    async def _send(
        self, agent: Any, domain: str, service: str, eids: list[str], data: Any = None
    ) -> tuple[list[str], dict[str, str]]:
        """Send one call; return (done, failed). A refused batch is retried singly."""
        if not eids:
            return [], {}
        out = await self._rt.gateway.async_execute(
            agent,
            ToolCall(
                domain,
                service,
                list(eids),
                data or {},
                task_id=new_task_id(),
                reason="Režim odsustva",
            ),
        )
        if out.outcome in _GOOD:
            return list(eids), {}
        if len(eids) == 1:
            return [], {eids[0]: f"{out.outcome.value}: {out.detail}"[:120]}
        done: list[str] = []
        failed: dict[str, str] = {}
        for e in eids:  # one refused light must not keep the others on
            d, f = await self._send(agent, domain, service, [e], data)
            done += d
            failed.update(f)
        return done, failed

    async def run(self) -> dict[str, Any]:
        """Leave: remember and switch off; return what happened."""
        hass = self._hass
        on = [
            st.entity_id
            for st in hass.states.async_all("light")
            if st.state == "on" and st.entity_id not in KEEP_ON
        ]
        # the snapshot is taken first, before anything is switched off
        self.snapshot = {
            e: {
                k: v
                for k in ("brightness", "color_temp_kelvin")
                if (v := hass.states.get(e).attributes.get(k)) is not None  # type: ignore[union-attr]
            }
            for e in on
            if e not in LAMPS
        }
        self._save()
        self.runs += 1
        result: dict[str, Any] = {
            "asked": on,
            "off": [],
            "failed": {},
            "devices": {},
        }
        if self._rt.kitchen is not None:
            self._rt.kitchen.mark_command()
        result["off"], result["failed"] = await self._send(
            LIGHTS_AGENT, "light", "turn_off", on
        )
        env = self._rt.environment
        if env is not None:
            hum, pur = env.entities.humidifier, env.entities.purifier
            if hum and (st := hass.states.get(hum)) is not None and st.state == "on":
                done, _ = await self._send(ENV_AGENT, "humidifier", "turn_off", [hum])
                result["devices"][hum] = "off" if done else "failed"
            if (
                pur
                and (st := hass.states.get(pur)) is not None
                and st.state == "on"
                and not self._bad_air()
            ):
                done, _ = await self._send(ENV_AGENT, "fan", "turn_off", [pur])
                result["devices"][pur] = "off" if done else "failed"
            elif pur:
                result["devices"][pur] = "left running: bad air"
            await env.async_evaluate()  # holds the away temperature at once
        self._rt.audit.record("away_lights", **result)
        self.last = result
        self._rt.notify()
        return result

    # -- coming back -------------------------------------------------------------

    async def back(self) -> dict[str, Any]:
        """Return: put the lights back, forget the holds, wake every engine."""
        rt = self._rt
        result: dict[str, Any] = {}
        restored = []
        for eid, look in self.snapshot.items():
            st = self._hass.states.get(eid)
            if st is None or st.state != "off":
                continue  # it is on already, or gone
            done, _ = await self._send(LIGHTS_AGENT, "light", "turn_on", [eid], look)
            restored += done
        result["restored"] = restored
        self.snapshot = {}
        self._save()
        if rt.environment is not None:
            rt.environment.release_holds()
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

    def status(self) -> dict[str, Any]:
        """Return the state for the status service."""
        return {
            "runs": self.runs,
            "last": self.last,
            "returns": self.returns,
            "last_back": self.last_back,
            "remembered": sorted(self.snapshot),
        }
