"""
Tell the person when the humidifier has probably run out of water.

The Xiaomi humidifier does not report an empty tank reliably: the "insufficient
water" sensor stays off while the device switches itself off. So the brain
infers it. The humidifier turned itself off (not our command, not a person in
the Home Assistant app) while the room is still drier than the goal, or one of the
device's own water sensors went on: that is a probable "no water". It is said
on the satellites (07:00-22:00), sent to Telegram and shown in Home Assistant,
and said again every 30 minutes until the humidifier has been running for
ten minutes (or the water sensors say it is fine). Nothing is switched.
"""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import TYPE_CHECKING, Any

from homeassistant.core import Event, EventStateChangedData, callback
from homeassistant.helpers.event import (
    async_call_later,
    async_track_state_change_event,
    async_track_time_interval,
)
from homeassistant.util import dt as dt_util

from .environment.engine import AGENT, WATER_SENSORS
from .report import telegram_notifier
from .types import ToolCall, new_task_id

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.core import HomeAssistant

    from .environment.engine import EnvironmentEngine
    from .runtime import HgaNewRuntime

LOGGER = logging.getLogger(__name__)

SATELLITES = (
    "assist_satellite.waveshare_voice_assist_satellite",
    "assist_satellite.echo_show_5_2nd_gen_assist_satellite",
)
NOTIFICATION_ID = "hga_new_humidifier_water"
REPEAT = timedelta(minutes=30)
RUNNING_OK_S = 600.0  # running this long: there is water
OWN_COMMAND_S = 90.0  # a switch-off this soon after our command is ours
VOICE_FROM, VOICE_TO = 7, 22
_BAD = {"unknown", "unavailable", "none", ""}
SENSOR_WHY = "senzor uređaja javlja da nema vode"
SAY = (
    "Upozorenje. Ovlaživač je stao, verovatno mu nedostaje voda. "
    "Molim te dopuni rezervoar."
)
TEXT = (
    "Ovlaživač je stao a vazduh je još suv: verovatno nedostaje voda. Dopuni rezervoar."
)


class WaterWatch:
    """Watches the humidifier and the water sensors of the device."""

    def __init__(
        self,
        hass: HomeAssistant,
        runtime: HgaNewRuntime,
        engine: EnvironmentEngine,
        humidifier: str,
        sensors: tuple[str, ...] = WATER_SENSORS,
    ) -> None:
        """Bind to the runtime and the environment engine."""
        self._hass = hass
        self._rt = runtime
        self._engine = engine
        self.humidifier = humidifier
        self.sensors = sensors
        self.low = False
        self.since: str | None = None
        self.why: str | None = None
        self.sent = 0
        self._unsubs: list[Callable[[], None]] = []
        self._repeat: Callable[[], None] | None = None
        self._clear: Callable[[], None] | None = None

    def async_start(self) -> None:
        """Listen to the humidifier and its water sensors."""
        self._unsubs.append(
            async_track_state_change_event(
                self._hass, [self.humidifier, *self.sensors], self._changed
            )
        )
        if self._sensor_on():  # already empty: no change will come to tell us
            self._suspect(SENSOR_WHY)

    def async_stop(self) -> None:
        """Stop listening and timers."""
        while self._unsubs:
            self._unsubs.pop()()
        self._stop_repeat()
        self._cancel_clear()

    def status(self) -> dict[str, Any]:
        """Return the state for the status sensor."""
        return {
            "probably_no_water": self.low,
            "since": self.since,
            "why": self.why,
            "messages_sent": self.sent,
        }

    # -- watching ------------------------------------------------------------

    def _should_run(self) -> bool:
        """Return whether the engine wants the humidifier on (room too dry)."""
        d = self._engine.last
        if d is None or d.away or d.humidity is None:
            return False
        return bool(d.humidity < self._engine.policy.humidity_off_at)

    def _cancel_clear(self) -> None:
        if self._clear is not None:
            self._clear()
            self._clear = None

    @callback
    def _changed(self, event: Event[EventStateChangedData]) -> None:
        eid = str(event.data.get("entity_id", ""))
        old, new = event.data.get("old_state"), event.data.get("new_state")
        if new is None or new.state in _BAD:
            return
        if eid in self.sensors:
            # A sensor that first appears (after a restart) as "on" counts too.
            if new.state == "on" and (old is None or old.state != "on"):
                self._suspect(SENSOR_WHY)
            elif new.state == "off" and self.low and not self._sensor_on():
                self._ok()
            return
        if old is None or old.state in _BAD:
            return  # coming back from "unavailable" tells nothing
        if new.state == "on" and old.state != "on":
            self._cancel_clear()
            if self.low:
                self._clear = async_call_later(self._hass, RUNNING_OK_S, self._running)
        elif old.state == "on" and new.state == "off":
            self._cancel_clear()
            if self._engine.recently_commanded(self.humidifier, OWN_COMMAND_S):
                return
            if getattr(new.context, "user_id", None) is not None:
                return  # you switched it off in the app
            if self._should_run():
                self._suspect("stao je sam dok je vazduh još suv")

    def _sensor_on(self) -> bool:
        return any(
            (st := self._hass.states.get(s)) is not None and st.state == "on"
            for s in self.sensors
        )

    @callback
    def _running(self, _now: Any) -> None:
        self._clear = None
        st = self._hass.states.get(self.humidifier)
        if st is not None and st.state == "on" and not self._sensor_on():
            self._ok()

    # -- state ---------------------------------------------------------------

    def _suspect(self, why: str) -> None:
        if self.low:
            return
        self.low = True
        self.since = dt_util.now().isoformat()
        self.why = why
        self._rt.audit.record("humidifier_no_water", why=why)
        LOGGER.warning("Humidifier probably out of water: %s", why)
        self._hass.async_create_task(self.async_tell())
        self._repeat = async_track_time_interval(self._hass, self._again, REPEAT)
        self._rt.notify()

    def _ok(self) -> None:
        if not self.low:
            return
        self.low = False
        self.since = None
        self.why = None
        self._stop_repeat()
        self._rt.audit.record("humidifier_water_ok")
        self._hass.async_create_task(self._dismiss())
        self._rt.notify()

    def _stop_repeat(self) -> None:
        if self._repeat is not None:
            self._repeat()
            self._repeat = None

    async def _again(self, _now: Any) -> None:
        if self.low:
            now = dt_util.now()
            if VOICE_FROM <= now.hour < VOICE_TO:
                await self.async_tell()

    # -- telling -------------------------------------------------------------

    async def _call(
        self, domain: str, service: str, eids: list[str], data: dict
    ) -> bool:
        res = await self._rt.gateway.async_execute(
            AGENT,
            ToolCall(
                domain,
                service,
                eids,
                data,
                task_id=new_task_id(),
                reason="ovlaživač: verovatno nema vode",
            ),
        )
        return bool(res.ok)

    async def _dismiss(self) -> None:
        await self._call(
            "persistent_notification",
            "dismiss",
            [],
            {"notification_id": NOTIFICATION_ID},
        )

    async def async_tell(self) -> None:
        """Say it on the satellites (by day), send it to Telegram and show it."""
        await self._call(
            "persistent_notification",
            "create",
            [],
            {
                "notification_id": NOTIFICATION_ID,
                "title": "HGA NEW - ovlaživač",
                "message": TEXT,
            },
        )
        entity, _ = telegram_notifier(self._hass)
        if entity is not None:
            await self._call("notify", "send_message", [entity], {"message": TEXT})
        if VOICE_FROM <= dt_util.now().hour < VOICE_TO:
            for sat in SATELLITES:
                if self._hass.states.get(sat) is not None:
                    await self._call(
                        "assist_satellite",
                        "announce",
                        [sat],
                        {"message": SAY, "preannounce": True},
                    )
        self.sent += 1
        self._rt.notify()
