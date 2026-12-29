"""
Away mode by distance (the user's rule, 2026-12-29).

* More than 5 km from home: the away mode goes on.
* Back from a long trip: within 40 km it goes off, so the home is warm on
  arrival (the lights wait for somebody to be there).
* Back from a short trip, which never got that far: within 3 km it goes off.

Only crossing a line does anything. A mode switched by hand is left as it is
until the next line, and one switched on at home is not switched off. A reading
must hold for two minutes, because a phone sometimes jumps. Somebody still
moving about at home keeps the mode off.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

from homeassistant.helpers.event import async_track_time_interval
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util
from homeassistant.util.location import distance

from .devices import dev
from .insight import ACT, AWAY_SWITCH
from .types import ToolCall, new_task_id

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.core import HomeAssistant

    from .runtime import HgaNewRuntime

LOGGER = logging.getLogger(__name__)

# The phone itself: a person also takes a tablet that stays at home.
PHONE = dev("device_tracker.24_ultra")
INDOORS = (
    dev("binary_sensor.senzor_prisutnosti_kuhinja_occupancy"),
    dev("binary_sensor.senzor_prisutnosti_occupancy"),
)
LEAVE_KM = 5.0
WARM_UP_KM = 40.0
FAR_KM = 42.0  # beyond this the trip counts as a long one
HOME_KM = 3.0
HOLD_S = 120.0
STIRRED_S = 600.0  # movement at home this recently: somebody stayed
WORST_ACCURACY_M = 1000.0
EVERY = timedelta(seconds=30)
STORAGE_KEY = "home_generative_agent.hga_new_travel"
PHASES = ("home", "out", "far", "back")


def next_phase(phase: str, km: float) -> str:
    """Return the phase of the trip at this distance."""
    if phase == "home":
        return "out" if km > LEAVE_KM else "home"
    if km <= HOME_KM:
        return "home"
    if phase == "far":
        return "back" if km <= WARM_UP_KM else "far"
    return "far" if km > FAR_KM else phase


# The switch wanted when the trip goes from one phase to another.
SWITCH = {
    ("home", "out"): True,
    ("out", "home"): False,
    ("far", "back"): False,
    ("far", "home"): False,
    ("back", "far"): True,  # turned round
}


class Travel:
    """Follows the phone and switches the away mode at the lines."""

    def __init__(self, hass: HomeAssistant, runtime: HgaNewRuntime) -> None:
        """Start at home; ``async_load`` brings back a trip under way."""
        self._hass = hass
        self._rt = runtime
        self._store: Store = Store(hass, 1, STORAGE_KEY)
        self.phase: str | None = None
        self.km: float | None = None
        self._next: tuple[str, datetime] | None = None
        self._unsub: Callable[[], None] | None = None

    async def async_load(self) -> None:
        """Load the phase, so a restart does not forget a trip."""
        data = await self._store.async_load()
        phase = data.get("phase") if isinstance(data, dict) else None
        self.phase = phase if phase in PHASES else None

    def async_start(self) -> None:
        """Look every half a minute."""

        async def _tick(_: Any) -> None:
            await self.async_check()

        self._unsub = async_track_time_interval(
            self._hass, _tick, EVERY, cancel_on_shutdown=True
        )

    def async_stop(self) -> None:
        """Stop looking."""
        if self._unsub is not None:
            self._unsub()
            self._unsub = None

    def _measure(self) -> float | None:
        """Return the phone's distance from home in km, or None."""
        st = self._hass.states.get(PHONE)
        if st is None or st.state in ("unavailable", "unknown"):
            return None
        a = st.attributes
        if a.get("latitude") is None or a.get("longitude") is None:
            return None
        if float(a.get("gps_accuracy") or 0) > WORST_ACCURACY_M:
            return None
        here = self._hass.config
        meters = distance(here.latitude, here.longitude, a["latitude"], a["longitude"])
        return None if meters is None else meters / 1000.0

    def _somebody_inside(self) -> bool:
        now = dt_util.utcnow()
        for eid in INDOORS:
            st = self._hass.states.get(eid)
            if st is None or st.state not in ("on", "off"):
                continue
            if st.state == "on":
                return True
            # a restart also changes the state: only a change from "on" counts,
            # and that one is at most a few minutes older than the movement
            if (now - st.last_changed).total_seconds() < STIRRED_S:
                return True
        return False

    async def async_check(self) -> bool:  # noqa: PLR0911
        """Take one reading; return whether the away mode was switched."""
        km = self._measure()
        if km is None:
            self._next = None
            return False
        self.km = round(km, 1)
        if self.phase is None:  # first run: where the phone is, nothing switched
            self.phase = "home" if km <= LEAVE_KM else "far" if km > FAR_KM else "out"
            self._save()
            return False
        new = next_phase(self.phase, km)
        if new == self.phase:
            self._next = None
            return False
        now = dt_util.utcnow()
        if self._next is None or self._next[0] != new:
            self._next = (new, now)
            return False
        if (now - self._next[1]).total_seconds() < HOLD_S:
            return False
        want = SWITCH.get((self.phase, new))
        if want and self._somebody_inside():
            return False  # asked again at the next reading
        old, self.phase = self.phase, new
        self._next = None
        self._save()
        if want is None or self._hass.states.is_state(
            AWAY_SWITCH, "on" if want else "off"
        ):
            return False
        return await self._switch(old, new, on=want)

    async def _switch(self, old: str, new: str, *, on: bool) -> bool:
        res = await self._rt.gateway.async_execute(
            ACT,
            ToolCall(
                "input_boolean",
                "turn_on" if on else "turn_off",
                [AWAY_SWITCH],
                {},
                task_id=new_task_id(),
                reason=f"udaljenost od kuće {self.km:g} km",
            ),
        )
        self._rt.audit.record(
            "travel_away", on=on, km=self.km, trip=f"{old}->{new}", ok=bool(res.ok)
        )
        word = "uključio" if on else "isključio"
        text = (
            f"Udaljen si {self.km:g} km od kuće: {word} sam Režim odsustva."
            if res.ok
            else f"Udaljen si {self.km:g} km od kuće, ali nisam {word} Režim "
            f"odsustva ({res.outcome.value}). Promeni ga na tabli."
        )
        if self._rt.insight is not None:
            await self._rt.insight.tell("travel", text)
        return bool(res.ok)

    def _save(self) -> None:
        self._store.async_delay_save(lambda: {"phase": self.phase}, 1)

    def status(self) -> dict[str, Any]:
        """Return the state for the status service."""
        return {"phase": self.phase, "km": self.km}


__all__ = ["PHONE", "Travel", "next_phase"]
