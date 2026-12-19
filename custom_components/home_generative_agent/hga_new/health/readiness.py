"""
Tell start-up from a real fault in a sensor.

Right after a restart most sensors are ``unavailable`` for a while because
their integrations are still loading. That is not a fault. ``Readiness`` knows
whether the house is still coming up, and ``classify_sensor`` says *why* one
reading is missing: the integration is loading, it just dropped out, it has
been gone for a while, it stopped updating, or it reports something that
cannot be true.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from homeassistant.config_entries import ConfigEntryState
from homeassistant.const import EVENT_HOMEASSISTANT_STARTED
from homeassistant.core import CoreState
from homeassistant.helpers import entity_registry as er

from ...core.lifecycle import listen_once_safe  # noqa: TID252

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from homeassistant.core import Event, HomeAssistant

UNREADABLE = {"unavailable", "unknown"}
LOADING_STATES = {
    ConfigEntryState.SETUP_IN_PROGRESS,
    ConfigEntryState.SETUP_RETRY,
    ConfigEntryState.NOT_LOADED,
}

# Physical limits per role: outside them a reading is wrong, not just unusual.
PLAUSIBLE: dict[str, tuple[float, float]] = {
    "pm25": (0.0, 1500.0),
    "temperature": (-40.0, 60.0),
    "humidity": (0.0, 100.0),
}


class Phase(StrEnum):
    """Where the house is in its start-up."""

    STARTING = "starting"
    STEADY = "steady"


class Kind(StrEnum):
    """Why a sensor is (or is not) a problem."""

    OK = "ok"
    STARTING = "starting"  # Home Assistant is still coming up
    LOADING = "integration_loading"  # its integration is being set up
    TRANSIENT = "unavailable_transient"  # gone for a short while
    PERSISTENT = "unavailable_persistent"  # gone for long: a real fault
    STALE = "stale"  # readable but not updating
    IMPLAUSIBLE = "implausible"  # a value that cannot be true


# Only these are findings. The rest are explained but not reported.
FINDINGS = {Kind.PERSISTENT, Kind.STALE, Kind.IMPLAUSIBLE}


@dataclass(slots=True, frozen=True)
class SensorVerdict:
    """The classification of one sensor reading."""

    kind: Kind
    detail: str = ""

    @property
    def is_finding(self) -> bool:
        """Return whether this is something to report."""
        return self.kind in FINDINGS


class Readiness:
    """Know whether Home Assistant (and the sensors we need) are up yet."""

    def __init__(
        self,
        hass: HomeAssistant,
        *,
        grace_s: float = 180.0,
        cap_s: float = 600.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """Start watching; if HA is already running, its start counts from now."""
        self._hass = hass
        self._clock = clock
        self.grace_s = grace_s
        self.cap_s = cap_s
        self.begun = clock()
        self.ha_started: float | None = (
            self.begun if hass.state is CoreState.running else None
        )
        self._wanted: set[str] = set()
        self._seen: set[str] = set()
        self._unsub: Callable[[], None] | None = None
        if self.ha_started is None:
            self._unsub = listen_once_safe(
                hass, EVENT_HOMEASSISTANT_STARTED, self._started
            )

    def _started(self, _: Event) -> None:
        self.ha_started = self._clock()

    def close(self) -> None:
        """Stop listening."""
        if self._unsub is not None:
            self._unsub()
            self._unsub = None

    def watch(self, entity_ids: Iterable[str]) -> None:
        """Say which entities must have been readable once before it is steady."""
        self._wanted |= {e for e in entity_ids if e}

    def _update_seen(self) -> None:
        for eid in self._wanted - self._seen:
            st = self._hass.states.get(eid)
            if st is not None and st.state not in UNREADABLE:
                self._seen.add(eid)

    def phase(self) -> Phase:
        """Return STARTING until HA is up, the grace is over and sensors were seen."""
        now = self._clock()
        if self.ha_started is None or now - self.ha_started < self.grace_s:
            return Phase.STARTING
        self._update_seen()
        if self._wanted - self._seen and now - self.begun < self.cap_s:
            return Phase.STARTING
        return Phase.STEADY

    def status(self) -> dict[str, object]:
        """Return what the supervisor knows about the start-up."""
        self._update_seen()
        return {
            "phase": self.phase().value,
            "ha_started": self.ha_started is not None,
            "waiting_for": sorted(self._wanted - self._seen),
        }


def _entry_state(hass: HomeAssistant, entity_id: str) -> ConfigEntryState | None:
    ent = er.async_get(hass).async_get(entity_id)
    if ent is None or not ent.config_entry_id:
        return None
    entry = hass.config_entries.async_get_entry(ent.config_entry_id)
    return entry.state if entry else None


def classify_sensor(  # noqa: PLR0911, PLR0913
    hass: HomeAssistant,
    entity_id: str,
    role: str,
    ready: Readiness,
    *,
    transient_s: float = 300.0,
    stale_s: float = 1800.0,
    now: float | None = None,
) -> SensorVerdict:
    """Say why a sensor is or is not a problem."""
    now = time.time() if now is None else now
    starting = ready.phase() is Phase.STARTING
    st = hass.states.get(entity_id)
    if st is None or st.state in UNREADABLE:
        if starting:
            return SensorVerdict(Kind.STARTING, "Home Assistant is still starting")
        entry_state = _entry_state(hass, entity_id)
        if entry_state in LOADING_STATES:
            return SensorVerdict(
                Kind.LOADING, f"its integration is {entry_state.value}"
            )
        if st is None:
            return SensorVerdict(Kind.PERSISTENT, f"{entity_id} does not exist")
        gone_s = now - st.last_changed.timestamp()
        if gone_s < transient_s:
            return SensorVerdict(Kind.TRANSIENT, f"unavailable for {round(gone_s)} s")
        return SensorVerdict(
            Kind.PERSISTENT, f"unavailable for {round(gone_s / 60)} min"
        )
    limits = PLAUSIBLE.get(role)
    if limits is not None:
        try:
            value = float(st.state)
        except ValueError:
            return SensorVerdict(Kind.IMPLAUSIBLE, f"{role} is {st.state!r}")
        if not limits[0] <= value <= limits[1]:
            return SensorVerdict(
                Kind.IMPLAUSIBLE,
                f"{role} {value:g} is outside {limits[0]}..{limits[1]}",
            )
    if not starting:
        age = now - st.last_reported.timestamp()
        if age > stale_s:
            return SensorVerdict(Kind.STALE, f"no update for {round(age / 60)} min")
    return SensorVerdict(Kind.OK)
