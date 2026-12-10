"""
Sensor readings with a verdict: usable, or why not.

A reading is only used when it exists, is available, is a known value, is a
number where a number is needed, is plausible and is fresh. Anything else is
named (missing, unavailable, unknown, stale, not a number, out of range) so a
decision can say which sensor it did not trust and why. Pure apart from reading
the state machine; the clock is passed in.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant


class Validity(StrEnum):
    """Why a reading can or cannot be used."""

    OK = "ok"
    MISSING = "missing"
    UNAVAILABLE = "unavailable"
    UNKNOWN = "unknown"
    STALE = "stale"
    NOT_NUMBER = "not_number"
    OUT_OF_RANGE = "out_of_range"


@dataclass(frozen=True, slots=True)
class Reading:
    """One entity, read once."""

    entity_id: str
    validity: Validity
    state: str | None = None
    value: float | None = None
    age_s: float | None = None

    @property
    def ok(self) -> bool:
        """Return whether the reading may be used."""
        return self.validity is Validity.OK

    def why(self) -> str:
        """Return a short human reason for a rejected reading."""
        if self.validity is Validity.STALE and self.age_s is not None:
            return f"{self.entity_id}: zastarelo ({self.age_s / 60:.0f} min)"
        if self.validity is Validity.OUT_OF_RANGE:
            return f"{self.entity_id}: nemoguća vrednost {self.state}"
        return f"{self.entity_id}: {self.validity.value}"


def read(  # noqa: PLR0913, PLR0911
    hass: HomeAssistant,
    entity_id: str,
    *,
    now: float,
    numeric: bool = True,
    max_age_s: float | None = 3600.0,
    plausible: tuple[float, float] | None = None,
) -> Reading:
    """Read ``entity_id`` and say whether it can be trusted. ``now`` is epoch s."""
    st = hass.states.get(entity_id)
    if st is None:
        return Reading(entity_id, Validity.MISSING)
    if st.state == "unavailable":
        return Reading(entity_id, Validity.UNAVAILABLE, st.state)
    if st.state in ("unknown", "none", ""):
        return Reading(entity_id, Validity.UNKNOWN, st.state)
    stamp = st.last_reported or st.last_updated
    age = max(0.0, now - stamp.timestamp())
    if max_age_s is not None and age > max_age_s:
        return Reading(entity_id, Validity.STALE, st.state, age_s=age)
    if not numeric:
        return Reading(entity_id, Validity.OK, st.state, age_s=age)
    try:
        value = float(st.state)
    except ValueError:
        return Reading(entity_id, Validity.NOT_NUMBER, st.state, age_s=age)
    if math.isnan(value) or (  # NaN, or outside what the sensor can physically say
        plausible is not None and not plausible[0] <= value <= plausible[1]
    ):
        return Reading(entity_id, Validity.OUT_OF_RANGE, st.state, value, age)
    return Reading(entity_id, Validity.OK, st.state, value, age)
