"""
Sensor watch rules: what the brain can say about the house with no model.

Three rules that only observe (they have no action, so they can change nothing):
is the air dangerous, is the room outside a comfortable temperature, is the
air too dry or too damp. A reading that is missing, stale or impossible makes
the engine answer "cannot decide, the sensor is not reliable" instead of a
guess, which is the sensor check. The numbers are plain data; the user's
regulation of devices stays with the environment engine and the climate module.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..devices import dev  # noqa: TID252
from .rules import Input, Rule

if TYPE_CHECKING:
    from .rules import Facts

HUMIDITY = dev("sensor.smart_ir_with_t_h_sensor_humidity")
PM25_DANGEROUS = 100.0
TEMPERATURE_COMFORT = (18.0, 26.0)
HUMIDITY_COMFORT = (30.0, 65.0)


def sensor_watch_rules(
    *,
    pm25: str | None,
    temperature: str | None,
    humidity: str | None,
) -> list[Rule]:
    """Return the observation rules for the sensors that exist."""
    rules: list[Rule] = []
    if pm25:

        def air(f: Facts) -> bool | None:
            v = f.num("pm25")
            return None if v is None else v >= PM25_DANGEROUS

        rules.append(
            Rule(
                id="watch-air",
                description=(
                    f"PM2.5 u sobi je {PM25_DANGEROUS:.0f} ili više (samo posmatra)"
                ),
                inputs=(
                    Input("pm25", (pm25,), max_age_s=1800, plausible=(0.0, 1500.0)),
                ),
                when=air,
                hold_s=300.0,
                priority=10,
            )
        )
    if temperature:
        low, high = TEMPERATURE_COMFORT

        def temp(f: Facts) -> bool | None:
            v = f.num("t")
            return None if v is None else not low <= v <= high

        rules.append(
            Rule(
                id="watch-temperature",
                description=f"temperatura van {low:.0f}-{high:.0f} °C (samo posmatra)",
                inputs=(
                    Input("t", (temperature,), max_age_s=3600, plausible=(-10.0, 50.0)),
                ),
                when=temp,
                hold_s=600.0,
                priority=10,
            )
        )
    if humidity:
        low_h, high_h = HUMIDITY_COMFORT

        def damp(f: Facts) -> bool | None:
            v = f.num("rh")
            return None if v is None else not low_h <= v <= high_h

        rules.append(
            Rule(
                id="watch-humidity",
                description=f"vlažnost van {low_h:.0f}-{high_h:.0f} % (samo posmatra)",
                inputs=(
                    Input("rh", (humidity,), max_age_s=3600, plausible=(0.0, 100.0)),
                ),
                when=damp,
                hold_s=600.0,
                priority=10,
            )
        )
    return rules
