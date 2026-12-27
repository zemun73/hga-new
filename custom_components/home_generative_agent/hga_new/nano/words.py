"""Describe the purifier and the climate in the words Nano v3 was trained on."""

from __future__ import annotations

from typing import Any

HEAT_BELOW = 23.5  # Nano may start heating below this (owner's coldest rule)
_CALM_S = 600  # clean air this long before the purifier may stop
_ROOM = ((21.5, "low"), (22, "under"), (22.5, "ok"), (23, "mid"), (23.5, "over"),
         (24, "high"), (26, "warm"))  # fmt: skip
_SPEED = {"auto": "auto", "medium": "med", "high": "high"}


def purifier(device: dict[str, Any], pm: float, real: float, below_s: float) -> None:
    """Rewrite the purifier line; ``real`` is the running speed in percent."""
    device["pm"] = "clean" if pm < 10 else "some" if pm < 25 else "high"  # noqa: PLR2004
    if real:
        device["lvl"] = 75 if real >= 75 else 50  # noqa: PLR2004
    if pm < 10 and below_s >= _CALM_S:  # noqa: PLR2004
        device["calm"] = 1


def _outdoor(out: float) -> str:
    for top, word in ((-5, "frost"), (0, "freeze"), (8, "cold")):
        if out <= top:
            return word
    return "cool" if out < 15 else "mild" if out <= 25 else "hot"  # noqa: PLR2004


def climate(device: dict[str, Any], st: Any, indoor: float, outdoor: float) -> None:
    """Rewrite the climate line: room and outdoor bands and what the unit is set to."""
    device.pop("temp", None)
    device.pop("mode", None)
    device["caps"] = tuple(c for c in device["caps"] if c != "cool")
    device["in"] = next((w for top, w in _ROOM if indoor < top), "hot")
    device["out"] = _outdoor(outdoor)
    if device["out"] == "mild":
        device["diff"] = "colder" if outdoor < indoor else "warmer"
    if st.state == "off":
        return
    device["mode"] = st.state
    target = st.attributes.get("temperature")
    if target is not None:
        device["tset"] = round(float(target))
    speed = _SPEED.get(str(st.attributes.get("fan_mode")))
    if speed:
        device["speed"] = speed


def split(command: str) -> tuple[str, str | None]:
    """Turn "heat med" into ("heat", "medium"); other commands have no fan."""
    verb, _, fan = command.partition(" ")
    return verb, {"med": "medium", "auto": "auto", "high": "high"}.get(fan)


def speed(level: int | None, pm: float) -> int | None:
    """Full power for very dirty air: the model's "high" stops at 75."""
    return 100 if level == 75 and pm >= 50 else level  # noqa: PLR2004
