"""
Device decisions for the fine-tuned Nano model.

A device is described by what it can do, never by its name, so a new lamp or
purifier needs no retraining. What HGA remembers about it (never touch it, the
level the user likes, the habit at this hour, a recent manual switch) arrives as
fields of the same line: the model uses memory, it does not hold it. Nothing is
carried out here; an answer the device cannot do is rejected.
Standard library only, because the training scripts load this file.
"""

from __future__ import annotations

from typing import Any

# Kinds Nano may never operate by itself.
GUARDED = ("lock", "alarm", "valve", "unknown")
KINDS = ("light", "fan", "humidifier", "climate", "switch", "cover", "media",
         "vacuum", *GUARDED)  # fmt: skip
LEVELS = {"dim": (10, 30, 50, 70, 100), "speed": (25, 50, 75, 100), "hum": (50,),
          "vol": (20, 30, 40, 50)}  # fmt: skip
CLIMATE_ACTIONS = ("heat 24 high", "heat 24 med", "heat 24 auto", "cool 25 med")
_LEVEL_CAP = {"light": "dim", "fan": "speed", "humidifier": "hum", "media": "vol"}
# media_player supported_features bits
_PAUSE, _VOLUME_SET, _PLAY = 1, 4, 16384
_DOMAIN = {"alarm_control_panel": "alarm", "media_player": "media"}
_FIELDS = ("state", "lvl", "lux", "pm", "hum", "temp", "mode", "what", "vol",
           "window", "home", "room", "call", "by", "time", "hold", "user",
           "pref", "habit", "sleep", "near", "gone", "water", "tv",
           "in", "out", "diff", "tset", "speed", "calm", "stuck",
           "pet", "guest", "long", "failed", "batt", "load", "filter")  # fmt: skip


def kind_of(domain: str) -> str:
    """Return the Nano kind for a Home Assistant domain."""
    kind = _DOMAIN.get(domain, domain)
    return kind if kind in KINDS else "unknown"


def capabilities(domain: str, attributes: dict[str, Any]) -> tuple[str, ...]:
    """Read what a device can do from its Home Assistant attributes."""
    caps = ["onoff"]
    modes = set(attributes.get("supported_color_modes") or ())
    if domain == "light" and modes - {"onoff", "unknown"}:
        caps.append("dim")
    if domain == "fan" and attributes.get("percentage_step"):
        caps.append("speed")
    if domain == "humidifier" and "humidity" in attributes:
        caps.append("hum")
    if domain == "climate":
        hvac = set(attributes.get("hvac_modes") or ())
        caps += [m for m in ("heat", "cool") if m in hvac]
    if domain == "media_player":
        features = int(attributes.get("supported_features") or 0)
        if features & (_PAUSE | _PLAY):
            caps.append("play")
        if features & _VOLUME_SET:
            caps.append("vol")
    return tuple(caps)


def bucket(sensor: str, value: float) -> str:
    """Turn a reading (by device class) into the word the model knows."""
    steps = {
        "illuminance": ((10, "dark"), (80, "dim"), (None, "bright")),
        "pm25": ((15, "good"), (35, "mid"), (100, "bad"), (None, "severe")),
        "humidity": ((40, "dry"), (60, "ok"), (None, "wet")),
        "temperature": ((18, "cold"), (21, "cool"), (25, "ok"), (27, "warm"),
                        (None, "hot")),
    }[sensor]  # fmt: skip
    return next(word for top, word in steps if top is None or value < top)


def encode(device: dict[str, Any]) -> str:
    """Return one device and its situation as the line the model is trained on."""
    parts = ["act", str(device["kind"]), "caps=" + ",".join(device["caps"])]
    for key in _FIELDS:
        value = device.get(key)
        if value is None:
            continue
        if isinstance(value, bool):
            value = int(value)
        parts.append(f"{key}={value}")
    return " ".join(parts) + " ->"


def decode(  # noqa: PLR0911
    text: str, kind: str, caps: tuple[str, ...]
) -> tuple[str, int | None] | None:
    """Return (command, level) if this device can do it, else None."""
    words = text.strip().split("\n")[0].split()
    if len(words) == 3 and kind == "climate":  # noqa: PLR2004
        # The owner's table: mode, temperature and fan; never low or turbo.
        ok = words[0] in caps and " ".join(words) in CLIMATE_ACTIONS
        return (f"{words[0]} {words[2]}", int(words[1])) if ok else None
    if not words or len(words) > 2:  # noqa: PLR2004
        return None
    command, raw = words[0], words[1] if len(words) == 2 else None  # noqa: PLR2004
    if command in ("keep", "ask"):
        return (command, None) if raw is None else None
    if kind in GUARDED:
        return None
    if command in ("heat", "cool"):
        ok = command in caps and raw == {"heat": "22", "cool": "24"}[command]
        return (command, int(raw)) if ok and raw else None
    if command in ("open", "close"):
        return (command, None) if kind == "cover" and raw is None else None
    if command in ("pause", "play"):
        ok = kind == "media" and "play" in caps and raw is None
        return (command, None) if ok else None
    if command not in ("on", "off", "set") or kind == "cover":
        return None
    if raw is None:
        return (command, None) if command != "set" else None
    cap = _LEVEL_CAP.get(kind)
    if command == "off" or cap not in caps or not raw.isdigit():
        return None
    return (command, int(raw)) if int(raw) in LEVELS[cap] else None


def allowed(device: dict[str, Any], command: str) -> bool:
    """
    Check the model's answer against fixed limits, before anything is done.

    The model was seen switching a plug off with nothing to go on, so a plug
    moves only when the remembered habit says the same.
    """
    if command in ("keep", "ask"):
        return True
    if device.get("kind") in GUARDED or device.get("user") == "never":
        return False
    if device.get("hold"):
        return False
    # Music starts only from a habit, or to resume what Nano itself paused.
    if command == "play" and device.get("habit") != "on" and device.get("by") != "nano":
        return False
    return device.get("kind") != "switch" or device.get("habit") == command
