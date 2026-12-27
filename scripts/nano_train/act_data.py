# ruff: noqa: ANN001, ANN201, D103, PLR0911, PLR0912, S311, PLR2004 - a script
"""
Device examples for Nano: what to do with a device in a situation.

``label`` is the policy the model learns. Change it where it does not match the
house. The order matters: what the user said beats every rule below it.
"""

LIGHT_LEVEL = {"morning": 70, "day": 100, "evening": 50, "night": 10}
FAN_LEVEL = {"good": 25, "mid": 50, "bad": 75, "severe": 100}


def _switch_on(d, level, cap):
    return f"on {level}" if cap in d["caps"] else "on"


def media_label(d):
    """TV and music, as the owner asked: ask when away, leave it on room exit."""
    state, caps, night = d["state"], d["caps"], d.get("time") == "night"
    if not d.get("home", 1):
        return "keep" if state == "off" else "ask"
    if d.get("call"):
        return "pause" if state == "playing" and "play" in caps else "keep"
    if state == "paused" and d.get("by") == "nano":
        return "play" if "play" in caps else "keep"
    if state == "playing":
        return "set 20" if night and d.get("vol") == "high" and "vol" in caps else "keep"
    if state != "off":
        return "off" if night and d.get("habit") == "off" else "keep"
    start = d.get("habit") == "on" and d.get("room", 1) and not night
    return "play" if start and d.get("what") == "music" and "play" in caps else "keep"


# Checked by hand against what the owner answered: (fields, expected).
_TV = {"kind": "media", "caps": ["onoff", "play", "vol"], "home": 1, "room": 1}
MEDIA_HAND = [
    ({"state": "playing", "what": "video", "home": 0, "time": "day"}, "ask"),
    ({"state": "playing", "what": "music", "home": 0, "time": "night"}, "ask"),
    ({"state": "on", "home": 0, "time": "evening"}, "ask"),
    ({"state": "off", "home": 0, "time": "day"}, "keep"),
    ({"state": "playing", "what": "video", "room": 0, "time": "day"}, "keep"),
    ({"state": "playing", "what": "music", "room": 0, "time": "evening"}, "keep"),
    ({"state": "playing", "vol": "high", "time": "night"}, "set 20"),
    ({"state": "playing", "vol": "high", "room": 0, "time": "night"}, "set 20"),
    ({"state": "playing", "vol": "low", "time": "night"}, "keep"),
    ({"state": "playing", "vol": "high", "time": "day"}, "keep"),
    ({"state": "playing", "call": 1, "time": "day"}, "pause"),
    ({"state": "paused", "by": "nano", "time": "day"}, "play"),
    ({"state": "paused", "time": "day"}, "keep"),
    ({"state": "paused", "habit": "off", "time": "night"}, "off"),
    ({"state": "off", "what": "music", "habit": "on", "time": "morning"}, "play"),
    ({"state": "off", "what": "music", "habit": "on", "time": "night"}, "keep"),
    ({"state": "off", "what": "video", "habit": "on", "time": "evening"}, "keep"),
    ({"state": "playing", "hold": 1, "vol": "high", "time": "night"}, "keep"),
]
MEDIA_HAND = [({**_TV, **fields}, want) for fields, want in MEDIA_HAND]


def label(d):
    kind, on = d["kind"], d.get("state") in ("on", "open")
    home, room, time = d.get("home", 1), d.get("room", 1), d.get("time", "day")
    habit = d.get("habit")
    if kind in ("lock", "alarm", "valve", "unknown"):
        return "ask"
    if d.get("user") == "never":
        return "keep"
    if kind == "media" and not d.get("home", 1):
        return media_label(d)
    if d.get("hold"):
        return "keep"
    if kind == "media":
        return media_label(d)
    off = "off" if on else "keep"
    if kind == "light":
        if not home or (on and not room):
            return off
        if on:
            if d.get("lux") == "bright" and time in ("morning", "day"):
                return "off"
            if time == "night" and "dim" in d["caps"] and d.get("lvl", 0) > 30:
                return f"set {d.get('pref') or 10}"
            return "keep"
        if d.get("lux") != "dark" or not room or habit == "off":
            return "keep"
        return _switch_on(d, d.get("pref") or LIGHT_LEVEL[time], "dim")
    if kind == "fan":
        pm = d.get("pm", "good")
        if pm == "good" and not home:
            return off
        level = d.get("pref") or FAN_LEVEL[pm]
        if time == "night" and pm != "severe":
            level = min(level, 50)
        if not on:
            bad = pm in ("bad", "severe")
            return _switch_on(d, level, "speed") if bad else "keep"
        if "speed" in d["caps"] and d.get("lvl") != level:
            return f"set {level}"
        return "keep"
    if kind == "humidifier":
        if d.get("window") or not home or d.get("hum") == "wet":
            return off
        if not on and d.get("hum") == "dry":
            return _switch_on(d, 50, "hum")
        return "keep"
    if kind == "climate":
        temp, mode = d.get("temp", "ok"), d.get("mode")
        if d.get("window") or not home:
            return off
        if on:
            wrong = (mode == "heat" and temp == "hot") or (
                mode == "cool" and temp == "cold"
            )
            return "off" if wrong else "keep"
        if temp == "cold" and "heat" in d["caps"]:
            return "heat 22"
        if temp == "hot" and "cool" in d["caps"]:
            return "cool 24"
        return "keep"
    if kind == "switch":
        if habit == "off" and on:
            return "off"
        return "on" if habit == "on" and not on and home else "keep"
    if kind == "cover":
        if on and time in ("day", "evening") and d.get("temp") == "hot":
            return "close"
        if on and time == "night" and habit == "off":
            return "close"
        return "open" if not on and habit == "on" and time == "morning" else "keep"
    # vacuum
    if on:
        return "off" if home and time == "night" else "keep"
    return "on" if habit == "on" and not home and time == "day" else "keep"


def one(rng, act):
    kind = rng.choice(
        ["light"] * 6 + ["fan"] * 4 + ["humidifier"] * 3 + ["climate"] * 3
        + ["switch", "cover", "vacuum"] * 1 + ["media"] * 8
        + list(act.GUARDED)
    )  # fmt: skip
    extra = {"light": ["dim"], "fan": ["speed"], "humidifier": ["hum"],
             "climate": ["heat", "cool"], "media": ["play", "vol"]}.get(kind, [])  # fmt: skip
    caps = ["onoff", *[c for c in extra if rng.random() < 0.75]]
    state = rng.choice(["on", "off"])
    if kind == "cover":
        state = rng.choice(["open", "closed"])
    d = {"kind": kind, "caps": caps, "state": state}
    d["home"] = int(rng.random() < 0.7)
    d["time"] = rng.choice(["morning", "day", "evening", "night"])
    if kind in ("light", "media"):
        d["room"] = int(rng.random() < 0.7)
    if kind == "light":
        d["lux"] = rng.choice(["dark", "dark", "dim", "bright"])
    if kind == "fan":
        d["pm"] = rng.choice(["good", "mid", "bad", "severe"])
    if kind == "humidifier":
        d["hum"] = rng.choice(["dry", "ok", "wet"])
    if kind in ("climate", "cover"):
        d["temp"] = rng.choice(["cold", "cool", "ok", "warm", "hot"])
    if kind == "climate" and state == "on":
        d["mode"] = rng.choice(["heat", "cool"])
    if kind in ("humidifier", "climate") and rng.random() < 0.2:
        d["window"] = "open"
    level = {"light": "dim", "fan": "speed"}.get(kind)
    if level in caps and state == "on":
        d["lvl"] = rng.choice(act.LEVELS[level])
    if rng.random() < 0.08:
        d["hold"] = 1
    if rng.random() < 0.06:
        d["user"] = "never"
    if level in caps and rng.random() < 0.2:
        d["pref"] = rng.choice(act.LEVELS[level])
    if rng.random() < (0.5 if kind == "media" else 0.3):
        d["habit"] = rng.choice(["on", "off"])
    if kind == "media":
        media_fields(rng, d)
    return d


def media_fields(rng, d):
    """Fill in what a TV or a speaker is doing right now."""
    d["state"] = rng.choice(["playing", "playing", "paused", "on", "off"])
    d["what"] = rng.choice(["video", "music"])
    if d["state"] != "off":
        d["vol"] = rng.choice(["low", "mid", "high"])
    if rng.random() < 0.15:
        d["call"] = 1
    if d["state"] == "paused" and rng.random() < 0.4:
        d["by"] = "nano"


def rows(rng, act, count, skip):
    """Return ``count`` examples whose lines are not in ``skip``."""
    out = []
    while len(out) < count:
        device = one(rng, act)
        line = act.encode(device)
        if line not in skip:
            out.append({"in": line, "out": label(device)})
    return out
