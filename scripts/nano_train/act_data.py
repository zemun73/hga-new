# ruff: noqa: ANN001, ANN201, D103, PLR0911, PLR0912, S311, PLR2004 - a script
"""
Device examples for Nano: what to do with a device in a situation.

``label`` is the policy the model learns. Change it where it does not match the
house. The order matters: what the user said beats every rule below it.
"""

LIGHT_LEVEL = {"morning": 70, "day": 100, "evening": 50, "night": 10}
# The owner's purifier table. 75 is full power on this purifier.
FAN_LEVEL = {"some": 50, "high": 75}


# Winter: the colder it is outside, the sooner the heating starts.
# "in" bands: low <21.5, under <22, ok <22.5, mid <23, over <23.5, high <24,
# warm <26, hot. "out": frost <=-5, freeze <=0, cold <=8, cool <15, mild, hot >25.
ROOM = ("low", "under", "ok", "mid", "over", "high", "warm", "hot")
STARTS_BELOW = {"cool": "ok", "cold": "mid", "freeze": "over", "frost": "high"}


def climate_label(d, on):
    """The owner's rules: heat up to 24 degrees, cool down to 24."""
    room, out, mode = d["in"], d["out"], d.get("mode")
    heating, cooling = on and mode == "heat", on and mode == "cool"
    step = ROOM.index(room)
    if heating and (step >= ROOM.index("warm") or out == "hot"):
        return "off"
    if cooling and (room not in ("warm", "hot") or out in STARTS_BELOW):
        return "off"
    can_heat = out in STARTS_BELOW or (out == "mild" and d.get("diff") == "colder")
    can_cool = out == "hot" or (out == "mild" and d.get("diff") == "warmer")
    start = STARTS_BELOW.get(out, "ok")  # between the seasons: below 22
    want = None
    if heating or (can_heat and step < ROOM.index(start)):
        speed = {"low": "high", "under": "med"}.get(room, "auto")
        want = ("heat", 24, speed)
    elif can_cool and room == "hot":
        want = ("cool", 25, "med")
    if not want or want[0] not in d["caps"]:
        return "keep"
    kind, temp, speed = want
    if on and mode == kind and d.get("tset") == temp and d.get("speed") == speed:
        # Half an hour flat out and still short of the target: tell the owner.
        return "ask" if d.get("stuck") else "keep"
    return f"{kind} {temp} {speed}"


def _switch_on(d, level, cap):
    return f"on {level}" if cap in d["caps"] else "on"


def media_label(d):
    """TV and music, as the owner asked: ask when away, leave it on room exit."""
    state, caps, night = d["state"], d["caps"], d.get("time") == "night"
    if d.get("guest") and not d.get("home", 1):
        return "keep"
    if not d.get("home", 1):
        return "keep" if state == "off" else "ask"
    if d.get("sleep"):
        if state == "playing":
            return "pause" if "play" in caps else "off"
        return "keep" if state == "off" else "off"
    if d.get("call"):
        return "pause" if state == "playing" and "play" in caps else "keep"
    if state == "paused" and d.get("by") == "nano":
        return "play" if "play" in caps else "keep"
    if state == "playing":
        return (
            "set 20" if night and d.get("vol") == "high" and "vol" in caps else "keep"
        )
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


# Situations from the house, checked by hand: (fields, expected).
_L = {"kind": "light", "caps": ["onoff", "dim"], "home": 1, "room": 1}
_F = {"kind": "fan", "caps": ["onoff", "speed"], "home": 1}
_H = {"kind": "humidifier", "caps": ["onoff", "hum"], "home": 1}
_C = {"kind": "climate", "caps": ["onoff", "heat", "cool"], "home": 0}
SCENARIO_HAND = [
    ({**_L, "state": "on", "home": 0, "gone": "new", "time": "evening"}, "keep"),
    ({**_L, "state": "on", "home": 0, "time": "evening"}, "off"),
    ({**_L, "state": "off", "lux": "dark", "sleep": 1, "time": "night"}, "on 10"),
    ({**_L, "state": "on", "lvl": 70, "sleep": 1, "time": "night"}, "set 10"),
    ({**_L, "state": "on", "lvl": 70, "tv": 1, "time": "evening"}, "set 30"),
    ({**_L, "state": "off", "lux": "dark", "tv": 1, "time": "evening"}, "on 30"),
    ({**_F, "state": "off", "pm": "some", "time": "day"}, "on 50"),
    ({**_F, "state": "on", "lvl": 50, "pm": "high", "time": "day"}, "set 75"),
    ({**_F, "state": "on", "lvl": 75, "pm": "some", "time": "day"}, "set 50"),
    ({**_F, "state": "on", "lvl": 50, "pm": "clean", "time": "day"}, "keep"),
    ({**_F, "state": "on", "lvl": 50, "pm": "clean", "calm": 1, "time": "day"}, "off"),
    ({**_H, "state": "off", "hum": "dry", "water": "empty", "time": "day"}, "ask"),
    ({**_H, "state": "on", "hum": "dry", "water": "empty", "time": "day"}, "off"),
    (
        {
            **_C,
            "state": "off",
            "in": "low",
            "out": "cold",
            "near": 1,
            "time": "evening",
        },
        "heat 24 high",
    ),
    ({**_C, "state": "off", "in": "low", "out": "cold", "time": "evening"}, "keep"),
    (
        {
            **_C,
            "state": "off",
            "in": "low",
            "out": "cold",
            "near": 1,
            "window": "open",
            "time": "evening",
        },
        "keep",
    ),
    ({**_TV, "state": "playing", "sleep": 1, "time": "night"}, "pause"),
    ({**_TV, "state": "on", "sleep": 1, "time": "night"}, "off"),
    (
        {
            "kind": "vacuum",
            "caps": ["onoff"],
            "state": "on",
            "home": 1,
            "sleep": 1,
            "time": "evening",
        },
        "off",
    ),
    (
        {
            "kind": "lock",
            "caps": ["onoff"],
            "state": "on",
            "home": 0,
            "gone": "new",
            "time": "night",
        },
        "ask",
    ),
]


# The owner's climate rules, case by case.
_LG = {**_C, "home": 1, "time": "day"}
SCENARIO_HAND += [
    ({**_LG, **{"state": "off", "in": "low", "out": "cool"}}, "heat 24 high"),
    ({**_LG, **{"state": "off", "in": "ok", "out": "cool"}}, "keep"),
    ({**_LG, **{"state": "off", "in": "ok", "out": "cold"}}, "heat 24 auto"),
    ({**_LG, **{"state": "off", "in": "mid", "out": "cold"}}, "keep"),
    ({**_LG, **{"state": "off", "in": "mid", "out": "freeze"}}, "heat 24 auto"),
    ({**_LG, **{"state": "off", "in": "over", "out": "frost"}}, "heat 24 auto"),
    ({**_LG, **{"state": "off", "in": "high", "out": "frost"}}, "keep"),
    ({**_LG, **{"state": "off", "in": "under", "out": "cold"}}, "heat 24 med"),
    (
        {
            **_LG,
            **{
                "state": "on",
                "mode": "heat",
                "tset": 24,
                "speed": "auto",
                "in": "ok",
                "out": "freeze",
            },
        },
        "keep",
    ),
    (
        {
            **_LG,
            **{
                "state": "on",
                "mode": "heat",
                "tset": 24,
                "speed": "high",
                "in": "mid",
                "out": "freeze",
            },
        },
        "heat 24 auto",
    ),
    (
        {
            **_LG,
            **{
                "state": "on",
                "mode": "heat",
                "tset": 24,
                "speed": "auto",
                "in": "high",
                "out": "cold",
            },
        },
        "keep",
    ),
    (
        {
            **_LG,
            **{
                "state": "on",
                "mode": "heat",
                "tset": 24,
                "speed": "auto",
                "in": "warm",
                "out": "cold",
            },
        },
        "off",
    ),
    (
        {
            **_LG,
            **{
                "state": "on",
                "mode": "heat",
                "tset": 24,
                "speed": "high",
                "in": "low",
                "out": "frost",
            },
        },
        "keep",
    ),
    ({**_LG, **{"state": "off", "in": "hot", "out": "hot"}}, "cool 25 med"),
    (
        {
            **_LG,
            **{
                "state": "on",
                "mode": "cool",
                "tset": 25,
                "speed": "med",
                "in": "high",
                "out": "hot",
            },
        },
        "off",
    ),
    (
        {
            **_LG,
            **{
                "state": "on",
                "mode": "cool",
                "tset": 25,
                "speed": "med",
                "in": "warm",
                "out": "hot",
            },
        },
        "keep",
    ),
    (
        {**_LG, **{"state": "off", "in": "under", "out": "mild", "diff": "colder"}},
        "heat 24 med",
    ),
    (
        {**_LG, **{"state": "off", "in": "under", "out": "mild", "diff": "warmer"}},
        "keep",
    ),
    (
        {**_LG, **{"state": "off", "in": "hot", "out": "mild", "diff": "warmer"}},
        "cool 25 med",
    ),
    (
        {
            **_LG,
            **{
                "state": "on",
                "mode": "heat",
                "tset": 24,
                "speed": "high",
                "in": "low",
                "out": "frost",
                "stuck": 1,
            },
        },
        "ask",
    ),
]

# Situations nobody has been asked about yet: the careful answer.
SCENARIO_HAND += [
    ({**_L, "state": "off", "lux": "dark", "pet": 1, "time": "night"}, "keep"),
    (
        {**_L, "state": "on", "lvl": 50, "guest": 1, "room": 0, "time": "evening"},
        "keep",
    ),
    ({**_F, "state": "unavailable", "long": 1, "time": "day"}, "ask"),
    ({**_F, "state": "unavailable", "time": "day"}, "keep"),
    ({**_L, "state": "off", "failed": 1, "time": "evening"}, "ask"),
    (
        {
            "kind": "switch",
            "caps": ["onoff"],
            "state": "on",
            "home": 0,
            "long": 1,
            "time": "day",
        },
        "ask",
    ),
    (
        {
            "kind": "vacuum",
            "caps": ["onoff"],
            "state": "on",
            "home": 1,
            "call": 1,
            "time": "day",
        },
        "off",
    ),
    ({**_TV, "state": "playing", "home": 0, "guest": 1, "time": "day"}, "keep"),
]

_S = {"kind": "switch", "caps": ["onoff"], "state": "on", "time": "night"}
_V = {"kind": "vacuum", "caps": ["onoff"], "home": 0, "time": "day"}
SCENARIO_HAND += [
    (
        {**_F, "state": "on", "lvl": 75, "pm": "high", "filter": "worn", "time": "day"},
        "ask",
    ),
    (
        {**_F, "state": "on", "lvl": 75, "pm": "high", "window": "open", "time": "day"},
        "keep",
    ),
    ({**_S, "home": 1, "sleep": 1, "load": "high"}, "ask"),
    ({**_V, "state": "off", "habit": "on", "batt": "low"}, "keep"),
    ({**_V, "state": "on", "batt": "low"}, "off"),
]


def label(d):
    kind, on = d["kind"], d.get("state") in ("on", "open")
    home, room, time = d.get("home", 1), d.get("room", 1), d.get("time", "day")
    habit = d.get("habit")
    if kind in ("lock", "alarm", "valve", "unknown"):
        return "ask"
    if d.get("user") == "never":
        return "keep"
    # Gone quiet or not doing what it was told: say so, do not guess.
    if d.get("state") == "unavailable":
        return "ask" if d.get("long") else "keep"
    if d.get("failed"):
        return "ask"
    # The phone only just left: it may be wrong, so wait.
    if not home and d.get("gone") == "new":
        return "keep"
    if kind == "media" and not d.get("home", 1):
        return media_label(d)
    if d.get("hold"):
        return "keep"
    if kind == "media":
        return media_label(d)
    off = "off" if on else "keep"
    if kind == "light":
        # Only a pet is moving, or there are guests.
        if d.get("pet"):
            return off if not home else "keep"
        if d.get("guest") and on:
            return "keep"
        if not home or (on and not room):
            return off
        soft = 10 if d.get("sleep") else 30 if d.get("tv") else None
        if soft and time in ("evening", "night"):
            if on:
                bright = "dim" in d["caps"] and d.get("lvl", 0) > soft
                return f"set {soft}" if bright else "keep"
            if d.get("lux") != "dark" or not room or habit == "off":
                return "keep"
            return _switch_on(d, soft, "dim")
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
        pm = d.get("pm", "clean")
        if pm == "clean":
            return off if d.get("calm") else "keep"
        level = FAN_LEVEL[pm]
        if not on:
            return _switch_on(d, level, "speed")
        if "speed" in d["caps"] and d.get("lvl") != level:
            return f"set {level}"
        # Full power, a worn filter and still dirty air: a person has to act.
        return "ask" if d.get("filter") == "worn" and pm == "high" else "keep"
    if kind == "humidifier":
        if d.get("window") or not home or d.get("hum") == "wet":
            return off
        if d.get("water") == "empty":
            if on:
                return "off"
            return "ask" if d.get("hum") == "dry" else "keep"
        if not on and d.get("hum") == "dry":
            return _switch_on(d, 50, "hum")
        return "keep"
    if kind == "climate":
        if d.get("window") or (not home and not d.get("near")):
            return off
        return climate_label(d, on)
    if kind == "switch":
        if on and d.get("load") == "high" and (not home or d.get("sleep")):
            return "ask"
        if on and not home and d.get("long") and habit is None:
            return "ask"
        if habit == "off" and on:
            return "off"
        start = habit == "on" and not on and home and not d.get("sleep")
        return "on" if start else "keep"
    if kind == "cover":
        if on and time in ("day", "evening") and d.get("temp") == "hot":
            return "close"
        if on and time == "night" and habit == "off":
            return "close"
        return "open" if not on and habit == "on" and time == "morning" else "keep"
    # vacuum
    if on:
        busy = time == "night" or d.get("sleep") or d.get("call") or d.get("tv")
        low = d.get("batt") == "low"
        return "off" if low or d.get("guest") or (home and busy) else "keep"
    free = not home and not d.get("guest") and d.get("batt") != "low"
    start = habit == "on" and free and time == "day"
    return "on" if start else "keep"


def one(rng, act):
    kind = rng.choice(
        ["light"] * 6 + ["fan"] * 5 + ["humidifier"] * 3 + ["climate"] * 12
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
        d["pm"] = rng.choice(["clean", "some", "high"])
        if d["pm"] == "clean" and rng.random() < 0.5:
            d["calm"] = 1
    if kind == "humidifier":
        d["hum"] = rng.choice(["dry", "ok", "wet"])
    if kind == "cover":
        d["temp"] = rng.choice(["cold", "cool", "ok", "warm", "hot"])
    if kind == "climate":
        climate_fields(rng, d)
    if kind in ("humidifier", "climate") and rng.random() < 0.2:
        d["window"] = "open"
    level = {"light": "dim", "fan": "speed"}.get(kind)
    if level in caps and state == "on":
        d["lvl"] = rng.choice(act.LEVELS[level])
    if rng.random() < 0.08:
        d["hold"] = 1
    if rng.random() < 0.06:
        d["user"] = "never"
    if kind == "light" and level in caps and rng.random() < 0.2:
        d["pref"] = rng.choice(act.LEVELS[level])
    if rng.random() < (0.5 if kind == "media" else 0.3):
        d["habit"] = rng.choice(["on", "off"])
    if kind == "media":
        media_fields(rng, d)
    house_fields(rng, d)
    trouble_fields(rng, d)
    noise_fields(rng, d)
    return d


def house_fields(rng, d):
    """Add what is going on around the device."""
    kind = d["kind"]
    if rng.random() < 0.15:
        d["sleep"] = 1
    if not d["home"]:
        if rng.random() < 0.2:
            d["gone"] = "new"
        elif kind == "climate" and rng.random() < 0.4:
            d["near"] = 1
    if kind == "humidifier" and rng.random() < 0.25:
        d["water"] = "empty"
    if kind == "light" and rng.random() < 0.2:
        d["tv"] = 1


def climate_fields(rng, d):
    """Fill in the room, the weather and what the LG is set to."""
    d["in"] = rng.choice(ROOM)
    d["out"] = rng.choice(["frost", "freeze", "cold", "cool", "mild", "hot"])
    if d["out"] == "mild":
        d["diff"] = rng.choice(["colder", "warmer"])
    if d["state"] == "on":
        d["mode"] = rng.choice(["heat", "heat", "cool"])
        d["tset"] = rng.choice([22, 23, 24, 24, 24, 25])
        d["speed"] = rng.choice(["auto", "med", "high"])
        if d["mode"] == "heat" and rng.random() < 0.25:
            d["stuck"] = 1


def trouble_fields(rng, d):
    """Add pets, guests, long waits and things that do not answer."""
    kind = d["kind"]
    if rng.random() < 0.05:
        d["state"] = "unavailable"
        d.pop("lvl", None)
    if rng.random() < 0.04:
        d["failed"] = 1
    if d["state"] in ("on", "unavailable") and rng.random() < 0.2:
        d["long"] = 1
    if rng.random() < 0.07:
        d["guest"] = 1
    if kind == "light" and rng.random() < 0.08:
        d["pet"] = 1
    if kind == "vacuum":
        if rng.random() < 0.15:
            d["call"] = 1
        if rng.random() < 0.15:
            d["tv"] = 1


def noise_fields(rng, d):
    """Add what does not matter to this device, so the model learns to skip it."""
    kind = d["kind"]
    if kind == "vacuum" and rng.random() < 0.2:
        d["batt"] = "low"
    if kind == "switch" and rng.random() < 0.15:
        d["load"] = "high"
    if kind == "fan" and rng.random() < 0.15:
        d["filter"] = "worn"
    if rng.random() < 0.25:
        if kind in ("light", "fan", "switch", "media"):
            d.setdefault("window", "open")
        if kind in ("fan", "humidifier", "climate", "switch", "cover"):
            d.setdefault("tv", 1)
        if kind in ("fan", "switch", "media", "climate"):
            d.setdefault("lux", rng.choice(["dark", "dim", "bright"]))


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
