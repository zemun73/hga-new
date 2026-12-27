#!/usr/bin/env python3
# ruff: noqa: T201, D103, PLR0911, PLR0912, S311, PLR2004 - a script
"""
Make the training and test examples for the small Nano model.

The answers come from ``label`` below. It is the policy the model will learn, so
read it and change it where it does not match your house. Safety events (smoke,
gas, water, CO) are never here: fixed rules handle them without any model.

    python3 scripts/nano_train/make_data.py      # writes train.jsonl, test.jsonl
"""

import importlib.util
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TINY = ROOT / "custom_components/home_generative_agent/hga_new/nano/tiny.py"
spec = importlib.util.spec_from_file_location("nano_tiny", TINY)
tiny = importlib.util.module_from_spec(spec)
sys.modules["nano_tiny"] = tiny
spec.loader.exec_module(tiny)

act_spec = importlib.util.spec_from_file_location("nano_act", TINY.with_name("act.py"))
act = importlib.util.module_from_spec(act_spec)
act_spec.loader.exec_module(act)
sys.path.insert(0, str(HERE))
import act_data  # noqa: E402

TASK = {
    "light": "lighting",
    "air": "air_quality",
    "climate": "climate",
    "humidity": "climate",
    "power": "energy",
}
LIMITS = {"air": 35, "climate": 26, "humidity": 65, "power": 4000, "appliance": -15}


def label(e):
    """Return the right answer for one event."""
    kind, topic = e["event"], e["topic"]
    times, user = e.get("times", 1), e.get("user")
    home, night = e.get("anyone_home", True), e.get("night", False)
    minutes = e.get("minutes", 0)
    level = tiny._level(e["value"], e["limit"]) if "limit" in e else None
    task = "task " + TASK.get(topic, "device_health")
    if e.get("conflict"):
        return "escalate"
    if user == "ignore":  # the user said this is normal here
        return "note" if level == "extreme" else "ignore"
    if topic == "security":
        if not home:
            return "escalate"
        if user == "important" or (night and kind == "unlocked"):
            return "note"
        return "ignore"
    if kind == "unavailable":
        if user == "important" and minutes >= 30:
            return "task device_health"
        if minutes >= 60:
            return "task device_health"
        return "note" if minutes >= 30 and times >= 3 else "ignore"
    if kind == "action_failed":
        return "task device_health" if times >= 3 or user == "important" else "note"
    if kind == "user_override":
        return "task habits" if times >= 3 else "note"
    if kind in ("above_limit", "below_limit"):
        if topic == "appliance":
            return "escalate" if minutes >= 60 else "note"
        if level == "extreme":
            return "escalate"
        if level == "slight" and times == 1 and user != "important":
            return "note"
        return task
    if kind == "left_on":
        if minutes < 60:
            return "ignore"
        if not home:
            return task
        if night and minutes >= 180:
            return "note"
        return "ignore"
    if not home and (e.get("by") == "unknown" or user == "important"):
        return "note"
    return "ignore"


def one(rng):
    kind = rng.choice(
        ["value_changed", "turned_on", "turned_off", "speed_changed", "unavailable",
         "action_failed", "user_override", "above_limit", "above_limit",
         "below_limit", "left_on", "unlocked", "opened", "motion"]
    )  # fmt: skip
    e = {"event": kind}
    if kind in ("unlocked", "opened", "motion"):
        e["topic"] = "security"
    elif kind == "above_limit":
        e["topic"] = rng.choice(["air", "climate", "humidity", "power", "appliance"])
    elif kind == "below_limit":
        e["topic"] = rng.choice(["climate", "humidity", "battery"])
    elif kind == "left_on":
        e["topic"] = rng.choice(["light", "power"])
    else:
        e["topic"] = rng.choice(
            ["light", "air", "climate", "power", "media", "network"]
        )
    if kind.endswith("_limit"):
        limit = LIMITS.get(e["topic"], 15)
        if kind == "below_limit":
            limit = {"climate": 17, "humidity": 30}.get(e["topic"], 15)
        sign = 1 if kind == "above_limit" else -1
        off = rng.choice([rng.uniform(0.01, 0.09), rng.uniform(0.11, 0.9),
                          rng.uniform(0.11, 0.9), rng.uniform(1.1, 6)])  # fmt: skip
        if kind == "below_limit":
            off = min(off, 0.9)
        e["limit"] = limit
        e["value"] = round(limit + sign * off * max(abs(limit), 1), 1)
    if kind in ("unavailable", "left_on") or e["topic"] == "appliance":
        e["minutes"] = rng.choice([2, 5, 10, 25, 35, 50, 70, 120, 240, 600])
    if rng.random() < 0.8:
        e["anyone_home"] = rng.random() < 0.55
    if rng.random() < 0.5:
        e["night"] = rng.random() < 0.4
    if kind in ("turned_on", "turned_off", "speed_changed") and rng.random() < 0.6:
        e["by"] = rng.choice(["automation", "user", "unknown"])
    if rng.random() < 0.04:
        e["conflict"] = True
    e["times"] = rng.choice([1, 1, 1, 2, 3, 5, 9])
    if rng.random() < 0.2:
        e["user"] = rng.choice(["ignore", "important"])
    return e


def rows(seed, count, skip):
    rng = random.Random(seed)
    out, seen = [], set()
    while len(out) < count:
        event = one(rng)
        line = tiny.encode(event)
        if line in skip:
            continue
        seen.add(line)
        out.append({"in": line, "out": label(event)})
    return out, seen


def main():
    # The test lines are picked first and kept out of the training set.
    test, held_out = rows(7, 400, set())
    train, _ = rows(1, 12000, held_out)
    # Rare answers are repeated, or the model would learn to skip them.
    rng = random.Random(2)
    for answer in tiny.ANSWERS:
        have = [r for r in train if r["out"] == answer]
        train += rng.choices(have, k=max(0, 900 - len(have)))
    # Device decisions, with their own unseen test lines.
    act_test = act_data.rows(random.Random(11), act, 1500, set())
    act_train = act_data.rows(
        random.Random(12), act, 120000, {r["in"] for r in act_test}
    )
    train += act_train
    # Rare TV answers are repeated for the same reason as the rare events above.
    for answer in ("off", "set 20", "pause", "play"):
        have = [
            r
            for r in act_train
            if r["out"] == answer and r["in"].startswith("act media ")
        ]
        train += rng.choices(have, k=max(0, 600 - len(have)))
    # And the rare answers of the newer house situations.
    for field, answer in (
        ("sleep=1", "on 10"), ("sleep=1", "set 10"), ("tv=1", "set 30"),
        ("water=empty", "ask"), ("near=1", "heat 24 high"), ("near=1", "cool 25 med"),
        ("near=1", "heat 24 auto"), ("out=cool", "heat 24 high"),
        ("out=cold", "heat 24 med"), ("out=frost", "heat 24 auto"),
        ("diff=colder", "heat 24 high"), ("diff=warmer", "cool 25 med"),
        ("stuck=1", "ask"), ("failed=1", "ask"), ("long=1", "ask"),
        ("guest=1", "off"), ("call=1", "off"),
        ("filter=worn", "ask"), ("load=high", "ask"), ("batt=low", "off"),
    ):  # fmt: skip
        have = [r for r in act_train if r["out"] == answer and f" {field} " in r["in"]]
        train += rng.choices(have, k=max(0, 700 - len(have))) if have else []
        print(f"{field} {answer}: {len(have)} unique examples")
    house = [{"in": act.encode(d), "out": w} for d, w in act_data.SCENARIO_HAND]
    (HERE / "house_hand.jsonl").write_text("".join(json.dumps(r) + "\n" for r in house))
    agree = sum(act_data.label(d) == want for d, want in act_data.SCENARIO_HAND)
    print(f"house_hand.jsonl {len(house)}, the policy agrees with {agree}")
    media = [{"in": act.encode(d), "out": want} for d, want in act_data.MEDIA_HAND]
    (HERE / "media_hand.jsonl").write_text("".join(json.dumps(r) + "\n" for r in media))
    agree = sum(act_data.label(d) == want for d, want in act_data.MEDIA_HAND)
    print(f"media_hand.jsonl {len(media)}, the policy agrees with {agree}")
    path = HERE / "act_test.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in act_test))
    print(path.name, len(act_test), "device examples in train:", len(act_train))
    for name, data in (("train", train), ("test", test)):
        path = HERE / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in data))
        counts = {a: sum(r["out"] == a for r in data) for a in tiny.ANSWERS}
        print(path.name, len(data), counts)
    # The 40 hand-written events, labelled by hand: an independent check.
    cases = json.loads((ROOT / "scripts/hga_nano_scenarios.json").read_text())
    hand = []
    for c in cases:
        event = dict(c["event"])
        if isinstance(event.get("conflict"), str):
            event["conflict"] = True
        want = c["action"] if c["task"] == "none" else f"task {c['task']}"
        hand.append({"in": tiny.encode(event), "out": want})
    (HERE / "hand.jsonl").write_text("".join(json.dumps(r) + "\n" for r in hand))
    agree = sum(
        label(dict(c["event"])) == h["out"] for c, h in zip(cases, hand, strict=True)
    )
    print(f"hand.jsonl {len(hand)}, the policy agrees with {agree}")


if __name__ == "__main__":
    main()
