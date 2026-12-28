"""Device decisions of the small Nano model: format, limits and policy."""

import importlib.util
import random
from pathlib import Path

from custom_components.home_generative_agent.hga_new.nano import act

SPEC = importlib.util.spec_from_file_location(
    "act_data", Path(__file__).parents[3] / "scripts/nano_train/act_data.py"
)
assert SPEC
assert SPEC.loader
act_data = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(act_data)


def test_a_new_device_is_known_by_what_it_can_do() -> None:
    attrs = {"supported_color_modes": ["brightness"]}
    assert act.capabilities("light", attrs) == ("onoff", "dim")
    line = act.encode(
        {"kind": "light", "caps": ("onoff", "dim"), "state": "off", "lux": "dark",
         "pref": 30, "entity": "light.new_room"}
    )  # fmt: skip
    assert line == "act light caps=onoff,dim state=off lux=dark pref=30 ->"


def test_what_the_device_cannot_do_is_rejected() -> None:
    assert act.decode("on 50", "light", ("onoff",)) is None
    assert act.decode("on 55", "light", ("onoff", "dim")) is None
    assert act.decode("on", "lock", ("onoff",)) is None
    assert act.decode("cool 24", "climate", ("onoff", "heat")) is None
    assert act.decode("on 50", "light", ("onoff", "dim")) == ("on", 50)


def test_every_policy_answer_is_valid_for_its_device() -> None:
    rng = random.Random(5)  # noqa: S311
    for _ in range(20000):
        device = act_data.one(rng, act)
        answer = act_data.label(device)
        caps = tuple(device["caps"])
        assert act.decode(answer, device["kind"], caps) is not None, device
        if device.get("user") == "never" or device.get("hold"):
            assert answer in ("keep", "ask")


def test_a_plug_moves_only_when_the_habit_says_so() -> None:
    plug = {"kind": "switch", "caps": ("onoff",), "state": "on"}
    assert not act.allowed(plug, "off")
    assert act.allowed({**plug, "habit": "off"}, "off")
    assert not act.allowed({"kind": "light", "hold": 1}, "off")
    rng = random.Random(9)  # noqa: S311
    for _ in range(5000):
        device = act_data.one(rng, act)
        assert act.allowed(device, act_data.label(device).split()[0]), device
