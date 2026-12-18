"""Christmas mood: the plan comes from what each lamp can do, not from names."""

from __future__ import annotations

from custom_components.home_generative_agent.hga_new.christmas import (
    Lamp,
    asks_for_christmas,
    asks_to_end,
    build_plan,
)


def lamp(eid, area, name, modes, state="off"):
    return Lamp(eid, area, name, state, frozenset(modes))


def test_sentences() -> None:
    assert asks_for_christmas("napravi božićnu atmosferu")
    assert asks_for_christmas("hoću božićno raspoloženje")
    assert not asks_for_christmas("koliko je sati")
    assert not asks_for_christmas("šta je božićna atmosfera")
    assert asks_to_end("kraj božićne atmosfere")
    assert not asks_to_end("napravi božićnu atmosferu")


def test_plan_follows_what_the_lamps_can_do() -> None:
    lamps = [
        lamp("light.w1", "Kuhinja", "Kuhinja 1", {"hs", "color_temp"}),
        lamp("light.w2", "Kuhinja", "Kuhinja 2", {"hs", "color_temp"}),
        lamp("light.l1", "Dnevna soba", "Lampa1", {"brightness"}),
        lamp("light.slika", "Dnevna soba", "Svetlo slika", {"onoff"}),
        lamp("light.hodnik", "Hodnik", "Svetlo hodnik", {"onoff"}, state="on"),
        lamp("light.main", "Dnevna soba", "Glavno svetlo", {"onoff"}, state="on"),
        lamp(
            "light.gone", "Dnevna soba", "Lampa3", {"brightness"}, state="unavailable"
        ),
    ]
    steps = {s.entity_id: s for s in build_plan(lamps)}
    assert steps["light.w1"].data["hs_color"] == [0.0, 100.0]
    assert steps["light.w2"].data["hs_color"] == [120.0, 100.0]
    assert steps["light.l1"].data == {"brightness_pct": 35}
    assert steps["light.slika"].service == "turn_on"
    assert steps["light.main"].service == "turn_off"
    assert "light.hodnik" not in steps  # alone in its room: left as it is
    assert "light.gone" not in steps
