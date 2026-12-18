"""Moods: the plan comes from what each lamp can do, not from names."""

from __future__ import annotations

from custom_components.home_generative_agent.hga_new.moods import (
    MOODS,
    Lamp,
    asks_for_mood,
    asks_for_unknown_mood,
    asks_to_end,
    build_plan,
    mood_of,
)


def lamp(eid, area, name, modes, state="off"):
    return Lamp(eid, area, name, state, frozenset(modes))


def test_sentences() -> None:
    assert asks_for_mood("napravi božićnu atmosferu")
    assert asks_for_mood("hoću romantično veče")
    assert asks_for_mood("napravi atmosferu za žurku")
    assert not asks_for_mood("koliko je sati")
    assert not asks_for_mood("šta je božićna atmosfera")
    assert asks_for_unknown_mood("napravi atmosferu za slavu")
    assert asks_to_end("kraj atmosfere")
    assert mood_of("opuštanje uz svetlo").key == "opustanje"


def test_plan_follows_what_the_lamps_can_do() -> None:
    xmas = mood_of("božićna atmosfera")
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
    steps = {s.entity_id: s for s in build_plan(lamps, xmas)}
    assert steps["light.w1"].data["hs_color"] == [0.0, 100.0]
    assert steps["light.w2"].data["hs_color"] == [120.0, 100.0]
    assert steps["light.l1"].data == {"brightness_pct": xmas.warm_pct}
    assert steps["light.slika"].service == "turn_on"
    assert steps["light.main"].service == "turn_off"
    assert "light.hodnik" not in steps  # alone in its room: left as it is
    assert "light.gone" not in steps
    party = {s.entity_id: s for s in build_plan(lamps, MOODS[2])}
    assert party["light.w1"].data["brightness_pct"] == MOODS[2].colour_pct
