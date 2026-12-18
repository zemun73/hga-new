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


def test_fallback_plan_follows_what_the_lamps_can_do() -> None:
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


def test_the_model_plan_is_checked_against_the_offered_lamps() -> None:
    from custom_components.home_generative_agent.hga_new.moodplan import (
        LampInfo,
        parse_plan,
    )

    lamps = [
        LampInfo("light.w1", "Kuhinja", "K1", "off", frozenset({"hs"})),
        LampInfo("light.l1", "Dnevna", "L1", "off", frozenset({"brightness"})),
        LampInfo("light.main", "Dnevna", "Glavno", "on", frozenset({"onoff"})),
    ]
    text = (
        '```json\n{"summary": "x", "lights": ['
        '{"entity_id": "light.w1", "on": true, "brightness_pct": 150, '
        '"color": [0, 100]},'
        '{"entity_id": "light.l1", "on": true, "color": [10, 10]},'
        '{"entity_id": "light.main", "on": false},'
        '{"entity_id": "light.evil", "on": true}], "music": "bozicne"}\n```'
    )
    plan = parse_plan(text, lamps)
    assert plan is not None
    by = {s.entity_id: s for s in plan.steps}
    assert by["light.w1"].data == {
        "brightness_pct": 100,
        "hs_color": [0.0, 100.0],
    }
    assert by["light.l1"].data == {}  # no colour for a lamp that has none
    assert by["light.main"].service == "turn_off"
    assert "light.evil" not in by
    assert plan.dropped == 1
    assert plan.music == "bozicne"
    assert parse_plan("nema pojma", lamps) is None
