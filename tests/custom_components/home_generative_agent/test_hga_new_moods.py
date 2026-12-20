# ruff: noqa: S101
"""Moods: the plan comes from what each lamp can do, not from names."""

from __future__ import annotations

from types import SimpleNamespace

from custom_components.home_generative_agent.hga_new.habits import learned_habits
from custom_components.home_generative_agent.hga_new.moodplan import (
    LampInfo,
    build_messages,
    parse_plan,
)
from custom_components.home_generative_agent.hga_new.moods import (
    MODEL_TIMEOUT_S,
    MOODS,
    Lamp,
    Step,
    asks_for_mood,
    asks_for_scene,
    asks_for_unknown_mood,
    asks_to_end,
    build_plan,
    keep_kitchen_soft,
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


# --- the agent that dresses the house ------------------------------------------

from typing import Any  # noqa: E402

import pytest  # noqa: E402

from custom_components.home_generative_agent.hga_new.catalog import Item  # noqa: E402
from custom_components.home_generative_agent.hga_new.moods import (  # noqa: E402
    MoodAgent,
)

_XMAS = "napravi božićnu atmosferu"


def _state(state: str, **attrs: Any) -> SimpleNamespace:
    return SimpleNamespace(state=state, attributes=attrs, entity_id="x")


class _Hass:
    def __init__(self, states: dict[str, SimpleNamespace]) -> None:
        self.states = SimpleNamespace(
            get=states.get,
            async_all=lambda domain=None: [
                s
                for eid, s in states.items()
                if domain is None or eid.startswith(f"{domain}.")
            ],
        )


class _Catalog:
    def __init__(self, eids: list[str]) -> None:
        self._items = [
            Item(e, "light", e.split(".")[1], "Dnevna soba", (), ()) for e in eids
        ]

    def items(self, *, fresh: bool = False) -> list[Item]:
        return self._items


class _Gateway:
    def __init__(self, *, ok: bool = True) -> None:
        self.calls: list[Any] = []
        self._ok = ok

    async def async_execute(self, _agent: Any, call: Any) -> SimpleNamespace:
        self.calls.append(call)
        return SimpleNamespace(
            ok=self._ok, detail="", outcome=SimpleNamespace(value="denied")
        )


def _agent(
    *,
    ok: bool = True,
    tv: str | None = None,
    music: Any = None,
    kitchen: Any = None,
) -> tuple[MoodAgent, _Gateway]:
    states = {
        "light.w1": _state(
            "on", supported_color_modes=["hs"], brightness=255, hs_color=[10, 50]
        ),
        "light.w2": _state(
            "off", supported_color_modes=["hs", "color_temp"], brightness=None
        ),
        "light.l1": _state("on", supported_color_modes=["brightness"], brightness=128),
    }
    if tv is not None:
        states["media_player.tv"] = _state(tv, device_class="tv")
    gw = _Gateway(ok=ok)

    async def _music(_q: str) -> tuple[bool, str] | None:
        return (True, "svira") if music is None else music

    agent = MoodAgent(
        _Hass(states),  # type: ignore[arg-type]
        gw,  # type: ignore[arg-type]
        _Catalog(["light.w1", "light.w2", "light.l1"]),  # type: ignore[arg-type]
        _music,
        kitchen=kitchen,
    )
    return agent, gw


def test_wants_an_atmosphere_but_not_the_end_without_one() -> None:
    """The end of an atmosphere is ours only while one is active."""
    agent, _ = _agent()
    assert agent.wants(_XMAS)
    assert not agent.wants("kraj atmosfere")


def test_lamps_report_what_each_can_do() -> None:
    """The catalog's lights come with their colour modes and brightness."""
    agent, _ = _agent()
    lamps = {lamp_.entity_id: lamp_ for lamp_ in agent.lamps()}
    assert set(lamps) == {"light.w1", "light.w2", "light.l1"}
    assert lamps["light.w1"].modes == frozenset({"hs"})
    assert lamps["light.l1"].state == "on"


async def test_a_mood_without_an_ai_uses_the_table_and_plays_music() -> None:
    """With no model the standard version is done, with its music."""
    agent, gw = _agent()
    reply = await agent.run(_XMAS)
    assert reply.handled
    assert reply.ok
    assert "standardnu verziju" in reply.text
    assert "Muzika: svira" in reply.text
    assert {c.entity_ids[0] for c in gw.calls} >= {"light.w1", "light.w2"}


async def test_the_television_on_means_no_music() -> None:
    """Music is not started over a television that is on."""
    agent, _ = _agent(tv="on")
    reply = await agent.run(_XMAS)
    assert "Televizor je upaljen, muziku nisam puštao." in reply.text


async def test_music_that_is_not_available_is_said() -> None:
    """No music backend is reported, not hidden."""
    agent, _ = _agent()

    async def none(_q: str) -> None:
        return None

    agent._music = none  # type: ignore[method-assign]
    reply = await agent.run(_XMAS)
    assert "Muzika nije dostupna." in reply.text


async def test_music_that_fails_is_said() -> None:
    """A refused music request is reported with its reason."""
    agent, _ = _agent(music=(False, "nema veze"))
    reply = await agent.run(_XMAS)
    assert "Muzika nije krenula: nema veze" in reply.text


async def test_failed_lights_are_named() -> None:
    """When the Gateway refuses, nothing is claimed as done."""
    agent, _ = _agent(ok=False)
    reply = await agent.run(_XMAS)
    assert not reply.ok
    assert "Nije prošlo:" in reply.text


async def test_an_unknown_mood_without_an_ai_lists_the_known_ones() -> None:
    """No model and no table entry: the known moods are listed."""
    agent, _ = _agent()
    reply = await agent.run("napravi atmosferu za slavu")
    assert not reply.ok
    assert "Znam:" in reply.text


async def test_the_kitchen_rules_wait_while_the_mood_is_on() -> None:
    """The kitchen engine is held while the colours are set."""
    kitchen = SimpleNamespace(
        mark_command=lambda: None,
        hold_scene=lambda _s: None,
        release_scene=lambda: None,
    )
    held: list[float] = []
    kitchen.hold_scene = held.append  # type: ignore[assignment]
    agent, _ = _agent(kitchen=lambda: kitchen)
    await agent.run(_XMAS)
    assert len(held) == 1


async def test_the_end_gives_the_lamps_back_and_stops_the_music() -> None:
    """After "kraj atmosfere" every lamp is as it was and the music stops."""
    music: list[str] = []

    async def _music(q: str) -> tuple[bool, str]:
        music.append(q)
        return True, "svira"

    agent, gw = _agent()
    agent._music = _music  # type: ignore[method-assign]
    await agent.run(_XMAS)
    gw.calls.clear()
    assert agent.wants("kraj božićne atmosfere")
    reply = await agent.run("kraj božićne atmosfere")
    assert reply.ok
    assert reply.text == "Svetla su kao pre atmosfere. Muzika zaustavljena."
    services = {c.entity_ids[0]: c.service for c in gw.calls}
    assert services["light.w2"] == "turn_off"  # it was off before
    assert services["light.w1"] == "turn_on"
    assert music[-1] == "zaustavi muziku"


async def test_the_end_without_a_mood_says_so() -> None:
    """Nothing was on, so nothing is undone."""
    agent, gw = _agent()
    reply = await agent.run("kraj atmosfere")
    assert reply.text == "Nijedna atmosfera nije bila upaljena."
    assert gw.calls == []


@pytest.mark.parametrize("hass_states", [{}])
def test_no_catalog_lights_means_no_lamps(hass_states: dict[str, Any]) -> None:
    """A catalog light the state machine does not know is skipped."""
    agent, _ = _agent()
    agent._hass = _Hass(hass_states)  # type: ignore[assignment]
    assert agent.lamps() == []


async def test_the_kitchen_is_given_the_scene_the_mood_set_there() -> None:
    """The kitchen's own presence rules get what the mood put on its bulbs."""
    seen: list[dict[str, Any]] = []
    kitchen = SimpleNamespace(
        mark_command=lambda: None,
        hold_scene=lambda _s: None,
        release_scene=lambda: None,
        bulbs=("light.w1",),
        set_mood_scene=seen.append,
    )
    agent, _ = _agent(kitchen=lambda: kitchen)
    await agent.run(_XMAS)
    assert len(seen) == 1
    assert seen[0]["on"] is True
    assert "hs_color" in seen[0]["data"]


async def test_a_kitchen_the_mood_left_alone_keeps_its_own_look_as_the_scene() -> None:
    """With no step for the kitchen, its look at that moment is the scene."""
    seen: list[dict[str, Any]] = []
    kitchen = SimpleNamespace(
        mark_command=lambda: None,
        hold_scene=lambda _s: None,
        release_scene=lambda: None,
        bulbs=("light.l1",),
        set_mood_scene=seen.append,
    )
    agent, _ = _agent(kitchen=lambda: kitchen)
    agent._hass.states = SimpleNamespace(  # type: ignore[assignment]
        get={
            "light.l1": _state(
                "on",
                supported_color_modes=["brightness"],
                brightness=128,
                color_mode="brightness",
            )
        }.get,
        async_all=lambda _domain=None: [],
    )
    assert agent._scene_of("light.l1") == {
        "on": True,
        "data": {"brightness_pct": 50},
    }
    assert agent._scene_of("light.missing") is None
    assert seen == []


def test_only_kitchen_lamps_get_colours_the_rest_get_a_warm_white() -> None:
    """A colour lamp outside the kitchen is warm white, with or without a white tone."""
    relax = mood_of("opuštanje uz svetlo")
    lamps = [
        lamp("light.k1", "Kuhinja", "Kuhinja 1", {"hs", "color_temp"}),
        lamp("light.l3", "Dnevna soba", "Lampa3", {"xy", "color_temp"}),
        lamp("light.l4", "Dnevna soba", "Lampa4", {"hs"}),
    ]
    steps = {s.entity_id: s for s in build_plan(lamps, relax)}
    assert "hs_color" in steps["light.k1"].data
    assert steps["light.l3"].data == {
        "brightness_pct": relax.warm_pct,
        "color_temp_kelvin": relax.warm_kelvin,
    }
    assert steps["light.l4"].data == {
        "brightness_pct": relax.warm_pct,
        "hs_color": [30.0, 45.0],
    }


def test_the_model_gets_a_short_wait() -> None:
    """A slow model must not keep the house waiting for more than 15 seconds."""
    assert MODEL_TIMEOUT_S == 15.0


def test_any_scene_is_designed_by_the_ai() -> None:
    assert asks_for_scene("napravi mi horor scenu")
    assert asks_for_scene("hoću scenu kao u kafiću")
    assert asks_for_scene("postavi scenu za čitanje")
    assert not asks_for_scene("koliko scena ima")
    assert not asks_for_scene("pusti scenu film")
    assert not asks_for_scene("napravi scenu za gledanje televizora")
    assert not asks_for_scene("ugasi scenu")


def test_the_house_plan_goes_to_the_model_when_the_prompt_has_one() -> None:
    prompt = (
        "## 15. STIL\nkratko\n\n## PLAN KUĆE\nLampa 3 je iza garniture.\n"
        "Svetlo slika je akcenat.\n\n## 17. MUZIKA\nstrimer\n"
    )
    entry = SimpleNamespace(options={"prompt": prompt})
    hass = SimpleNamespace(
        config_entries=SimpleNamespace(async_entries=lambda _d: [entry])
    )
    agent = MoodAgent(hass, None, None, None)
    text = agent.layout()
    assert "Lampa 3 je iza garniture." in text
    assert "strimer" not in text
    assert "kratko" not in text
    msgs = build_messages("horor scena", [], 21, text)
    assert "raspored_prostora" in msgs[1]["content"]
    assert "raspored_prostora" not in build_messages("x", [], 21)[1]["content"]


def test_no_house_plan_means_no_layout() -> None:
    entry = SimpleNamespace(options={"prompt": "## 1. JEZIK\nsrpski"})
    hass = SimpleNamespace(
        config_entries=SimpleNamespace(async_entries=lambda _d: [entry])
    )
    assert MoodAgent(hass, None, None, None).layout() == ""


def test_a_scene_never_leaves_the_kitchen_bulbs_dark() -> None:
    k1 = lamp("light.k1", "Kuhinja", "Kuhinja 1", {"hs", "color_temp"}, "on")
    k2 = lamp("light.k2", "Kuhinja", "Kuhinja 2", {"hs", "color_temp"}, "off")
    main = lamp("light.kg", "Kuhinja", "Glavno svetlo kuhinja", {"brightness"}, "off")
    lamp3 = lamp("light.l3", "Dnevna soba", "lampa 3", {"brightness"}, "on")
    steps = [Step("light.k1", "turn_off", {}, "k1 ugašeno")]
    out = keep_kitchen_soft(steps, [k1, k2, main, lamp3])
    by = {s.entity_id: s for s in out}
    assert by["light.k1"].service == "turn_on"
    assert by["light.k1"].data["brightness_pct"] == 30
    assert by["light.k1"].data["color_temp_kelvin"] == 2700
    assert by["light.k2"].service == "turn_on"  # omitted: given the soft look
    assert "light.kg" not in by  # the main kitchen light stays out
    assert "light.l3" not in by
    planned = Step("light.k2", "turn_on", {"brightness_pct": 55}, "k2")
    out = keep_kitchen_soft([planned], [k1, k2])
    assert [s for s in out if s.entity_id == "light.k2"] == [planned]


def test_what_the_user_set_by_hand_goes_to_the_scene_designer() -> None:
    items = [
        SimpleNamespace(
            text="light.lampa1: korisnik je ručno podesio jačinu na 40% u 21:30 (night)",
            data={"ts": 20.0, "entity": "light.lampa1", "band": "night", "pct": 40},
        ),
        SimpleNamespace(
            text="light.lampa1: korisnik je ručno podesio jačinu na 90% u 09:00 (day)",
            data={"ts": 10.0, "entity": "light.lampa1", "band": "day", "pct": 90},
        ),
    ]
    kitchen = [
        SimpleNamespace(
            text="kuhinja",
            data={"ts": 30.0, "band": "night", "brightness": 18, "kelvin": 2700},
        )
    ]

    class Memory:
        def recall_quiet(self, *, tags, limit):  # noqa: ANN202
            return items if "light:brightness" in tags else kitchen

    lines = learned_habits(Memory())
    assert any("40%" in line for line in lines)
    assert any("kuhinja (night): ručno 18% / 2700 K" in line for line in lines)
    assert learned_habits(None) == []
    msgs = build_messages("scena", [], 21, "", lines)
    assert "navike_korisnika" in msgs[1]["content"]
    assert "navike_korisnika" not in build_messages("x", [], 21)[1]["content"]
