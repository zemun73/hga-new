"""HGA NEW FreeLLMAPI router and scene helpers (pure logic)."""

from __future__ import annotations

from types import SimpleNamespace

from custom_components.home_generative_agent.hga_new.config import (
    CONF_FREELLMAPI_KEY,
    CONF_FREELLMAPI_PLAN_MODEL,
    CONF_FREELLMAPI_URL,
    freellmapi_settings,
)
from custom_components.home_generative_agent.hga_new.model_router import TaskProfile
from custom_components.home_generative_agent.hga_new.model_router.defaults import (
    build_specs,
    freellmapi_specs,
)
from custom_components.home_generative_agent.hga_new.scenes import (
    asked_for_scene,
    build_goal,
    lamp_candidates,
    restore_calls,
    snapshot_lamps,
)


def test_settings_need_url_and_key() -> None:
    assert freellmapi_settings({}) is None
    assert freellmapi_settings({CONF_FREELLMAPI_URL: "http://x:3001/v1"}) is None
    got = freellmapi_settings(
        {CONF_FREELLMAPI_URL: "http://x:3001/v1/", CONF_FREELLMAPI_KEY: "k"}
    )
    assert got == ("http://x:3001/v1", "k", "auto")
    got = freellmapi_settings(
        {
            CONF_FREELLMAPI_URL: "http://x",
            CONF_FREELLMAPI_KEY: "k",
            CONF_FREELLMAPI_PLAN_MODEL: "auto:pametan",
        }
    )
    assert got is not None
    assert got[2] == "auto:pametan"
    assert (
        freellmapi_settings({CONF_FREELLMAPI_URL: "http://x", CONF_FREELLMAPI_KEY: "-"})
        is None
    )


def test_specs_split_quick_and_planning() -> None:
    specs = freellmapi_specs("auto:pametan")
    assert {s.provider for s in specs} == {"freellmapi"}
    plan = [s for s in specs if TaskProfile.PLAN in s.profiles]
    assert plan[0].model == "auto:pametan"
    assert plan[0].timeout_s > 60
    quick = [s for s in specs if TaskProfile.FAST in s.profiles]
    assert quick[0].model == "auto"
    assert len(freellmapi_specs("auto")) == 1


def test_opencode_last_when_freellmapi_counts_as_reserve() -> None:
    specs = build_specs(
        {"opencode"}, None, reserve_providers={"freellmapi"}, reserves_first=True
    )
    assert all(s.priority >= 100 for s in specs if s.provider == "opencode")
    free = freellmapi_specs("auto")
    assert all(s.priority < 100 for s in free)


def test_lamps_skip_indicators_and_other_domains() -> None:
    got = lamp_candidates(
        [
            "light.lampa1",
            "light.deerma_jsq2w_fd7c_indicator_light",
            "light.echo_show_5_2nd_gen_screen",
            "switch.x",
            "light.lampa1",
        ]
    )
    assert got == ["light.lampa1"]


def _state(state: str, **attrs: object) -> SimpleNamespace:
    return SimpleNamespace(state=state, attributes=attrs)


def test_snapshot_and_restore() -> None:
    snap = snapshot_lamps(
        {
            "light.a": _state("off"),
            "light.b": _state(
                "on", brightness=120, color_mode="color_temp", color_temp_kelvin=2700
            ),
            "light.c": _state("on", brightness=50, color_mode="hs", hs_color=[10, 20]),
            "light.d": _state("unavailable"),
            "light.e": None,
        }
    )
    assert "light.e" not in snap
    calls = {c.entity_ids[0]: c for c in restore_calls(snap)}
    assert set(calls) == {"light.a", "light.b", "light.c"}
    assert calls["light.a"].service == "turn_off"
    assert calls["light.b"].data == {"brightness": 120, "color_temp_kelvin": 2700}
    assert calls["light.c"].data == {"brightness": 50, "hs_color": [10, 20]}


def test_goal_language() -> None:
    assert build_goal("x", "en").startswith("Create")
    assert build_goal("x", "sr").startswith("Napravi")


def test_a_scene_only_when_the_sentence_asked_for_it() -> None:
    assert not asked_for_scene(("Kupane televizor.", 100.0), 104.0)
    assert not asked_for_scene(("upali televizor i zvučnik", 100.0), 104.0)
    assert asked_for_scene(("napravi scenu za večeru", 100.0), 104.0)
    assert asked_for_scene(("gledaćemo nešto strašno", 100.0), 104.0)
    assert asked_for_scene(("Kupane televizor.", 100.0), 400.0)  # long ago
    assert asked_for_scene(None, 5.0)  # a button, an automation
