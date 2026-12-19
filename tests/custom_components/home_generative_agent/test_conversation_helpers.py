# ruff: noqa: S101
"""Pure helpers that clean up model output and repair guessed entity ids."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yaml

from custom_components.home_generative_agent.core.conversation_helpers import (
    _convert_schema_json_to_yaml,
    _extract_json_block,
    _fix_automation_yaml_indentation,
    _fix_dashboard_entities,
    _fix_entity_ids_in_text,
    _is_dashboard_request,
    _load_json_payload,
    _maybe_fix_dashboard_entities,
    _normalize_automation_payload,
    _reorder_automation_payload,
    _resolve_entity_id,
    _strip_code_fence,
)


def _hass(*entity_ids: str) -> MagicMock:
    hass = MagicMock()
    states = {eid: SimpleNamespace(entity_id=eid) for eid in entity_ids}
    hass.states.get.side_effect = states.get
    hass.states.async_all.return_value = list(states.values())
    return hass


# --- code fences and JSON extraction -------------------------------------


def test_strip_code_fence_removes_fence() -> None:
    assert _strip_code_fence('```json\n{"a": 1}\n```') == '{"a": 1}'


def test_strip_code_fence_leaves_plain_text() -> None:
    assert _strip_code_fence("  hello  ") == "hello"


def test_strip_code_fence_without_closing_fence_is_unchanged() -> None:
    assert _strip_code_fence("```json\nabc") == "```json\nabc"


def test_strip_code_fence_too_short_is_unchanged() -> None:
    assert _strip_code_fence("```x") == "```x"


def test_extract_json_block_finds_object_in_prose() -> None:
    assert _extract_json_block('Here: {"a": [1, 2]} done') == '{"a": [1, 2]}'


def test_extract_json_block_skips_broken_start() -> None:
    assert _extract_json_block('[oops {"a": 1}') == '{"a": 1}'


def test_extract_json_block_none_when_absent() -> None:
    assert _extract_json_block("no json here") is None


def test_load_json_payload_empty() -> None:
    assert _load_json_payload("   ") == (None, None)


def test_load_json_payload_not_json_returns_text() -> None:
    assert _load_json_payload("plain") == (None, "plain")


def test_load_json_payload_valid() -> None:
    payload, raw = _load_json_payload('```json\n{"a": 1}\n```')
    assert payload == {"a": 1}
    assert raw == '{"a": 1}'


def test_load_json_payload_recovers_from_trailing_text() -> None:
    payload, raw = _load_json_payload('{"a": 1} and then some words')
    assert payload == {"a": 1}
    assert raw == '{"a": 1}'


def test_load_json_payload_unrecoverable() -> None:
    payload, raw = _load_json_payload("{broken")
    assert payload is None
    assert raw == "{broken"


# --- entity id resolution -------------------------------------------------


def test_resolve_keeps_non_entity_text() -> None:
    assert _resolve_entity_id("not an id", _hass("light.a")) == "not an id"


def test_resolve_keeps_existing_entity() -> None:
    assert _resolve_entity_id("light.kitchen", _hass("light.kitchen")) == (
        "light.kitchen"
    )


def test_resolve_unknown_domain_is_unchanged() -> None:
    assert _resolve_entity_id("fan.x", _hass("light.kitchen")) == "fan.x"


def test_resolve_fuzzy_match_same_domain() -> None:
    hass = _hass("light.kitchen_ceiling", "light.bedroom", "switch.kitchen_ceiling")
    assert _resolve_entity_id("light.kitchen", hass) == "light.kitchen_ceiling"


def test_resolve_never_crosses_domains() -> None:
    hass = _hass("switch.kitchen_ceiling")
    assert _resolve_entity_id("light.kitchen_ceiling", hass) == (
        "light.kitchen_ceiling"
    )


def test_resolve_allow_filter_hides_entities() -> None:
    hass = _hass("light.kitchen_ceiling")
    result = _resolve_entity_id("light.kitchen", hass, allow=lambda _eid: False)
    assert result == "light.kitchen"


def test_resolve_too_different_is_unchanged() -> None:
    hass = _hass("light.zzzzzz")
    assert _resolve_entity_id("light.kitchen", hass) == "light.kitchen"


def test_resolve_close_typo() -> None:
    hass = _hass("light.kitchen", "light.bedroom")
    assert _resolve_entity_id("light.kitchn", hass) == "light.kitchen"


def test_fix_entity_ids_in_text_replaces_tokens() -> None:
    hass = _hass("light.kitchen_ceiling")
    text = "Turn on light.kitchen please, not 3.5 or e.g. foo"
    fixed = _fix_entity_ids_in_text(text, hass)
    assert "light.kitchen_ceiling" in fixed
    assert "3.5" in fixed


# --- dashboards -------------------------------------------------------------


def test_is_dashboard_request() -> None:
    assert _is_dashboard_request("Make me a Dashboard")
    assert _is_dashboard_request("new lovelace view")
    assert not _is_dashboard_request("turn on the light")
    assert not _is_dashboard_request(None)
    assert not _is_dashboard_request("")


def test_fix_dashboard_entities_rewrites_nested_cards() -> None:
    hass = _hass("sensor.living_room_temperature")
    payload = {
        "views": [
            {
                "cards": [
                    {"entity": "sensor.living_temperature"},
                    {
                        "entities": [
                            "sensor.living_temperature",
                            {"entity": "sensor.living_temperature"},
                            42,
                        ]
                    },
                    {"cards": [{"entity": "sensor.living_temperature"}]},
                    "not a card",
                ]
            },
            "not a view",
        ]
    }
    assert _fix_dashboard_entities(payload, hass) is True
    cards = payload["views"][0]["cards"]
    assert cards[0]["entity"] == "sensor.living_room_temperature"
    assert cards[1]["entities"][0] == "sensor.living_room_temperature"
    assert cards[1]["entities"][1]["entity"] == "sensor.living_room_temperature"
    assert cards[2]["cards"][0]["entity"] == "sensor.living_room_temperature"


def test_fix_dashboard_entities_without_views() -> None:
    assert _fix_dashboard_entities({}, _hass()) is False
    assert _fix_dashboard_entities({"views": "x"}, _hass()) is False


def test_fix_dashboard_entities_no_change() -> None:
    hass = _hass("sensor.a")
    assert (
        _fix_dashboard_entities({"views": [{"cards": [{"entity": "sensor.a"}]}]}, hass)
        is False
    )


def test_maybe_fix_dashboard_entities_roundtrip() -> None:
    hass = _hass("sensor.living_room_temperature")
    content = json.dumps(
        {"views": [{"cards": [{"entity": "sensor.living_temperature"}]}]}
    )
    out = json.loads(_maybe_fix_dashboard_entities(content, hass))
    assert out["views"][0]["cards"][0]["entity"] == "sensor.living_room_temperature"


@pytest.mark.parametrize("content", ["plain text", "[1, 2]", '{"views": []}'])
def test_maybe_fix_dashboard_entities_passthrough(content: str) -> None:
    assert _maybe_fix_dashboard_entities(content, _hass()) == content


# --- automation payload shaping -------------------------------------------------


def test_reorder_automation_payload_puts_known_keys_first() -> None:
    out = _reorder_automation_payload(
        {"zzz": 1, "action": [], "alias": "a", "trigger": []}
    )
    assert list(out) == ["alias", "trigger", "action", "zzz"]


def test_normalize_nests_loose_trigger_and_action_fields() -> None:
    payload = {
        "action": {"action": "light.turn_on"},
        "trigger": {"platform": "state"},
        "entity_id": "binary_sensor.door",
        "to": "on",
        "target": {"entity_id": "light.hall"},
        "condition": {"condition": "sun"},
    }
    out = _normalize_automation_payload(payload)
    assert out["trigger"][0]["entity_id"] == "binary_sensor.door"
    assert out["trigger"][0]["to"] == "on"
    assert out["action"][0]["target"] == {"entity_id": "light.hall"}
    assert out["condition"] == [{"condition": "sun"}]
    assert "entity_id" not in out


def test_normalize_lifts_action_alias() -> None:
    out = _normalize_automation_payload({"action": [{"alias": "Hi", "action": "x"}]})
    assert out["alias"] == "Hi"
    assert "alias" not in out["action"][0]


def test_normalize_handles_lists_and_scalars() -> None:
    assert _normalize_automation_payload("text") == "text"
    assert _normalize_automation_payload([]) == []
    out = _normalize_automation_payload([{"action": {"action": "x"}}])
    assert out[0]["action"] == [{"action": "x"}]


# --- YAML conversion -----------------------------------------------------------------


def test_convert_disabled_is_passthrough() -> None:
    assert _convert_schema_json_to_yaml('{"a": 1}', enabled=False) == '{"a": 1}'


def test_convert_json_to_yaml_block() -> None:
    content = json.dumps(
        {
            "alias": "Door light",
            "trigger": [{"platform": "state", "entity_id": "binary_sensor.door"}],
            "action": [
                {"action": "light.turn_on", "target": {"entity_id": "light.hall"}}
            ],
        }
    )
    out = _convert_schema_json_to_yaml(content, enabled=True)
    assert out.startswith("```yaml\n")
    assert out.endswith("\n```")
    parsed = yaml.safe_load(out.removeprefix("```yaml\n").removesuffix("\n```"))
    assert parsed["alias"] == "Door light"
    assert parsed["trigger"][0]["platform"] == "state"


def test_convert_unwraps_yaml_field() -> None:
    content = json.dumps(
        {"yaml": "alias: X\\ntrigger:\\n  - platform: sun\\naction: []"}
    )
    out = _convert_schema_json_to_yaml(content, enabled=True)
    parsed = yaml.safe_load(out.removeprefix("```yaml\n").removesuffix("\n```"))
    assert parsed["alias"] == "X"
    assert parsed["trigger"] == [{"platform": "sun"}]


def test_convert_yaml_field_with_invalid_yaml_returns_raw() -> None:
    content = json.dumps({"yaml": "a: [unclosed"})
    out = _convert_schema_json_to_yaml(content, enabled=True)
    assert out == "```yaml\na: [unclosed\n```"


def test_convert_invalid_json_asks_for_valid_json() -> None:
    out = _convert_schema_json_to_yaml("{broken", enabled=True)
    assert (
        out == "Schema-first JSON parsing failed. Please respond with valid JSON only."
    )


def test_convert_prose_is_passthrough() -> None:
    assert _convert_schema_json_to_yaml("Just a sentence.", enabled=True) == (
        "Just a sentence."
    )


def test_convert_empty_after_fence_strip() -> None:
    assert _convert_schema_json_to_yaml("```\n\n```", enabled=True) == "```\n\n```"


def test_convert_existing_yaml_fence_gets_indentation_fixed() -> None:
    content = "```yaml\nalias: X\ntrigger:\n- platform: sun\n```"
    out = _convert_schema_json_to_yaml(content, enabled=True)
    assert "\n  - platform: sun" in out


def test_fix_indentation_noop_without_keys() -> None:
    assert _fix_automation_yaml_indentation("a: 1\nb: 2") == "a: 1\nb: 2"


def test_fix_indentation_indents_list_items_and_fields() -> None:
    text = (
        "trigger:\n- platform: state\nentity_id: x\naction:\n- action: y\nmode: single"
    )
    assert _fix_automation_yaml_indentation(text).splitlines() == [
        "trigger:",
        "  - platform: state",
        "    entity_id: x",
        "action:",
        "  - action: y",
        "mode: single",
    ]
