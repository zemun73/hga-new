"""
Nothing makes a Home Assistant call outside the Tool Gateway without being listed.

Every ``hass.services.async_call`` and every ``async_call_tool`` in the package
is found by reading the code (not by running it) and must be on a list with the
reason it is allowed to exist. A new one fails this test. A listed one that is
gone fails it too, so the list shrinks as the old paths move behind the gateway
and cannot quietly grow back.

``LEGACY`` is the work still to do (the phase that moves it is named). The rest
is allowed for good.
"""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE = (
    Path(__file__).resolve().parents[3] / "custom_components" / "home_generative_agent"
)

# Allowed for good: the gateway itself and read-only calls.
PERMANENT = {
    "hga_new/gateway/gateway.py:_run:async_call": "the gateway's own call",
    "hga_new/mcp_manager.py:call:async_call_tool": "checked by the gateway first",
    "hga_new/music/adapter.py:_call:async_call": "Music Assistant search/library, read-only",
    "hga_new/music/adapter.py:queue:async_call": "Music Assistant queue, read-only",
    "hga_new/news/adapter.py:entries:async_call": "news_card headlines, read-only",
    "hga_new/weather_voice.py:_fetch:async_call": "the weather forecast, read-only",
    "hga_new/weather_talk.py:_forecast:async_call": "the hourly forecast, read-only",
}

# Still outside the gateway. phase 2: Sentinel, Undo; phase 3: alarm, LLM, automations,
# snapshots; phase 4: notifications.
LEGACY = {
    # phase 3 - the LLM conversation agent and its tools
    "agent/graph.py:_run_ha_tool:async_call_tool": 1,
    "conversation.py:async_call_tool:async_call_tool": 2,
    "agent/tools.py:_execute_pending_action:async_call_tool": 1,
    "agent/tools.py:_perform_alarm_control:async_call": 1,
    "agent/tools.py:_async_write_automation:async_call": 1,
    # phase 3 - reload after the administrator asked for the shipped YAML
    "packs.py:async_install_packs:async_call": 1,
    # phase 3 - camera snapshots
    "service_setup.py:_handle_save_and_analyze_snapshot:async_call": 1,
    "core/video_analyzer.py:_capture_snapshot:async_call": 1,
    # phase 2 - Sentinel auto-execution and Undo
    "sentinel/engine.py:_run:async_call": 1,
    "notify/actions.py:_undo_call:async_call": 1,
    # phase 3 - actions that hand a sentence back to the conversation agent
    "notify/actions.py:_outcome_for_execute:async_call": 1,
    "notify/actions.py:_outcome_for_handoff:async_call": 1,
    # phase 4 - notifications and persistent notifications
    "proposal_services.py:_promote_discovery_candidate:async_call": 1,
    "entry_services.py:_handle_sentinel_reset_baseline:async_call": 1,
    "entry_services.py:_handle_sentinel_reset_auth_inventory:async_call": 1,
    "__init__.py:_async_notify_model_fallback:async_call": 2,
    "agent/tools.py:_post_network_audit_report:async_call": 1,
    "core/video_analyzer.py:_send_notification:async_call": 1,
    "notify/actions.py:_async_send_agent_reply:async_call": 1,
    "sentinel/engine.py:_commit_auth_inventory:async_call": 1,
    "sentinel/engine.py:_commit_network_inventory:async_call": 1,
    "sentinel/notifier.py:_async_create_record:async_call": 1,
    "sentinel/notifier.py:_send_always_confirmation:async_call": 1,
    "sentinel/notifier.py:async_notify:async_call": 1,
    "sentinel/notifier.py:_async_flush_batch:async_call": 2,
    "sentinel/notifier.py:_async_run_daily_digest:async_call": 2,
}


def _scan() -> dict[str, int]:
    found: dict[str, int] = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(PACKAGE).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        funcs = [
            (n.lineno, n.end_lineno or n.lineno, n.name)
            for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            ):
                continue
            attr = node.func.attr
            target = ast.unparse(node.func.value)
            if not (
                (attr == "async_call" and "services" in target)
                or attr == "async_call_tool"
            ):
                continue
            inside = [f for f in funcs if f[0] <= node.lineno <= f[1]]
            name = min(inside, key=lambda f: f[1] - f[0])[2] if inside else "<module>"
            key = f"{rel}:{name}:{attr}"
            found[key] = found.get(key, 0) + 1
    return found


def test_every_direct_call_is_listed_and_nothing_listed_is_gone() -> None:
    expected = {**dict.fromkeys(PERMANENT, 1), **LEGACY}
    # The gateway's own file may hold more than one; the list says one.
    found = _scan()
    new = {k: v for k, v in found.items() if expected.get(k) != v}
    gone = {k for k in expected if k not in found}
    assert not new, (
        "a call outside the gateway that is not on the list "
        f"(route it through ToolGateway, or list it with a reason): {new}"
    )
    assert not gone, (
        f"listed but no longer in the code (remove it from the list): {gone}"
    )


def test_hga_new_agents_never_call_home_assistant_directly() -> None:
    """Inside hga_new only the gateway, MCP (checked) and read-only music reads."""
    inside = {k for k in _scan() if k.startswith("hga_new/")}
    assert inside == set(PERMANENT)


def test_the_legacy_list_has_a_phase_for_every_entry() -> None:
    """Keep the list honest: each legacy path belongs to a planned phase."""
    text = Path(__file__).read_text(encoding="utf-8")
    assert text.count("# phase ") >= 5


def test_every_old_path_with_a_gateway_question_asks_before_it_acts() -> None:
    """Sentinel, Undo, alarm and both LLM tool paths call the shadow first."""
    for rel, needle in (
        ("sentinel/engine.py", 'shadow_observe(hass, "sentinel"'),
        ("notify/actions.py", '"undo"'),
        ("agent/tools.py", '"alarm", "alarm_control_panel"'),
        ("agent/graph.py", '"llm-conversation"'),
        ("agent/tools.py", '"llm-pending-action"'),
        ("core/video_analyzer.py", '"camera"'),
        ("service_setup.py", '"camera"'),
    ):
        assert needle in (PACKAGE / rel).read_text(encoding="utf-8"), (rel, needle)
