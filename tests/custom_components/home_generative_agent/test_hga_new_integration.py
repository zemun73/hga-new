# ruff: noqa: S105, ANN202, ARG001
"""
HGA NEW wired into Home Assistant: subentry flow, services, status sensor.

End to end inside a test Home Assistant: service call -> ICEMAN -> real HTTP
to a local fake OpenCode V2 server -> plan -> Tool Gateway -> HA service ->
verified state. The OpenCode server is simulated; Home Assistant is real.
"""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from homeassistant.config_entries import ConfigSubentryData
from homeassistant.core import Context, HomeAssistant, ServiceCall
from homeassistant.exceptions import HomeAssistantError
from homeassistant.util import dt as dt_util
from pytest_homeassistant.common import MockConfigEntry, async_mock_service

from custom_components.home_generative_agent.const import DOMAIN
from custom_components.home_generative_agent.flows.hga_new_subentry_flow import (
    HgaNewSubentryFlow,
)
from custom_components.home_generative_agent.hga_new.config import (
    CONF_FALLBACK_MODEL,
    CONF_MAX_ACTIONS_PER_HOUR,
    CONF_OPENCODE_PASSWORD,
    CONF_OPENCODE_URL,
    CONF_PRIMARY_MODEL,
    CONF_SKIP_CONNECTION_TEST,
    SUBENTRY_TYPE_HGA_NEW,
)
from custom_components.home_generative_agent.hga_new.runtime import (
    async_setup_hga_new,
    model_specs,
)
from custom_components.home_generative_agent.hga_new.sensor import (
    HgaNewHealthSensor,
    HgaNewShadowSensor,
    HgaNewStatusSensor,
)

PASSWORD = "a-lan-password-of-20"
SERVICES = (
    "hga_iceman_run",
    "hga_approve",
    "hga_reject",
    "hga_kill_switch",
    "hga_set_mode",
    "hga_status",
    "hga_opencode_models",
    "hga_environment",
    "hga_rules",
    "hga_memory",
    "hga_music",
    "hga_music_status",
    "hga_music_search",
    "hga_brain",
    "hga_mcp",
    "hga_tasks",
    "hga_health",
    "hga_shadow",
    "hga_logic",
)


def _plan(*actions: dict[str, Any]) -> str:
    return json.dumps(
        {
            "summary": "Gasim lampu 3.",
            "facts": ["lampa 3 je upaljena"],
            "assumptions": [],
            "actions": list(actions),
            "needs_user": None,
        }
    )


def fake_opencode(state: dict[str, Any]) -> web.Application:
    """Serve a local stand-in for the OpenCode V2 LAN API (documented routes)."""
    expected = "Basic " + base64.b64encode(f"opencode:{PASSWORD}".encode()).decode()

    @web.middleware
    async def auth(request: web.Request, handler):
        if request.headers.get("Authorization") != expected:
            return web.json_response({"error": "unauthorized"}, status=401)
        return await handler(request)

    async def info(_: web.Request) -> web.Response:
        return web.json_response({"ready": True})

    async def create(request: web.Request) -> web.Response:
        body = await request.json()
        state.setdefault("models", []).append(body["model"]["id"])
        state.setdefault("refs", []).append(body["model"])
        if body["model"]["id"] in state.get("busy", set()):
            return web.json_response({"error": {"message": "rate"}}, status=429)
        return web.json_response({"data": {"id": f"ses_{len(state['models'])}"}})

    async def prompt(request: web.Request) -> web.Response:
        state.setdefault("prompts", []).append((await request.json())["text"])
        return web.json_response({"data": {}})

    async def wait(_: web.Request) -> web.Response:
        return web.Response(status=204)

    async def models(_: web.Request) -> web.Response:
        return web.json_response(
            {
                "data": [
                    {
                        "id": "iceman-free",
                        "providerID": "opencode",
                        "name": "Iceman Free",
                        "status": "active",
                        "enabled": True,
                        "cost": {"input": 0, "output": 0},
                    },
                    {
                        "id": "kimi-k2",
                        "providerID": "opencode-go",
                        "name": "Kimi K2",
                        "status": "active",
                        "enabled": True,
                        "cost": {"input": 0.6, "output": 2.5},
                    },
                ]
            }
        )

    async def messages(_: web.Request) -> web.Response:
        return web.json_response(
            {
                "data": [
                    {
                        "id": "m",
                        "type": "assistant",
                        "content": [{"type": "text", "text": state["answer"]}],
                        "finish": "stop",
                    }
                ],
                "cursor": {"previous": None, "next": None},
            }
        )

    app = web.Application(middlewares=[auth])
    app.router.add_get("/api/info", info)
    app.router.add_post("/api/session", create)
    app.router.add_post("/api/session/{sid}/prompt", prompt)
    app.router.add_post("/api/experimental/session/{sid}/wait", wait)
    app.router.add_get("/api/session/{sid}/message", messages)
    app.router.add_get("/api/model", models)
    return app


@pytest.fixture
async def opencode(socket_enabled: None):
    state: dict[str, Any] = {
        "answer": _plan(
            {
                "domain": "light",
                "service": "turn_off",
                "entity_ids": ["light.lampa_3"],
                "data": {},
                "reason": "zahtev korisnika",
            }
        )
    }
    server = TestServer(fake_opencode(state), host="127.0.0.1")
    await server.start_server()
    state["url"] = str(server.make_url("")).rstrip("/")
    yield state
    await server.close()


@pytest.fixture
def lamp(hass: HomeAssistant) -> None:
    async def off(call: ServiceCall) -> None:
        for eid in call.data["entity_id"]:
            hass.states.async_set(eid, "off")

    hass.services.async_register("light", "turn_off", off)
    hass.states.async_set("light.lampa_3", "on", {"friendly_name": "lampa 3"})


def make_entry(hass: HomeAssistant, url: str, **extra: Any) -> MockConfigEntry:
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Home Generative Agent",
        subentries_data=[
            ConfigSubentryData(
                data={
                    CONF_OPENCODE_URL: url,
                    CONF_OPENCODE_PASSWORD: PASSWORD,
                    CONF_PRIMARY_MODEL: "iceman-free",
                    CONF_FALLBACK_MODEL: "big-pickle",
                    CONF_MAX_ACTIONS_PER_HOUR: 30,
                    **extra,
                },
                subentry_type=SUBENTRY_TYPE_HGA_NEW,
                title="HGA NEW",
                unique_id=None,
            )
        ],
    )
    entry.add_to_hass(hass)
    return entry


async def test_no_subentry_builds_nothing(hass: HomeAssistant) -> None:
    entry = MockConfigEntry(domain=DOMAIN)
    entry.add_to_hass(hass)
    assert await async_setup_hga_new(hass, entry) is None
    # The services exist (services.yaml lists them) but say it is not set up.
    with pytest.raises(HomeAssistantError, match="not set up"):
        await hass.services.async_call(
            DOMAIN, "hga_status", {}, blocking=True, return_response=True
        )


async def test_end_to_end_observe_then_execute(
    hass: HomeAssistant, opencode, lamp, hass_admin_user
) -> None:
    entry = make_entry(hass, opencode["url"])
    rt = await async_setup_hga_new(hass, entry)
    assert rt is not None
    admin = Context(user_id=hass_admin_user.id)

    # Observe mode (default): the plan is recorded, nothing is switched.
    res = await hass.services.async_call(
        DOMAIN,
        "hga_iceman_run",
        {"goal": "ugasi lampu 3", "entity_id": ["light.lampa_3"]},
        blocking=True,
        return_response=True,
    )
    assert res["status"] == "uspesno"
    assert res["model"] == "opencode/iceman-free"
    assert res["actions"][0]["outcome"] == "dry_run"
    assert hass.states.get("light.lampa_3").state == "on"
    # Only the task's entity went to the model.
    assert '"light.lampa_3"' in opencode["prompts"][0]

    # Execute mode needs an admin.
    with pytest.raises(HomeAssistantError):
        await hass.services.async_call(
            DOMAIN, "hga_set_mode", {"mode": "execute"}, blocking=True
        )
    await hass.services.async_call(
        DOMAIN, "hga_set_mode", {"mode": "execute"}, blocking=True, context=admin
    )
    res = await hass.services.async_call(
        DOMAIN,
        "hga_iceman_run",
        {"goal": "ugasi lampu 3", "entity_id": ["light.lampa_3"]},
        blocking=True,
        return_response=True,
    )
    assert res["actions"][0]["outcome"] == "verified"
    assert hass.states.get("light.lampa_3").state == "off"

    status = await hass.services.async_call(
        DOMAIN, "hga_status", {}, blocking=True, return_response=True
    )
    assert status["mode"] == "execute"
    assert status["last_task"]["status"] == "uspesno"
    assert PASSWORD not in json.dumps(status)
    assert status["quota"]["opencode/iceman-free"]["successes"] == 2


async def test_fallback_to_big_pickle_over_http(
    hass: HomeAssistant, opencode, lamp
) -> None:
    opencode["busy"] = {"iceman-free"}
    entry = make_entry(hass, opencode["url"])
    await async_setup_hga_new(hass, entry)
    res = await hass.services.async_call(
        DOMAIN,
        "hga_iceman_run",
        {"goal": "ugasi lampu 3", "entity_id": ["light.lampa_3"]},
        blocking=True,
        return_response=True,
    )
    assert res["model"] == "opencode/big-pickle"
    assert [a["outcome"] for a in res["attempts"]] == ["rate_limited", "ok"]


async def test_wrong_password_reports_failure(
    hass: HomeAssistant, opencode, lamp
) -> None:
    entry = make_entry(hass, opencode["url"])
    sub = next(iter(entry.subentries.values()))
    hass.config_entries.async_update_subentry(
        entry, sub, data={**sub.data, CONF_OPENCODE_PASSWORD: "x" * 20}
    )
    await async_setup_hga_new(hass, entry)
    res = await hass.services.async_call(
        DOMAIN,
        "hga_iceman_run",
        {"goal": "ugasi lampu 3", "entity_id": ["light.lampa_3"]},
        blocking=True,
        return_response=True,
    )
    assert res["status"] == "neuspesno"
    assert any(a["outcome"] == "auth" for a in res["attempts"])


async def test_kill_switch_and_mode_survive_restart(
    hass: HomeAssistant, opencode, lamp, hass_admin_user
) -> None:
    entry = make_entry(hass, opencode["url"])
    rt = await async_setup_hga_new(hass, entry)
    admin = Context(user_id=hass_admin_user.id)
    await hass.services.async_call(
        DOMAIN, "hga_set_mode", {"mode": "execute"}, blocking=True, context=admin
    )
    # Anyone may stop the agents.
    await hass.services.async_call(
        DOMAIN, "hga_kill_switch", {"on": True}, blocking=True
    )
    res = await hass.services.async_call(
        DOMAIN,
        "hga_iceman_run",
        {"goal": "ugasi lampu 3", "entity_id": ["light.lampa_3"]},
        blocking=True,
        return_response=True,
    )
    assert res["actions"][0]["outcome"] == "denied"
    assert hass.states.get("light.lampa_3").state == "on"

    # Only an admin may turn it off.
    with pytest.raises(HomeAssistantError):
        await hass.services.async_call(
            DOMAIN, "hga_kill_switch", {"on": False}, blocking=True
        )

    # "Restart": unload the services, build again from storage.
    for name in SERVICES:
        hass.services.async_remove(DOMAIN, name)
    rt2 = await async_setup_hga_new(hass, entry)
    assert rt2 is not rt
    assert rt2.gateway.killed is True
    assert rt2.gateway.execute_enabled is True


async def test_status_sensor(hass: HomeAssistant, opencode) -> None:
    entry = make_entry(hass, opencode["url"])
    rt = await async_setup_hga_new(hass, entry)
    sensor = HgaNewStatusSensor(rt, entry.entry_id)
    assert sensor.native_value == "observe"
    rt.gateway.set_kill_switch(True)
    assert sensor.native_value == "stopped"
    attrs = sensor.extra_state_attributes
    assert attrs["models"] == ["opencode/iceman-free", "opencode/big-pickle"]
    assert attrs["pending_approvals"] == 0
    assert PASSWORD not in json.dumps(attrs)


async def test_health_and_shadow_sensors(hass: HomeAssistant, opencode) -> None:
    entry = make_entry(hass, opencode["url"])
    rt = await async_setup_hga_new(hass, entry)
    health = HgaNewHealthSensor(rt, entry.entry_id)
    shadow = HgaNewShadowSensor(rt, entry.entry_id)
    assert health.native_value in {"ok", "degraded", "failing"}
    assert "components" in health.extra_state_attributes
    assert shadow.native_value == 0
    attrs = shadow.extra_state_attributes
    assert attrs["checked"] == 0
    assert attrs["modes"]["alarm"] == "shadow"
    assert PASSWORD not in json.dumps(attrs)


def test_model_specs_from_subentry() -> None:
    specs = model_specs(
        {CONF_PRIMARY_MODEL: "big-pickle", CONF_FALLBACK_MODEL: "iceman-free"}
    )
    assert [(s.key, s.priority) for s in sorted(specs, key=lambda s: s.priority)] == [
        ("opencode/big-pickle", 0),
        ("opencode/iceman-free", 1),
    ]
    specs = model_specs({CONF_PRIMARY_MODEL: "new-free-model", CONF_FALLBACK_MODEL: ""})
    assert [s.key for s in specs] == ["opencode/new-free-model"]
    assert specs[0].supports_tools is False


# --------------------------------------------------------------------------
# Subentry flow
# --------------------------------------------------------------------------


class _Sub:
    def __init__(self, data: dict[str, Any]) -> None:
        self.data = data
        self.subentry_type = SUBENTRY_TYPE_HGA_NEW
        self.subentry_id = "sub1"


class _Entry:
    def __init__(self, subs: list[_Sub]) -> None:
        self.entry_id = "e1"
        self.subentries = {s.subentry_id: s for s in subs}


def make_flow(
    hass: HomeAssistant, entry: _Entry, *, source: str = "user"
) -> HgaNewSubentryFlow:
    flow = HgaNewSubentryFlow()
    flow.hass = hass
    flow._get_entry = lambda: entry  # type: ignore[method-assign]
    flow.context = {"source": source}
    flow._schedule_reload = lambda: None  # type: ignore[method-assign]
    flow.async_show_form = lambda **kw: {"type": "form", **kw}  # type: ignore[method-assign]
    flow.async_create_entry = lambda **kw: {"type": "create_entry", **kw}  # type: ignore[method-assign]
    flow.async_abort = lambda **kw: {"type": "abort", **kw}  # type: ignore[method-assign]
    flow.async_update_and_abort = lambda *_a, **kw: {"type": "update", **kw}  # type: ignore[method-assign]
    return flow


def _input(url: str, password: str = PASSWORD, **kw: Any) -> dict[str, Any]:
    return {
        CONF_OPENCODE_URL: url + "/",
        CONF_OPENCODE_PASSWORD: password,
        CONF_PRIMARY_MODEL: "iceman-free",
        CONF_FALLBACK_MODEL: "big-pickle",
        CONF_MAX_ACTIONS_PER_HOUR: 30.0,
        **kw,
    }


async def test_flow_creates_after_successful_connection(hass, opencode) -> None:
    flow = make_flow(hass, _Entry([]))
    form = await flow.async_step_user()
    assert form["type"] == "form"
    res = await flow.async_step_user(_input(opencode["url"]))
    assert res["type"] == "create_entry"
    assert res["data"][CONF_OPENCODE_URL] == opencode["url"]
    assert res["data"][CONF_MAX_ACTIONS_PER_HOUR] == 30
    assert CONF_SKIP_CONNECTION_TEST not in res["data"]


async def test_flow_reports_wrong_password(hass, opencode) -> None:
    flow = make_flow(hass, _Entry([]))
    res = await flow.async_step_user(_input(opencode["url"], "y" * 20))
    assert res["errors"] == {"base": "invalid_auth"}
    # The typed password is never shown back in the form.
    assert "y" * 20 not in str(res)


async def test_flow_reports_unreachable_and_can_skip(hass, socket_enabled) -> None:
    flow = make_flow(hass, _Entry([]))
    res = await flow.async_step_user(_input("http://127.0.0.1:9"))
    assert res["errors"] == {"base": "cannot_connect"}
    res = await flow.async_step_user(
        _input("http://127.0.0.1:9", **{CONF_SKIP_CONNECTION_TEST: True})
    )
    assert res["type"] == "create_entry"


async def test_flow_validates_fields(hass) -> None:
    flow = make_flow(hass, _Entry([]))
    res = await flow.async_step_user(_input("ftp://x"))
    assert res["errors"] == {CONF_OPENCODE_URL: "invalid_url"}
    res = await flow.async_step_user(_input("http://x", "short"))
    assert res["errors"] == {CONF_OPENCODE_PASSWORD: "password_too_short"}


async def test_flow_single_instance_and_reconfigure_keeps_password(
    hass, opencode
) -> None:
    sub = _Sub({CONF_OPENCODE_URL: opencode["url"], CONF_OPENCODE_PASSWORD: PASSWORD})
    entry = _Entry([sub])
    res = await make_flow(hass, entry).async_step_user()
    assert res == {"type": "abort", "reason": "already_configured"}

    flow = make_flow(hass, entry, source="reconfigure")
    flow._get_reconfigure_subentry = lambda: sub  # type: ignore[method-assign]
    res = await flow.async_step_reconfigure(
        _input(opencode["url"], "", **{CONF_MAX_ACTIONS_PER_HOUR: 12})
    )
    assert res["type"] == "update"
    assert res["data"][CONF_OPENCODE_PASSWORD] == PASSWORD
    assert res["data"][CONF_MAX_ACTIONS_PER_HOUR] == 12


async def test_paid_model_and_model_list(hass: HomeAssistant, opencode, lamp) -> None:
    entry = make_entry(
        hass,
        opencode["url"],
        **{CONF_PRIMARY_MODEL: "opencode-go/kimi-k2", CONF_FALLBACK_MODEL: ""},
    )
    await async_setup_hga_new(hass, entry)
    listed = await hass.services.async_call(
        DOMAIN, "hga_opencode_models", {}, blocking=True, return_response=True
    )
    by_model = {m["model"]: m for m in listed["models"]}
    assert by_model["opencode/iceman-free"]["free"] is True
    assert by_model["opencode-go/kimi-k2"]["free"] is False

    res = await hass.services.async_call(
        DOMAIN,
        "hga_iceman_run",
        {"goal": "ugasi lampu 3", "entity_id": ["light.lampa_3"]},
        blocking=True,
        return_response=True,
    )
    assert res["status"] == "uspesno"
    assert res["model"] == "opencode/opencode-go/kimi-k2"
    assert opencode["refs"][-1] == {"id": "kimi-k2", "providerID": "opencode-go"}


async def test_environment_service_and_sensor(hass: HomeAssistant, opencode) -> None:
    hass.states.async_set("sensor.pm25", "167")
    hass.states.async_set(
        "fan.air_purifier", "on", {"percentage": 100, "preset_mode": "Manual"}
    )
    hass.states.async_set("input_boolean.owner", "off")
    entry = make_entry(
        hass,
        opencode["url"],
        env_pm25="sensor.pm25",
        env_purifier="fan.air_purifier",
        env_purifier_owner="input_boolean.owner",
    )
    rt = await async_setup_hga_new(hass, entry)
    assert rt.environment is not None
    noon = dt_util.now().replace(hour=12).timestamp()  # outside the night cap
    rt.environment._wall = lambda: noon
    d = await hass.services.async_call(
        DOMAIN, "hga_environment", {}, blocking=True, return_response=True
    )
    assert d["pm25"] == 167
    assert d["air"] == "hazardous"
    assert d["control"] == "recommend"
    status = await hass.services.async_call(
        DOMAIN, "hga_status", {}, blocking=True, return_response=True
    )
    assert status["environment"]["purifier_target"] == 75
    assert status["planning"]["samples"].get("pm25") == 1  # sampled on the round
    rt.environment.async_stop()


async def test_rules_service_shows_changes_and_remembers(
    hass: HomeAssistant, opencode, hass_admin_user
) -> None:
    hass.states.async_set("sensor.pm25", "30")
    hass.states.async_set("fan.air_purifier", "on", {"percentage": 50})
    entry = make_entry(
        hass, opencode["url"], env_pm25="sensor.pm25", env_purifier="fan.air_purifier"
    )
    rt = await async_setup_hga_new(hass, entry)
    assert rt.environment is not None
    rt.environment.async_stop()
    got = await hass.services.async_call(
        DOMAIN, "hga_rules", {}, blocking=True, return_response=True
    )
    assert got["rules"]["humidity_off_at"] == 45
    assert got["changed_by_user"] == []
    # Changing needs an admin.
    with pytest.raises(HomeAssistantError):
        await hass.services.async_call(
            DOMAIN, "hga_rules", {"set": {"heat_setpoint": 23}}, blocking=True
        )
    admin = Context(user_id=hass_admin_user.id)
    with pytest.raises(HomeAssistantError, match="unknown rule"):
        await hass.services.async_call(
            DOMAIN, "hga_rules", {"set": {"nope": 1}}, blocking=True, context=admin
        )
    got = await hass.services.async_call(
        DOMAIN,
        "hga_rules",
        {"set": {"heat_setpoint": 23}},
        blocking=True,
        context=admin,
        return_response=True,
    )
    assert got["rules"]["heat_setpoint"] == 23
    assert rt.environment.policy.heat_setpoint == 23
    assert (await rt.store.async_load())["rules"] == {"heat_setpoint": 23}
    got = await hass.services.async_call(
        DOMAIN,
        "hga_rules",
        {"reset": True},
        blocking=True,
        context=admin,
        return_response=True,
    )
    assert got["rules"]["heat_setpoint"] == 24
    assert got["changed_by_user"] == []


async def test_environment_service_without_entities(
    hass: HomeAssistant, opencode
) -> None:
    entry = make_entry(hass, opencode["url"])
    await async_setup_hga_new(hass, entry)
    with pytest.raises(HomeAssistantError, match="No air-quality"):
        await hass.services.async_call(
            DOMAIN, "hga_environment", {}, blocking=True, return_response=True
        )


async def test_memory_keeps_rules_and_obeys_admin(
    hass: HomeAssistant, opencode, hass_admin_user
) -> None:
    hass.states.async_set("sensor.pm25", "30")
    hass.states.async_set("fan.air_purifier", "on", {"percentage": 50})
    entry = make_entry(
        hass, opencode["url"], env_pm25="sensor.pm25", env_purifier="fan.air_purifier"
    )
    rt = await async_setup_hga_new(hass, entry)
    assert rt.environment is not None
    rt.environment.async_stop()
    got = await hass.services.async_call(
        DOMAIN,
        "hga_memory",
        {"action": "recall", "query": "ovlaživač humidifier", "kind": "semantic"},
        blocking=True,
        return_response=True,
    )
    assert got["items"]
    assert got["items"][0]["source"].startswith("automatizacije korisnika")
    # purifier, humidifier, climate, alert rules + sensor->purifier relation
    assert got["counts"]["semantic"] == 5
    with pytest.raises(HomeAssistantError):
        await hass.services.async_call(
            DOMAIN,
            "hga_memory",
            {"action": "remember", "text": "x"},
            blocking=True,
        )
    admin = Context(user_id=hass_admin_user.id)
    got = await hass.services.async_call(
        DOMAIN,
        "hga_memory",
        {"action": "remember", "kind": "preference", "text": "Ne pali klimu pre 7h"},
        blocking=True,
        context=admin,
        return_response=True,
    )
    mid = got["item"]["id"]
    assert got["item"]["source"].startswith("korisnik")
    await hass.services.async_call(
        DOMAIN,
        "hga_memory",
        {"action": "forget", "id": mid},
        blocking=True,
        context=admin,
    )
    assert rt.memory.get(mid) is None
    # A changed rule is remembered, with who changed it.
    await hass.services.async_call(
        DOMAIN,
        "hga_rules",
        {"set": {"humidity_off_at": 47}},
        blocking=True,
        context=admin,
    )
    prefs = rt.memory.recall("pravila", kind="preference")
    assert prefs
    sem = rt.memory.recall("humidifier", tags=["rules", "humidifier"])
    assert "47" in sem[0].text
    assert sem[0].source.startswith("korisnik")


async def test_music_services_answer_even_without_music_assistant(
    hass: HomeAssistant, opencode
) -> None:
    """With no Music Assistant, the music services say so; nothing is invented."""
    entry = make_entry(hass, opencode["url"])
    rt = await async_setup_hga_new(hass, entry)
    assert rt is not None
    assert rt.music is not None
    status = await hass.services.async_call(
        DOMAIN, "hga_music_status", {}, blocking=True, return_response=True
    )
    assert status["players"] == []
    assert status["counters"]["requests"] == 0
    got = await hass.services.async_call(
        DOMAIN,
        "hga_music",
        {"text": "pusti Dire Straits"},
        blocking=True,
        return_response=True,
    )
    assert got["ok"] is False
    assert got["action"] == "play"
    with pytest.raises(HomeAssistantError):
        await hass.services.async_call(
            DOMAIN,
            "hga_music_search",
            {"query": "Azra"},
            blocking=True,
            return_response=True,
        )
    assert rt.status()["music"]["counters"]["requests"] == 1


async def test_brain_service_routes_and_lists_agents(
    hass: HomeAssistant, opencode, hass_admin_user
) -> None:
    hass.states.async_set("sensor.pm25", "30")
    hass.states.async_set("fan.air_purifier", "on", {"percentage": 50})
    entry = make_entry(
        hass, opencode["url"], env_pm25="sensor.pm25", env_purifier="fan.air_purifier"
    )
    rt = await async_setup_hga_new(hass, entry)
    assert rt is not None
    assert rt.environment is not None
    rt.environment.async_stop()
    got = await hass.services.async_call(
        DOMAIN,
        "hga_brain",
        {"text": "ugasi svetlo"},
        blocking=True,
        return_response=True,
    )
    assert got["handled"] is False
    assert [a["name"] for a in got["agents"]] == [
        "smalltalk",
        "night-rule",
        "why",
        "night",
        "warmth",
        "moods",
        "tv_scene",
        "tv_app",
        "music",
        "air_why",
        "weather",
        "environment",
        "light_command",
        "arrival",
        "catalog_command",
        "tv",
        "overview",
        "spots",
        "lights",
        "situation",
        "news",
        "intent",
    ]
    got = await hass.services.async_call(
        DOMAIN,
        "hga_brain",
        {"text": "pusti Dire Straits"},
        blocking=True,
        return_response=True,
    )
    assert got["agent"] == "music"
    mcp = await hass.services.async_call(
        DOMAIN, "hga_mcp", {"action": "list"}, blocking=True, return_response=True
    )
    assert mcp["servers"] == []
    assert mcp["allowed"] == []
    with pytest.raises(HomeAssistantError):
        await hass.services.async_call(
            DOMAIN,
            "hga_mcp",
            {"action": "allow", "server": "mcp-x", "tool": "t"},
            blocking=True,
            return_response=True,
        )
    assert rt.status()["orchestrator"]["routes"]["music"] == 1


async def test_tasks_service_queues_runs_and_reports(
    hass: HomeAssistant, opencode, hass_admin_user
) -> None:
    entry = make_entry(hass, opencode["url"])
    rt = await async_setup_hga_new(hass, entry)
    assert rt is not None
    assert rt.tasks is not None
    admin = Context(user_id=hass_admin_user.id)
    try:
        health = await hass.services.async_call(
            DOMAIN,
            "hga_tasks",
            {"action": "health"},
            blocking=True,
            return_response=True,
        )
        assert health["status"] == "ok"
        assert health["workers_alive"] == 2
        with pytest.raises(HomeAssistantError):
            await hass.services.async_call(
                DOMAIN,
                "hga_tasks",
                {"action": "add", "kind": "brain", "payload": {"text": "x"}},
                blocking=True,
                return_response=True,
            )
        added = await hass.services.async_call(
            DOMAIN,
            "hga_tasks",
            {"action": "add", "kind": "brain", "payload": {"text": "ugasi svetlo"}},
            blocking=True,
            context=admin,
            return_response=True,
        )
        assert await rt.tasks.wait_idle()
        got = await hass.services.async_call(
            DOMAIN,
            "hga_tasks",
            {"action": "get", "id": added["task"]["id"]},
            blocking=True,
            return_response=True,
        )
        assert got["task"]["state"] == "succeeded"
        assert got["task"]["result"]["handled"] is False
        with pytest.raises(HomeAssistantError):
            await hass.services.async_call(
                DOMAIN,
                "hga_tasks",
                {"action": "add", "kind": "nope"},
                blocking=True,
                context=admin,
                return_response=True,
            )
        metrics = await hass.services.async_call(
            DOMAIN,
            "hga_tasks",
            {"action": "metrics"},
            blocking=True,
            return_response=True,
        )
        assert metrics["totals"]["succeeded"] == 1
        assert rt.status()["tasks"]["health"]["status"] == "ok"
    finally:
        await rt.tasks.stop()


async def test_health_service_reports_checks_and_repairs(
    hass: HomeAssistant, opencode, hass_admin_user
) -> None:
    entry = make_entry(hass, opencode["url"])
    rt = await async_setup_hga_new(hass, entry)
    assert rt is not None
    assert rt.health is not None
    admin = Context(user_id=hass_admin_user.id)
    try:
        rep = await hass.services.async_call(
            DOMAIN,
            "hga_health",
            {"action": "check"},
            blocking=True,
            return_response=True,
        )
        assert rep["status"] == "ok"
        assert {"home_assistant", "memory", "models", "task_engine"} <= set(
            rep["components"]
        )
        assert rt.tasks.schedules["health"].every_s == 60
        assert rt.status()["health"]["status"] == "ok"
        with pytest.raises(HomeAssistantError):
            await hass.services.async_call(
                DOMAIN,
                "hga_health",
                {"action": "recover", "component": "models"},
                blocking=True,
                return_response=True,
            )
        out = await hass.services.async_call(
            DOMAIN,
            "hga_health",
            {"action": "recover", "component": "models"},
            blocking=True,
            context=admin,
            return_response=True,
        )
        assert out["repaired"] is False
        with pytest.raises(HomeAssistantError):
            await hass.services.async_call(
                DOMAIN,
                "hga_health",
                {"action": "recover", "component": "zzz"},
                blocking=True,
                context=admin,
                return_response=True,
            )
        # kill a worker: the supervisor repairs the engine on its own
        worker = next(iter(rt.tasks._worker_tasks.values()))
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)
        rep = await hass.services.async_call(
            DOMAIN,
            "hga_health",
            {"action": "check"},
            blocking=True,
            return_response=True,
        )
        assert rep["components"]["task_engine"]["repairs"] == 1
        hist = await hass.services.async_call(
            DOMAIN,
            "hga_health",
            {"action": "history"},
            blocking=True,
            return_response=True,
        )
        assert any(h["event"] == "repair_ok" for h in hist["history"])
    finally:
        await rt.tasks.stop()


async def test_grace_mode_is_admin_only_and_survives_a_restart(
    hass: HomeAssistant, opencode, hass_admin_user
) -> None:
    entry = make_entry(hass, opencode["url"])
    rt = await async_setup_hga_new(hass, entry)
    assert rt is not None
    assert rt.health is not None
    admin = Context(user_id=hass_admin_user.id)
    try:
        rep = await hass.services.async_call(
            DOMAIN,
            "hga_health",
            {"action": "status"},
            blocking=True,
            return_response=True,
        )
        assert rep["grace"]["mode"] == "shadow"  # nothing changes by default
        assert rep["grace"]["readiness"]["phase"] in {"starting", "steady"}
        with pytest.raises(HomeAssistantError):
            await hass.services.async_call(
                DOMAIN,
                "hga_health",
                {"action": "grace", "mode": "enforce"},
                blocking=True,
                return_response=True,
            )
        out = await hass.services.async_call(
            DOMAIN,
            "hga_health",
            {"action": "grace", "mode": "enforce"},
            blocking=True,
            context=admin,
            return_response=True,
        )
        assert out == {"grace_mode": "enforce"}
        assert rt.health.grace_mode == "enforce"
        saved = await rt.store.async_load()
        assert saved["grace_mode"] == "enforce"
    finally:
        await rt.tasks.stop()


async def test_logic_engine_runs_in_shadow_with_no_rules_and_no_actions(
    hass: HomeAssistant, opencode, hass_admin_user
) -> None:
    """The Logic Engine is part of the one brain, shadow only, nothing built in."""
    entry = make_entry(hass, opencode["url"])
    rt = await async_setup_hga_new(hass, entry)
    assert rt is not None
    assert rt.logic is not None
    admin = Context(user_id=hass_admin_user.id)
    try:
        st = rt.status()["logic"]
        assert st["mode"] == "shadow"
        assert st["rules"] == []  # no production rule ships enabled
        assert st["metrics"]["llm_calls"] == 0
        rep = await hass.services.async_call(
            DOMAIN,
            "hga_logic",
            {"action": "status"},
            blocking=True,
            return_response=True,
        )
        assert rep["mode"] == "shadow"
        ctx = await hass.services.async_call(
            DOMAIN,
            "hga_logic",
            {"action": "context", "entity_id": "light.nothing"},
            blocking=True,
            return_response=True,
        )
        assert ctx["automations"] == []
        # enforce cannot be switched on from outside, even by an admin
        with pytest.raises(HomeAssistantError):
            await hass.services.async_call(
                DOMAIN,
                "hga_logic",
                {"action": "mode", "mode": "shadow"},
                blocking=True,
                return_response=True,
            )  # not an admin call
        out = await hass.services.async_call(
            DOMAIN,
            "hga_logic",
            {"action": "mode", "mode": "off"},
            blocking=True,
            return_response=True,
            context=admin,
        )
        assert out["mode"] == "off"
    finally:
        await rt.tasks.stop()


async def test_lg_climate_shadow_starts_only_with_the_ac_and_sends_nothing(
    hass: HomeAssistant, opencode
) -> None:
    """The LG regulation runs in shadow, seeds memory and never calls a service."""
    sent: list[str] = []

    async def record(call) -> None:
        sent.append(call.service)

    for svc in ("set_hvac_mode", "set_temperature", "set_fan_mode"):
        hass.services.async_register("climate", svc, record)
    hass.states.async_set("sensor.smart_ir_with_t_h_sensor_temperature", "21")
    hass.states.async_set("sensor.t_h_sensor_temperature", "5")
    hass.states.async_set(
        "climate.daljinac_lg", "off", {"assumed_state": True, "fan_mode": "auto"}
    )
    entry = make_entry(hass, opencode["url"])
    rt = await async_setup_hga_new(hass, entry)
    assert rt is not None
    try:
        assert rt.climate_logic is not None
        await hass.async_block_till_done()
        rep = await hass.services.async_call(
            DOMAIN,
            "hga_logic",
            {"action": "climate"},
            blocking=True,
            return_response=True,
        )
        assert rep["mode"] == "shadow"
        assert rep["metrics"]["llm_calls"] == 0
        assert rt.memory.recall("", tags=["climate:summary"], limit=1)
        assert sent == []  # shadow: nothing was sent to the air conditioner
    finally:
        await rt.tasks.stop()
        rt.climate_logic.async_stop()


async def test_daily_report_is_scheduled_for_20_and_sent_once(
    hass: HomeAssistant,
    opencode,
    freezer,
    monkeypatch,
) -> None:
    from datetime import timedelta  # noqa: PLC0415

    from homeassistant.helpers import entity_registry as er  # noqa: PLC0415
    from pytest_homeassistant.common import (  # noqa: PLC0415
        async_fire_time_changed,
        async_mock_service,
    )

    async def no_conclusion(*_: object) -> None:
        """Leave the model out: it takes real time the frozen clock never gives."""

    monkeypatch.setattr(
        "custom_components.home_generative_agent.hga_new.report.ai_conclusion",
        no_conclusion,
    )
    await hass.config.async_set_time_zone("Europe/Belgrade")
    tg = MockConfigEntry(domain="telegram_bot")
    tg.add_to_hass(hass)
    er.async_get(hass).async_get_or_create(
        "notify", "telegram_bot", "u1", suggested_object_id="dusan", config_entry=tg
    )
    hass.states.async_set("notify.dusan", "unknown")
    sent = async_mock_service(hass, "notify", "send_message")
    freezer.move_to("2026-12-11 18:30:00+00:00")  # 19:30 in Belgrade
    entry = make_entry(hass, opencode["url"])
    rt = await async_setup_hga_new(hass, entry)
    assert rt is not None
    assert rt.reporter is not None
    assert rt.reporter.status()["at"] == "20:00 Europe/Belgrade"
    rt.gateway.set_execute(True)  # in observe mode nothing is sent, and it says so

    freezer.move_to("2026-12-11 18:59:59+00:00")  # 19:59:59 - not yet
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert sent == []

    freezer.move_to("2026-12-11 19:00:00.5+00:00")  # 20:00:00 in Belgrade
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert len(sent) == 1, rt.reporter.state
    assert sent[0].data["entity_id"] == ["notify.dusan"]
    assert "Dnevni izveštaj" in sent[0].data["title"]
    assert "Brain" in sent[0].data["message"]
    assert rt.reporter.status()["last_sent"] == "2026-12-11"

    freezer.move_to("2026-12-11 19:30:00+00:00")  # still the same evening
    async_fire_time_changed(hass, dt_util_now() + timedelta(seconds=1))
    await hass.async_block_till_done()
    assert len(sent) == 1  # never a second message today
    out = await hass.services.async_call(
        DOMAIN, "hga_report_preview", {}, blocking=True, return_response=True
    )
    assert out["sends_nothing"] is True
    assert len(sent) == 1


def dt_util_now():
    from homeassistant.util import dt as dt_util  # noqa: PLC0415

    return dt_util.utcnow()


async def test_upali_televizor_goes_through_the_real_gateway(hass, opencode) -> None:
    ran = async_mock_service(hass, "script", "turn_on")
    hass.states.async_set("media_player.tv", "off", {"device_class": "tv"})
    hass.states.async_set("script.samsung_tv_ukljuci", "off")
    rt = await async_setup_hga_new(hass, make_entry(hass, opencode["url"]))
    rt.gateway.set_execute(True)
    reply = await rt.orchestrator.handle("Upali televizor", source="voice")
    assert reply.agent == "tv"
    assert reply.ok
    assert len(ran) == 1
    assert ran[0].data["entity_id"] == ["script.samsung_tv_ukljuci"]
    heard = await rt.orchestrator.handle("Kupane televizor.", source="voice")
    assert heard.agent == "tv"
    out = await hass.services.async_call(
        "home_generative_agent",
        "hga_scene",
        {"request": "gledamo TV"},
        blocking=True,
        return_response=True,
    )
    assert out["summary"] != "the sentence did not ask for a scene"
    await rt.orchestrator.handle("Kupane zavrzlama", source="voice")
    out = await hass.services.async_call(
        "home_generative_agent",
        "hga_scene",
        {"request": "gledamo TV"},
        blocking=True,
        return_response=True,
    )
    assert out["summary"] == "the sentence did not ask for a scene"
