"""Tasks, health, MCP servers and the models."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, cast

import voluptuous as vol
from homeassistant.core import SupportsResponse
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import config_validation as cv

from .ai_selftest import default_models, run_selftest
from .config import (
    SERVICE_AI_SELFTEST,
    SERVICE_HEALTH,
    SERVICE_MCP,
    SERVICE_OPENCODE_MODELS,
    SERVICE_OPENCODE_PROBE,
    SERVICE_TASKS,
)
from .iceman.probe import PROBE_MAX_MODELS, probe_models
from .mcp_manager import McpError
from .model_router import (
    ProviderError,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.core import HomeAssistant, ServiceCall, ServiceResponse

    from .runtime import HgaNewRuntime
from .services_common import GRACE_MODES, _require_admin

SELFTEST_MAX_RUNS = 2  # per rolling day: the free limits are for the house


SELFTEST_WINDOW_S = 86400


def register(  # noqa: PLR0915, C901 - one handler per service
    hass: HomeAssistant, runtime: Callable[[], HgaNewRuntime], reg: Callable[..., None]
) -> None:
    """Register the services of this group."""

    async def tasks_service(call: ServiceCall) -> dict[str, Any]:  # noqa: PLR0911, PLR0912
        rt = runtime()
        eng = rt.tasks
        if eng is None:
            msg = "The task engine is not running."
            raise HomeAssistantError(msg)
        action = call.data["action"]
        if action == "list":
            rows = eng.queue.all()
            return {"tasks": [t.as_dict() for t in rows][-call.data["limit"] :]}
        if action == "get":
            task = eng.queue.get(call.data.get("id", ""))
            if task is None:
                msg = "No task with that id."
                raise HomeAssistantError(msg)
            return {"task": task.as_dict()}
        if action == "health":
            return eng.health()
        if action == "metrics":
            return eng.metrics()
        if action == "incidents":
            return eng.incidents.status()
        if action == "status":
            return eng.status()
        who = await _require_admin(hass, call, f"{SERVICE_TASKS} {action}")
        try:
            if action == "add":
                task = eng.add(
                    call.data.get("kind", ""),
                    call.data.get("payload") or {},
                    priority=call.data["priority"],
                    depends_on=list(call.data.get("depends_on") or []),
                    source=f"user:{who}",
                )
                return {"task": task.as_dict()}
            if action == "schedule":
                s = eng.schedule(
                    call.data.get("name", ""),
                    call.data.get("every_s", 0),
                    call.data.get("kind", ""),
                    call.data.get("payload") or {},
                )
                return {
                    "schedule": {"name": s.name, "every_s": s.every_s, "kind": s.kind}
                }
        except ValueError as err:
            raise HomeAssistantError(str(err)) from err
        if action == "selftest":
            try:
                report = await eng.selftest(call.data.get("name") or "w0")
            except ValueError as err:
                raise HomeAssistantError(str(err)) from err
            rt.audit.record("tasks_selftest", by=who, **report)
            return report
        if action == "cancel":
            return {"cancelled": eng.queue.cancel(call.data.get("id", ""))}
        if action == "unschedule":
            return {"removed": eng.unschedule(call.data.get("name", ""))}
        return {"resolved": eng.incidents.resolve(call.data.get("key", ""))}

    reg(
        SERVICE_TASKS,
        tasks_service,
        vol.Schema(
            {
                vol.Required("action"): vol.In(
                    [
                        "add",
                        "list",
                        "get",
                        "cancel",
                        "schedule",
                        "unschedule",
                        "health",
                        "metrics",
                        "incidents",
                        "status",
                        "resolve",
                        "selftest",
                    ]
                ),
                vol.Optional("kind"): cv.string,
                vol.Optional("payload"): dict,
                vol.Optional("depends_on"): vol.All(cv.ensure_list, [cv.string]),
                vol.Optional("priority", default=5): vol.All(
                    vol.Coerce(int), vol.Range(min=1, max=9)
                ),
                vol.Optional("id"): cv.string,
                vol.Optional("name"): cv.string,
                vol.Optional("every_s"): vol.All(vol.Coerce(float), vol.Range(min=10)),
                vol.Optional("key"): cv.string,
                vol.Optional("limit", default=20): vol.All(
                    vol.Coerce(int), vol.Range(min=1, max=200)
                ),
            }
        ),
        SupportsResponse.ONLY,
    )

    async def health_service(call: ServiceCall) -> dict[str, Any]:
        rt = runtime()
        sup = rt.health
        if sup is None:
            msg = "The health supervisor is not running."
            raise HomeAssistantError(msg)
        action = call.data["action"]
        if action == "status":
            return sup.report()
        if action == "history":
            return {"history": sup.recent(call.data["limit"])}
        if action == "check":
            return await sup.run_once()
        who = await _require_admin(hass, call, f"{SERVICE_HEALTH} {action}")
        if action == "grace":
            mode = call.data.get("mode")
            if mode not in GRACE_MODES:
                msg = "mode must be off, shadow or enforce."
                raise HomeAssistantError(msg)
            sup.grace_mode = mode
            rt.grace_mode = mode
            await rt.async_save_state()
            rt.audit.record("health_grace_mode", mode=mode, by=who)
            return {"grace_mode": mode}
        try:
            return await sup.recover(call.data.get("component", ""))
        except KeyError as err:
            raise HomeAssistantError(str(err.args[0])) from err

    reg(
        SERVICE_HEALTH,
        health_service,
        vol.Schema(
            {
                vol.Required("action"): vol.In(
                    ["status", "check", "history", "recover", "grace"]
                ),
                vol.Optional("component"): cv.string,
                vol.Optional("mode"): vol.In(["off", "shadow", "enforce"]),
                vol.Optional("limit", default=20): vol.All(
                    vol.Coerce(int), vol.Range(min=1, max=100)
                ),
            }
        ),
        SupportsResponse.ONLY,
    )

    async def mcp_service(call: ServiceCall) -> dict[str, Any]:
        rt = runtime()
        if rt.mcp is None:
            msg = "The MCP manager is not running."
            raise HomeAssistantError(msg)
        action = call.data["action"]
        if action in {"allow", "disallow"}:
            who = await _require_admin(hass, call, f"{SERVICE_MCP} {action}")
            server, tool = call.data.get("server", ""), call.data.get("tool", "")
            if not server or not tool:
                msg = "server and tool are required."
                raise HomeAssistantError(msg)
            rt.mcp.set_allowed(server, tool, allowed=action == "allow")
            rt.audit.record("mcp_allow_by", by=who)
        try:
            servers = [s.as_dict() for s in await rt.mcp.servers()]
        except McpError as err:
            raise HomeAssistantError(str(err)) from err
        return {"servers": servers, **rt.mcp.status()}

    reg(
        SERVICE_MCP,
        mcp_service,
        vol.Schema(
            {
                vol.Required("action"): vol.In(["list", "allow", "disallow"]),
                vol.Optional("server"): cv.string,
                vol.Optional("tool"): cv.string,
            }
        ),
        SupportsResponse.ONLY,
    )

    async def opencode_models(_: ServiceCall) -> dict[str, Any]:
        rt = runtime()
        try:
            models = await rt.client.list_models()
        except ProviderError as err:
            msg = f"OpenCode did not list its models: {err}"
            raise HomeAssistantError(msg) from err
        out: dict[str, Any] = {"models": models}
        free = rt.router.adapter("freellmapi")
        if free is not None:
            try:
                out["freellmapi"] = [
                    {"model": m.model_id, "available": m.available}
                    for m in await cast("Any", free).list_models()
                ]
            except ProviderError as err:
                out["freellmapi_error"] = str(err)[:200]
        return out

    reg(
        SERVICE_OPENCODE_MODELS,
        opencode_models,
        vol.Schema({}),
        SupportsResponse.ONLY,
    )

    async def opencode_probe(call: ServiceCall) -> dict[str, Any]:
        rt = runtime()
        models = list(call.data.get("models") or [])
        if not models:
            try:
                listed = await rt.client.list_models()
            except ProviderError as err:
                msg = f"OpenCode did not list its models: {err}"
                raise HomeAssistantError(msg) from err
            models = [
                m["model"]
                for m in listed
                if m.get("free") and m.get("enabled") and "/" in str(m.get("model"))
            ]
        return {"results": await probe_models(rt.client, models[:PROBE_MAX_MODELS])}

    reg(
        SERVICE_OPENCODE_PROBE,
        opencode_probe,
        vol.Schema(
            {
                vol.Optional("models", default=[]): vol.All(
                    cv.ensure_list, [cv.string], vol.Length(max=PROBE_MAX_MODELS)
                ),
            }
        ),
        SupportsResponse.ONLY,
    )

    async def ai_selftest(call: ServiceCall) -> ServiceResponse:
        rt = runtime()
        if rt.selftest_task is not None and not rt.selftest_task.done():
            return {"running": True}
        models = list(call.data.get("models") or []) or default_models(rt.router)
        only = list(call.data.get("cases") or []) or None
        # Free-tier guard: a run asks every model dozens of questions.
        now = time.monotonic()
        rt.selftest_runs = [t for t in rt.selftest_runs if now - t < SELFTEST_WINDOW_S]
        if len(rt.selftest_runs) >= SELFTEST_MAX_RUNS and not call.data.get("force"):
            return {
                "refused": f"{SELFTEST_MAX_RUNS} runs in the last 24 h already; "
                "free limits are for the house. Pass force: true to run anyway."
            }
        paused = [m for m in models if not rt.router.quota.can_use(m)[0]]
        models = [m for m in models if m not in paused]
        if not models:
            return {"refused": "every model is paused or in cooldown", "paused": paused}
        rt.selftest_runs.append(now)
        rt.selftest = {"running": True, "models": models, "skipped_paused": paused}

        async def _go() -> None:
            try:
                rt.selftest = await run_selftest(rt.router, models, only)
            except Exception as err:  # noqa: BLE001  the test must never break HGA
                rt.selftest = {"error": f"{type(err).__name__}: {err}"[:200]}

        rt.selftest_task = hass.async_create_background_task(_go(), "hga ai selftest")
        return {"started": True, "models": models, "skipped_paused": paused}

    reg(
        SERVICE_AI_SELFTEST,
        ai_selftest,
        vol.Schema(
            {
                vol.Optional("models", default=[]): vol.All(
                    cv.ensure_list, [cv.string], vol.Length(max=8)
                ),
                vol.Optional("cases", default=[]): vol.All(
                    cv.ensure_list, [cv.string], vol.Length(max=20)
                ),
                vol.Optional("force", default=False): cv.boolean,
            }
        ),
        SupportsResponse.ONLY,
    )
