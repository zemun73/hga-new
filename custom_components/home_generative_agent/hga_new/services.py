"""The HGA NEW services."""

from __future__ import annotations

import logging
import time
from functools import partial
from typing import TYPE_CHECKING, Any

import voluptuous as vol
from homeassistant.core import SupportsResponse
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import config_validation as cv
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.util import dt as dt_util

from . import quality, tvapp
from . import refs as broken_refs
from . import shadow as shadow_mod
from .ai_selftest import default_models, run_selftest
from .config import (
    SERVICE_AI_SELFTEST,
    SERVICE_APPROVE,
    SERVICE_BRAIN,
    SERVICE_ENVIRONMENT,
    SERVICE_HEALTH,
    SERVICE_ICEMAN_RUN,
    SERVICE_KILL_SWITCH,
    SERVICE_LOGIC,
    SERVICE_MCP,
    SERVICE_MEMORY,
    SERVICE_MEMORY_BACKUP,
    SERVICE_MUSIC,
    SERVICE_MUSIC_SEARCH,
    SERVICE_MUSIC_STATUS,
    SERVICE_NEWS,
    SERVICE_NIGHT,
    SERVICE_OPENCODE_MODELS,
    SERVICE_OPENCODE_PROBE,
    SERVICE_PLAN,
    SERVICE_QUALITY,
    SERVICE_REFS,
    SERVICE_REJECT,
    SERVICE_REPORT_PREVIEW,
    SERVICE_RULES,
    SERVICE_SCENE,
    SERVICE_SET_MODE,
    SERVICE_SHADOW,
    SERVICE_STATUS,
    SERVICE_TASKS,
    SERVICE_TV_APP,
)
from .environment.policy import RULES_SOURCE, AirPolicy
from .iceman import IcemanResult, IcemanTask
from .iceman.probe import PROBE_MAX_MODELS, probe_models
from .logic import automations_for
from .mcp_manager import McpError
from .memory import (
    KINDS,
    MemoryStore,
    learned_notes,
    suggestion_key,
)
from .model_router import (
    ProviderError,
)
from .music.adapter import MusicAssistantError
from .scenes import DEFAULT_SCENE_LAMPS, lamp_candidates
from .types import PermissionLevel

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.config_entries import ConfigEntry
    from homeassistant.core import HomeAssistant, ServiceCall, ServiceResponse

    from .runtime import HgaNewRuntime

LOGGER = logging.getLogger(__name__)

DOMAIN = "home_generative_agent"


SELFTEST_MAX_RUNS = 2  # per rolling day: the free limits are for the house


SELFTEST_WINDOW_S = 86400


GRACE_MODES = ("off", "shadow", "enforce")


_RULE_GROUPS = {
    "purifier": ("bands", "off_below", "probe_interval_s", "hysteresis"),
    "humidifier": ("humidity_off_at", "humidity_levels"),
    "climate": (
        "heat_thresholds",
        "heat_threshold_coldest",
        "heat_off_at",
        "heat_setpoint",
        "away_temperature",
    ),
    "alert": ("pm_alert_above", "pm_alert_rearm_below"),
}


def remember_rules(memory: MemoryStore, policy: AirPolicy, *, source: str) -> None:
    """Keep the house rules as semantic memory (one replaceable entry each)."""
    values = policy.to_dict()
    for group, keys in _RULE_GROUPS.items():
        data = {k: values[k] for k in keys}
        memory.remember(
            "semantic",
            f"Pravila kuće ({group}): "
            + ", ".join(f"{k}={v}" for k, v in data.items()),
            source=source,
            tags=["rules", group],
            data=data,
            confidence=1.0,
            key=f"rules-{group}",
            skip_same=True,
        )


def result_to_dict(res: IcemanResult) -> dict[str, Any]:
    """Return a service response for an ICEMAN run."""
    return {
        "task_id": res.task_id,
        "status": res.status.value,
        "summary": res.summary,
        "model": res.model_key,
        "error": res.error,
        "actions": [
            {
                "call_id": call.call_id,
                "tool": call.tool_id,
                "entities": call.entity_ids,
                "data": call.data,
                "outcome": result.outcome.value,
                "detail": result.detail,
                "states": result.states,
            }
            for call, result in res.results
        ],
        "facts": res.plan.facts if res.plan else [],
        "assumptions": res.plan.assumptions if res.plan else [],
        "rejected": res.plan.rejected if res.plan else [],
        "attempts": res.attempts,
    }


async def _archive_action(
    hass: HomeAssistant, memory: MemoryStore, call: ServiceCall
) -> dict[str, Any]:
    """Search the memory archive, or bring one record back (admin only)."""
    if memory.archive is None:
        msg = "The memory archive is switched off."
        raise HomeAssistantError(msg)
    forgotten = call.data.get("include_forgotten", False)
    if call.data["action"] == "search_archive":
        items = await hass.async_add_executor_job(
            partial(
                memory.search_archive,
                call.data.get("query", ""),
                kind=call.data.get("kind"),
                limit=call.data["limit"],
                include_forgotten=forgotten,
            )
        )
        return {"items": items}
    try:
        item = await memory.async_reactivate(
            call.data.get("id", ""), include_forgotten=forgotten
        )
    except ValueError as err:
        raise HomeAssistantError(str(err)) from err
    return {"item": item.as_dict()}


async def _require_admin(hass: HomeAssistant, call: ServiceCall, what: str) -> str:
    user_id = call.context.user_id
    if not user_id:
        msg = f"{what} requires an authenticated admin user."
        raise HomeAssistantError(msg)
    user = await hass.auth.async_get_user(user_id)
    if user is None or not user.is_admin:
        msg = f"{what} is restricted to admin users."
        raise HomeAssistantError(msg)
    return user.name or user.id


def _remember_decision(
    rt: HgaNewRuntime, call_id: str, *, approved: bool, by: str
) -> None:
    """Remember the user's answer to a pending call (before it is consumed)."""
    if rt.ledger is None:
        return
    for p in rt.gateway.pending_approvals():
        if p.get("call_id") == call_id:
            tool = str(p.get("tool", ""))
            entities = list(p.get("entities") or [])
            rt.ledger.record_decision(call_id, tool, entities, approved=approved, by=by)
            for eid in entities:
                key = suggestion_key(tool, eid)
                if approved:
                    rt.suggestions.accepted(key)
                else:
                    rt.suggestions.rejected(key)
            return


def _register_services(  # noqa: PLR0915, C901 - one handler per service
    hass: HomeAssistant, entry: ConfigEntry, holder: dict[str, HgaNewRuntime | None]
) -> None:
    def runtime() -> HgaNewRuntime:
        rt = holder["rt"]
        if rt is None:
            msg = (
                "HGA NEW is not set up: add the 'HGA NEW (ICEMAN)' entry under "
                "Home Generative Agent in Settings > Devices & services."
            )
            raise HomeAssistantError(msg)
        return rt

    def reg(
        name: str,
        handler: Callable[[ServiceCall], Any],
        schema: vol.Schema,
        response: SupportsResponse = SupportsResponse.NONE,
    ) -> None:
        hass.services.async_register(
            DOMAIN, name, handler, schema=schema, supports_response=response
        )
        entry.async_on_unload(lambda: hass.services.async_remove(DOMAIN, name))

    async def iceman_run(call: ServiceCall) -> ServiceResponse:
        rt = runtime()
        entity_ids = list(call.data["entity_id"])
        # The user's own notes first, then what the brain has learned.
        notes = [
            *call.data.get("notes", []),
            *learned_notes(rt.memory, rt.knowledge, rt.suggestions, entity_ids),
        ]
        task = IcemanTask(
            goal=call.data["goal"],
            entity_ids=entity_ids,
            granted=PermissionLevel.CONTROLLED_EXECUTION,
            notes=notes[:20],
            language=call.data.get("language"),
        )
        res = await rt.agent.async_run(task)
        out = result_to_dict(res)
        rt.last_task = {
            k: out[k] for k in ("task_id", "status", "summary", "model", "error")
        }
        rt.notify()
        return out

    async def scene(call: ServiceCall) -> ServiceResponse:
        rt = runtime()
        mgr = rt.scenes
        if mgr is None:
            msg = "HGA NEW scenes are not ready."
            raise HomeAssistantError(msg)
        if call.data["action"] == "restore":
            out = await mgr.async_restore()
        else:
            ids = list(call.data.get("entity_id") or [])
            if not ids:
                ids = list(DEFAULT_SCENE_LAMPS)
            out = await mgr.async_apply(
                call.data["request"], lamp_candidates(ids), call.data.get("language")
            )
        rt.notify()
        return out

    async def approve(call: ServiceCall) -> ServiceResponse:
        rt = runtime()
        user = await _require_admin(hass, call, SERVICE_APPROVE)
        _remember_decision(rt, call.data["call_id"], approved=True, by=user)
        res = await rt.gateway.async_approve(call.data["call_id"], user)
        rt.notify()
        return {
            "outcome": res.outcome.value,
            "detail": res.detail,
            "states": res.states,
        }

    async def reject(call: ServiceCall) -> None:
        rt = runtime()
        user = await _require_admin(hass, call, SERVICE_REJECT)
        _remember_decision(rt, call.data["call_id"], approved=False, by=user)
        if not rt.gateway.reject(call.data["call_id"], user):
            msg = "No pending call with that id."
            raise HomeAssistantError(msg)
        rt.notify()

    async def kill_switch(call: ServiceCall) -> None:
        rt = runtime()
        on = bool(call.data["on"])
        # Anyone may stop the agents; only an admin may let them run again.
        who = "service"
        if not on:
            who = await _require_admin(hass, call, f"{SERVICE_KILL_SWITCH} off")
        rt.gateway.set_kill_switch(on, by=who)
        await rt.async_save_state()
        rt.notify()

    async def set_mode(call: ServiceCall) -> None:
        rt = runtime()
        execute = call.data["mode"] == "execute"
        if execute:
            await _require_admin(hass, call, f"{SERVICE_SET_MODE} execute")
        rt.gateway.set_execute(execute)
        await rt.async_save_state()
        rt.notify()

    async def status(_: ServiceCall) -> ServiceResponse:
        return runtime().status()

    async def environment(call: ServiceCall) -> ServiceResponse:
        rt = runtime()
        if rt.environment is None:
            msg = "No air-quality entities are set in HGA NEW."
            raise HomeAssistantError(msg)
        decision = await rt.environment.async_evaluate(act=call.data["act"])
        return decision.as_dict()

    async def rules(call: ServiceCall) -> ServiceResponse:
        rt = runtime()
        changes = call.data.get("set") or {}
        reset = bool(call.data.get("reset"))
        if changes or reset:
            who = await _require_admin(hass, call, SERVICE_RULES)
            merged = {} if reset else dict(rt.rules)
            merged.update(changes)
            try:
                policy = AirPolicy().with_values(merged)
            except (TypeError, ValueError) as err:
                msg = f"Rules not changed: {err}"
                raise HomeAssistantError(msg) from err
            rt.rules = merged
            if rt.environment is not None:
                rt.environment.policy = policy
            await rt.async_save_state()
            rt.audit.record(
                "rules_changed", agent="user", by=who, reset=reset, set=changes
            )
            remember_rules(
                rt.memory,
                policy,
                source=RULES_SOURCE if reset else f"korisnik {who} (hga_rules)",
            )
            if changes:
                rt.memory.remember(
                    "preference",
                    "Korisnik je promenio pravila: "
                    + ", ".join(f"{k}={v}" for k, v in changes.items()),
                    source=f"korisnik {who}",
                    tags=["rules", "correction"],
                    data={"set": changes},
                    confidence=1.0,
                )
            rt.notify()
        policy = rt.environment.policy if rt.environment else AirPolicy()
        return {
            "rules": policy.to_dict(),
            "changed_by_user": sorted(rt.rules),
            "source": RULES_SOURCE,
        }

    async def memory_service(call: ServiceCall) -> ServiceResponse:  # noqa: PLR0911, PLR0912
        rt = runtime()
        action = call.data["action"]
        if action == "recall":
            items = rt.memory.recall(
                call.data.get("query", ""),
                kind=call.data.get("kind"),
                tags=call.data.get("tags"),
                limit=call.data["limit"],
            )
            return {"items": [i.as_dict() for i in items], "counts": rt.memory.counts()}
        if action == "similar":
            found = rt.memory.similar(
                call.data.get("query", ""),
                kind=call.data.get("kind"),
                limit=call.data["limit"],
            )
            return {"items": [{"score": s, **i.as_dict()} for s, i in found]}
        if action == "house":
            if rt.knowledge is None:
                msg = "House knowledge is not running."
                raise HomeAssistantError(msg)
            q = call.data.get("query", "")
            if q.startswith(
                (
                    "light.",
                    "sensor.",
                    "fan.",
                    "climate.",
                    "humidifier.",
                    "switch.",
                    "media_player.",
                    "binary_sensor.",
                    "input_",
                )
            ):
                return {
                    "entity": q,
                    "room": rt.knowledge.room_of(q),
                    "relations": rt.knowledge.related(q),
                }
            return {"room": q, "entities": rt.knowledge.entities_in(q)}
        who = await _require_admin(hass, call, f"{SERVICE_MEMORY} {action}")
        if action in ("search_archive", "reactivate"):
            return await _archive_action(hass, rt.memory, call)
        if action == "consolidate":
            n = rt.ledger.consolidate() if rt.ledger else 0
            moved = rt.working.promote(rt.memory)
            return {"learned_facts": n, "promoted": moved, "counts": rt.memory.counts()}
        if action == "feedback":
            text = call.data.get("text")
            if not text or rt.ledger is None:
                msg = "feedback needs text"
                raise HomeAssistantError(msg)
            rt.ledger.record_feedback(text, by=who)
            return {"counts": rt.memory.counts()}
        if action == "remember":
            text = call.data.get("text")
            if not text:
                msg = "remember needs text"
                raise HomeAssistantError(msg)
            try:
                item = rt.memory.remember(
                    call.data.get("kind", "semantic"),
                    text,
                    source=f"korisnik {who}",
                    tags=call.data.get("tags"),
                    confidence=1.0,
                )
            except ValueError as err:
                raise HomeAssistantError(str(err)) from err
            return {"item": item.as_dict()}
        if action == "forget":
            mid = call.data.get("id", "")
            if not (rt.memory.forget(mid) or await rt.memory.async_withdraw(mid)):
                msg = "No memory with that id."
                raise HomeAssistantError(msg)
            return {"forgotten": call.data["id"]}
        return {"counts": rt.memory.counts()}

    async def music(call: ServiceCall) -> ServiceResponse:
        rt = runtime()
        if rt.music is None:
            msg = "The music assistant is not running."
            raise HomeAssistantError(msg)
        reply = await rt.music.handle(call.data["text"])
        rt.notify()
        return {
            "reply": reply.text,
            "ok": reply.ok,
            "action": reply.action,
            "asked": reply.asked,
            "data": reply.data,
        }

    async def music_status(_: ServiceCall) -> ServiceResponse:
        rt = runtime()
        if rt.music_monitor is None:
            msg = "The music assistant is not running."
            raise HomeAssistantError(msg)
        return rt.music_monitor.status()

    async def music_search(call: ServiceCall) -> ServiceResponse:
        rt = runtime()
        if rt.music_adapter is None:
            msg = "The music assistant is not running."
            raise HomeAssistantError(msg)
        try:
            items = await rt.music_adapter.search(
                call.data["query"],
                call.data.get("types")
                or ["artist", "album", "track", "playlist", "radio"],
                library_only=call.data["library_only"],
                limit=call.data["limit"],
            )
        except MusicAssistantError as err:
            raise HomeAssistantError(str(err)) from err
        return {
            "items": [i.as_dict() for i in items],
            "providers": sorted({i.provider for i in items}),
        }

    async def brain(call: ServiceCall) -> ServiceResponse:
        rt = runtime()
        if rt.orchestrator is None:
            msg = "The orchestrator is not running."
            raise HomeAssistantError(msg)
        reply = await rt.orchestrator.handle_request(call.data["text"])
        return {
            "handled": reply.handled,
            "agent": reply.agent,
            "reply": reply.text,
            "ok": reply.ok,
            "asked": reply.asked,
            "data": reply.data,
            "agents": rt.orchestrator.status()["agents"],
        }

    async def plan_service(_: ServiceCall) -> ServiceResponse:
        rt = runtime()
        if rt.planner is None:
            msg = "Planning is not running."
            raise HomeAssistantError(msg)
        rt.planner.evaluate()
        return {**rt.planner.status(), "advisory_only": True}

    async def quality_service(call: ServiceCall) -> ServiceResponse:
        rt = runtime()
        hours = float(call.data.get("hours", 24))
        report = quality.build_report(rt, hours)
        if call.data.get("history"):
            report["history"] = [
                {"day": i.data.get("day"), **i.data.get("summary", {})}
                for i in sorted(
                    rt.memory.peek(["quality"]), key=lambda x: str(x.data.get("day"))
                )
            ]
        return report

    async def backup_service(call: ServiceCall) -> ServiceResponse:
        rt = runtime()
        who = await _require_admin(hass, call, SERVICE_MEMORY_BACKUP)
        if rt.backup is None:
            msg = "The memory backup is not running."
            raise HomeAssistantError(msg)
        try:
            result = await rt.backup()
        except OSError as err:
            msg = f"The backup could not be written: {err}"
            raise HomeAssistantError(msg) from err
        rt.audit.record(
            "memory_backup", by=who, items=result["items"], file=result["file"]
        )
        return result

    async def news_service(_: ServiceCall) -> ServiceResponse:
        rt = runtime()
        if rt.news is None:
            msg = "The news agent is not running."
            raise HomeAssistantError(msg)
        reply = await rt.news.headlines()
        return {"ok": reply.ok, "text": reply.text, **reply.data}

    async def report_preview_service(_: ServiceCall) -> ServiceResponse:
        rt = runtime()
        if rt.reporter is None:
            msg = "The daily report is not running."
            raise HomeAssistantError(msg)
        return {
            "text": rt.reporter.preview(dt_util.now()),
            **rt.reporter.status(),
            "sends_nothing": True,
        }

    async def refs_service(_: ServiceCall) -> ServiceResponse:
        found = broken_refs.scan(hass)
        return {"broken": len(found), "items": found, "reads_only": True}

    async def night_service(call: ServiceCall) -> ServiceResponse:
        rt = runtime()
        if rt.night is None:
            msg = "The night mode is not running."
            raise HomeAssistantError(msg)
        action = call.data.get("action", "status")
        if action == "start":
            await _require_admin(hass, call, SERVICE_NIGHT)
            ok, text, res = await rt.night.start()
            return {"ok": ok, "text": text, **res.as_dict()}
        if action == "end":
            who = await _require_admin(hass, call, SERVICE_NIGHT)
            return {"ended": rt.night.end(f"ended by {who}"), **rt.night.status()}
        return rt.night.status()

    async def tv_app_service(call: ServiceCall) -> ServiceResponse:
        await _require_admin(hass, call, SERVICE_TV_APP)
        session = async_get_clientsession(hass)
        host = call.data["host"]
        if call.data["action"] == "info":
            return {"answers": [await tvapp.info(session, host)]}
        answers = [
            await tvapp.launch(session, host, app_id)
            for app_id in call.data.get("app_ids", [])
        ]
        return {"answers": answers}

    async def mcp_service(call: ServiceCall) -> ServiceResponse:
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

    async def tasks_service(call: ServiceCall) -> ServiceResponse:  # noqa: PLR0911, PLR0912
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

    async def health_service(call: ServiceCall) -> ServiceResponse:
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

    async def shadow_service(call: ServiceCall) -> ServiceResponse:
        rt = runtime()
        sh = rt.shadow
        if sh is None:
            msg = "The shadow checks are not running."
            raise HomeAssistantError(msg)
        action = call.data["action"]
        if action == "status":
            return sh.summary()
        who = await _require_admin(hass, call, f"{SERVICE_SHADOW} {action}")
        try:
            sh.set_mode(call.data.get("origin", "*"), call.data.get("mode", ""))
        except ValueError as err:
            raise HomeAssistantError(str(err)) from err
        await rt.async_save_state()
        rt.audit.record(
            "shadow_mode",
            origin=call.data.get("origin", "*"),
            mode=call.data.get("mode"),
            by=who,
        )
        return sh.summary()

    async def logic_service(call: ServiceCall) -> ServiceResponse:
        rt = runtime()
        eng = rt.logic
        if eng is None:
            msg = "The logic engine is not running."
            raise HomeAssistantError(msg)
        action = call.data["action"]
        if action == "status":
            return eng.status()
        if action == "explain":
            rule = call.data.get("rule", "")
            return {"rule": rule, "decision": eng.explain(rule)}
        if action == "context":
            eid = call.data.get("entity_id", "")
            infos = automations_for(hass, eid, now=time.time())
            return {
                "entity_id": eid,
                "automations": [i.as_dict() for i in infos],
                "enabled": [i.entity_id for i in infos if i.enabled],
            }
        if action == "proposals":
            return {"proposals": eng.proposals()}
        if action == "climate":
            if rt.climate_logic is None:
                msg = "The climate logic is not running."
                raise HomeAssistantError(msg)
            return rt.climate_logic.status()
        who = await _require_admin(hass, call, f"{SERVICE_LOGIC} {action}")
        try:
            eng.set_mode(call.data.get("mode", ""))
        except ValueError as err:
            raise HomeAssistantError(str(err)) from err
        rt.audit.record("logic_mode", mode=eng.mode, by=who)
        return eng.status()

    async def opencode_models(_: ServiceCall) -> ServiceResponse:
        rt = runtime()
        try:
            models = await rt.client.list_models()
        except ProviderError as err:
            msg = f"OpenCode did not list its models: {err}"
            raise HomeAssistantError(msg) from err
        return {"models": models}

    reg(
        SERVICE_ICEMAN_RUN,
        iceman_run,
        vol.Schema(
            {
                vol.Required("goal"): vol.All(cv.string, vol.Length(min=1, max=2000)),
                vol.Required("entity_id"): vol.All(
                    cv.entity_ids, vol.Length(min=1, max=20)
                ),
                vol.Optional("language"): vol.In(["sr", "en"]),
                vol.Optional("notes", default=[]): vol.All(
                    cv.ensure_list, [vol.All(cv.string, vol.Length(max=500))]
                ),
            }
        ),
        SupportsResponse.OPTIONAL,
    )
    reg(
        SERVICE_SCENE,
        scene,
        vol.Schema(
            {
                vol.Optional("action", default="apply"): vol.In(["apply", "restore"]),
                vol.Optional("request", default=""): vol.All(
                    cv.string, vol.Length(max=500)
                ),
                vol.Optional("entity_id"): vol.All(
                    cv.entity_ids, vol.Length(min=1, max=20)
                ),
                vol.Optional("language"): vol.In(["sr", "en"]),
            }
        ),
        SupportsResponse.OPTIONAL,
    )
    reg(
        SERVICE_APPROVE,
        approve,
        vol.Schema({vol.Required("call_id"): cv.string}),
        SupportsResponse.OPTIONAL,
    )
    reg(SERVICE_REJECT, reject, vol.Schema({vol.Required("call_id"): cv.string}))
    reg(SERVICE_KILL_SWITCH, kill_switch, vol.Schema({vol.Required("on"): cv.boolean}))
    reg(
        SERVICE_SET_MODE,
        set_mode,
        vol.Schema({vol.Required("mode"): vol.In(["observe", "execute"])}),
    )
    reg(SERVICE_STATUS, status, vol.Schema({}), SupportsResponse.ONLY)
    reg(
        SERVICE_ENVIRONMENT,
        environment,
        vol.Schema({vol.Optional("act", default=False): cv.boolean}),
        SupportsResponse.ONLY,
    )
    reg(
        SERVICE_RULES,
        rules,
        vol.Schema(
            {
                vol.Optional("set"): vol.Schema({cv.string: object}),
                vol.Optional("reset", default=False): cv.boolean,
            }
        ),
        SupportsResponse.OPTIONAL,
    )
    reg(
        SERVICE_MEMORY,
        memory_service,
        vol.Schema(
            {
                vol.Required("action"): vol.In(
                    [
                        "recall",
                        "remember",
                        "forget",
                        "counts",
                        "similar",
                        "house",
                        "consolidate",
                        "feedback",
                        "search_archive",
                        "reactivate",
                    ]
                ),
                vol.Optional("include_forgotten", default=False): cv.boolean,
                vol.Optional("query", default=""): cv.string,
                vol.Optional("kind"): vol.In(list(KINDS)),
                vol.Optional("tags"): vol.All(cv.ensure_list, [cv.string]),
                vol.Optional("text"): vol.All(cv.string, vol.Length(max=500)),
                vol.Optional("id"): cv.string,
                vol.Optional("limit", default=10): vol.All(
                    vol.Coerce(int), vol.Range(min=1, max=50)
                ),
            }
        ),
        SupportsResponse.OPTIONAL,
    )
    reg(
        SERVICE_MUSIC,
        music,
        vol.Schema({vol.Required("text"): vol.All(cv.string, vol.Length(max=300))}),
        SupportsResponse.ONLY,
    )
    reg(SERVICE_MUSIC_STATUS, music_status, vol.Schema({}), SupportsResponse.ONLY)
    reg(
        SERVICE_MUSIC_SEARCH,
        music_search,
        vol.Schema(
            {
                vol.Required("query"): vol.All(cv.string, vol.Length(min=1, max=100)),
                vol.Optional("types"): vol.All(
                    cv.ensure_list,
                    [vol.In(["artist", "album", "track", "playlist", "radio"])],
                ),
                vol.Optional("library_only", default=False): cv.boolean,
                vol.Optional("limit", default=5): vol.All(
                    vol.Coerce(int), vol.Range(min=1, max=25)
                ),
            }
        ),
        SupportsResponse.ONLY,
    )
    reg(
        SERVICE_BRAIN,
        brain,
        vol.Schema({vol.Required("text"): vol.All(cv.string, vol.Length(max=300))}),
        SupportsResponse.ONLY,
    )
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
    reg(
        SERVICE_LOGIC,
        logic_service,
        vol.Schema(
            {
                vol.Required("action"): vol.In(
                    ["status", "explain", "context", "proposals", "climate", "mode"]
                ),
                vol.Optional("rule"): cv.string,
                vol.Optional("entity_id"): cv.entity_id,
                vol.Optional("mode"): vol.In(["off", "shadow"]),
            }
        ),
        SupportsResponse.ONLY,
    )
    reg(
        SERVICE_SHADOW,
        shadow_service,
        vol.Schema(
            {
                vol.Required("action"): vol.In(["status", "mode"]),
                vol.Optional("origin"): vol.In(["*", *shadow_mod.ORIGINS]),
                vol.Optional("mode"): vol.In(list(shadow_mod.MODES)),
            }
        ),
        SupportsResponse.ONLY,
    )
    reg(SERVICE_PLAN, plan_service, vol.Schema({}), SupportsResponse.ONLY)
    reg(SERVICE_MEMORY_BACKUP, backup_service, vol.Schema({}), SupportsResponse.ONLY)
    reg(SERVICE_NEWS, news_service, vol.Schema({}), SupportsResponse.ONLY)
    reg(SERVICE_REFS, refs_service, vol.Schema({}), SupportsResponse.ONLY)
    reg(
        SERVICE_NIGHT,
        night_service,
        vol.Schema(
            {
                vol.Optional("action", default="status"): vol.In(
                    ["status", "start", "end"]
                )
            }
        ),
        SupportsResponse.ONLY,
    )
    reg(
        SERVICE_TV_APP,
        tv_app_service,
        vol.Schema(
            {
                vol.Required("host"): str,
                vol.Optional("action", default="info"): vol.In(["info", "launch"]),
                vol.Optional("app_ids", default=[]): [str],
            }
        ),
        SupportsResponse.ONLY,
    )
    reg(
        SERVICE_REPORT_PREVIEW,
        report_preview_service,
        vol.Schema({}),
        SupportsResponse.ONLY,
    )
    reg(
        SERVICE_QUALITY,
        quality_service,
        vol.Schema(
            {
                vol.Optional("hours", default=24): vol.All(
                    vol.Coerce(float), vol.Range(min=1, max=168)
                ),
                vol.Optional("history", default=False): bool,
            }
        ),
        SupportsResponse.ONLY,
    )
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

    async def opencode_probe(call: ServiceCall) -> ServiceResponse:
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
        SERVICE_OPENCODE_MODELS,
        opencode_models,
        vol.Schema({}),
        SupportsResponse.ONLY,
    )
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
