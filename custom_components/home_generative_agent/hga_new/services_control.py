"""What the user tells the brain to do: run, approve, stop, modes and rules."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import voluptuous as vol
from homeassistant.core import SupportsResponse
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import config_validation as cv
from homeassistant.helpers.aiohttp_client import async_get_clientsession

from . import shadow as shadow_mod
from . import tvapp
from .config import (
    SERVICE_APPROVE,
    SERVICE_BRAIN,
    SERVICE_ENVIRONMENT,
    SERVICE_ICEMAN_RUN,
    SERVICE_KILL_SWITCH,
    SERVICE_LOGIC,
    SERVICE_NIGHT,
    SERVICE_REJECT,
    SERVICE_RULES,
    SERVICE_SCENE,
    SERVICE_SET_MODE,
    SERVICE_SHADOW,
    SERVICE_STATUS,
    SERVICE_TV_APP,
)
from .environment.policy import RULES_SOURCE, AirPolicy
from .iceman import IcemanResult, IcemanTask
from .logic import automations_for
from .memory import (
    learned_notes,
    suggestion_key,
)
from .scenes import DEFAULT_SCENE_LAMPS, asked_for_scene, lamp_candidates
from .types import PermissionLevel

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.core import HomeAssistant, ServiceCall, ServiceResponse

    from .runtime import HgaNewRuntime
from .services_common import _require_admin, remember_rules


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


def register(  # noqa: PLR0915, C901 - one handler per service
    hass: HomeAssistant, runtime: Callable[[], HgaNewRuntime], reg: Callable[..., None]
) -> None:
    """Register the services of this group."""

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

    async def scene(call: ServiceCall) -> ServiceResponse:
        rt = runtime()
        mgr = rt.scenes
        if mgr is None:
            msg = "HGA NEW scenes are not ready."
            raise HomeAssistantError(msg)
        if call.data["action"] == "restore":
            out = await mgr.async_restore()
        else:
            said = rt.orchestrator.last_unrouted if rt.orchestrator else None
            if not asked_for_scene(said, time.monotonic()):
                rt.audit.record(
                    "scene_not_asked",
                    request=call.data["request"][:120],
                    said=said[0][:120] if said else None,
                )
                return {
                    "status": "failed",
                    "summary": "the sentence did not ask for a scene",
                    "changed": [],
                }
            ids = list(call.data.get("entity_id") or [])
            if not ids:
                ids = list(DEFAULT_SCENE_LAMPS)
            out = await mgr.async_apply(
                call.data["request"], lamp_candidates(ids), call.data.get("language")
            )
        rt.notify()
        return out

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

    reg(
        SERVICE_APPROVE,
        approve,
        vol.Schema({vol.Required("call_id"): cv.string}),
        SupportsResponse.OPTIONAL,
    )

    async def reject(call: ServiceCall) -> None:
        rt = runtime()
        user = await _require_admin(hass, call, SERVICE_REJECT)
        _remember_decision(rt, call.data["call_id"], approved=False, by=user)
        if not rt.gateway.reject(call.data["call_id"], user):
            msg = "No pending call with that id."
            raise HomeAssistantError(msg)
        rt.notify()

    reg(SERVICE_REJECT, reject, vol.Schema({vol.Required("call_id"): cv.string}))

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

    reg(SERVICE_KILL_SWITCH, kill_switch, vol.Schema({vol.Required("on"): cv.boolean}))

    async def set_mode(call: ServiceCall) -> None:
        rt = runtime()
        execute = call.data["mode"] == "execute"
        if execute:
            await _require_admin(hass, call, f"{SERVICE_SET_MODE} execute")
        rt.gateway.set_execute(execute)
        await rt.async_save_state()
        rt.notify()

    reg(
        SERVICE_SET_MODE,
        set_mode,
        vol.Schema({vol.Required("mode"): vol.In(["observe", "execute"])}),
    )

    async def status(_: ServiceCall) -> ServiceResponse:
        return runtime().status()

    reg(SERVICE_STATUS, status, vol.Schema({}), SupportsResponse.ONLY)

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

    reg(
        SERVICE_BRAIN,
        brain,
        vol.Schema({vol.Required("text"): vol.All(cv.string, vol.Length(max=300))}),
        SupportsResponse.ONLY,
    )

    async def environment(call: ServiceCall) -> ServiceResponse:
        rt = runtime()
        if rt.environment is None:
            msg = "No air-quality entities are set in HGA NEW."
            raise HomeAssistantError(msg)
        decision = await rt.environment.async_evaluate(act=call.data["act"])
        return decision.as_dict()

    reg(
        SERVICE_ENVIRONMENT,
        environment,
        vol.Schema({vol.Optional("act", default=False): cv.boolean}),
        SupportsResponse.ONLY,
    )

    async def rules(call: ServiceCall) -> dict[str, Any]:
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

    async def tv_app_service(call: ServiceCall) -> dict[str, Any]:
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

    async def logic_service(call: ServiceCall) -> dict[str, Any]:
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
