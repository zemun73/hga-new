"""The background work: the task queue, health, self tests and daily chores."""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any

from . import quality
from .health import HealthSupervisor, Readiness
from .health.components import build_checks
from .iceman import IcemanTask
from .memory import (
    mine_routines,
)
from .services import (
    GRACE_MODES,
)
from .tasks import Incident, IncidentManager, Task, TaskEngine
from .types import AgentIdentity, PermissionLevel, ToolCall, new_task_id, utcnow

if TYPE_CHECKING:
    from homeassistant.config_entries import ConfigEntry
    from homeassistant.core import HomeAssistant

    from .runtime import HgaNewRuntime

LOGGER = logging.getLogger(__name__)
ENV_GRACE_S = 900
HEALTH_EVERY_S = 60.0
HEALTH_STALE_S = 300.0
SELF_TEST_EVERY_S = 600.0
CANARY_ENTITY = "light.hga_canary_never_exists"


async def start_tasks(
    hass: HomeAssistant, entry: ConfigEntry, runtime: HgaNewRuntime
) -> None:
    """Build the task engine: handlers for the agents, probes, recovery."""

    async def announce(inc: Incident) -> None:
        await runtime.gateway.async_execute(
            AgentIdentity("watchdog", PermissionLevel.CONTROLLED_EXECUTION),
            ToolCall(
                "persistent_notification",
                "create",
                [],
                {
                    "notification_id": f"hga_new_incident_{inc.key}"[:60],
                    "title": f"HGA NEW - {inc.title}",
                    "message": inc.detail or inc.title,
                },
                task_id=new_task_id(),
                reason=f"incident {inc.key}",
            ),
        )

    incidents = IncidentManager(runtime.audit, notify=announce)
    engine = TaskEngine(hass, runtime.audit, incidents)
    runtime.tasks = engine

    async def brain(task: Task) -> dict[str, Any]:
        if runtime.orchestrator is None:
            msg = "orchestrator is not running"
            raise RuntimeError(msg)
        reply = await runtime.orchestrator.handle_request(
            str(task.payload.get("text", "")), source="task"
        )
        return {"handled": reply.handled, "agent": reply.agent, "reply": reply.text}

    async def environment(_: Task) -> dict[str, Any]:
        if runtime.environment is None:
            msg = "environment engine is not configured"
            raise RuntimeError(msg)
        return (await runtime.environment.async_evaluate(act=True)).as_dict()

    async def iceman(task: Task) -> dict[str, Any]:
        goal = str(task.payload.get("goal", "")).strip()
        entities = [str(e) for e in task.payload.get("entity_ids") or []]
        if not goal or not entities:
            msg = "iceman tasks need a goal and entity_ids"
            raise ValueError(msg)
        res = await runtime.agent.async_run(IcemanTask(goal, entities, task_id=task.id))
        return {"status": res.status.value, "summary": res.summary, "error": res.error}

    engine.handlers.update(
        {"brain": brain, "environment": environment, "iceman": iceman}
    )

    def environment_probe() -> str | None:
        env = runtime.environment
        if env is None or time.time() - engine._started_at < ENV_GRACE_S:  # noqa: SLF001
            return None
        return None if env.last is not None else "the environment engine has no reading"

    engine.probes["environment"] = environment_probe
    await engine.async_load()
    engine.start()
    entry.async_on_unload(engine.stop)


def start_health(
    hass: HomeAssistant,
    entry: ConfigEntry,
    runtime: HgaNewRuntime,
    grace_mode: str | None = None,
) -> None:
    """Build the Health Supervisor and run it every minute through the engine."""
    engine = runtime.tasks
    if engine is None:
        return
    supervisor = HealthSupervisor(runtime.audit, engine.incidents)
    ready = Readiness(hass)
    entry.async_on_unload(ready.close)
    supervisor.readiness = ready
    if grace_mode in GRACE_MODES:
        supervisor.grace_mode = grace_mode
    runtime.grace_mode = supervisor.grace_mode
    for check in build_checks(hass, runtime, ready):
        supervisor.register(check)
    ready.watch(_sensor_ids(runtime))
    runtime.health = supervisor
    # The loops that run all the time tell the supervisor they are alive.
    engine.on_beat = lambda: supervisor.beat("task_engine")
    if runtime.environment is not None:
        runtime.environment.listeners.append(lambda: supervisor.beat("environment"))

    async def health(_: Task) -> dict[str, Any]:
        await _self_tests(runtime)
        report = await supervisor.run_once()
        return {"status": report["status"], "score": report["score"]}

    engine.handlers["health"] = health
    engine.probes["health_supervisor"] = lambda: supervisor.stale(HEALTH_STALE_S)
    engine.schedule("health", HEALTH_EVERY_S, "health")


async def _self_tests(runtime: HgaNewRuntime) -> None:
    """
    Every ten minutes: ask the Gateway for a call it must refuse, list MCP.

    The canary only *asks* (``async_authorize`` changes nothing): a read-only
    identity that wants to switch a light on has to be refused. If it is not,
    the safety layer is broken and that is reported at once.
    """
    now = time.time()
    if now - runtime.canary.get("at", 0.0) < SELF_TEST_EVERY_S:
        return
    runtime.canary = {"at": now, "ok": False, "detail": "no answer"}
    try:
        verdict = await runtime.gateway.async_authorize(
            AgentIdentity("health-canary", PermissionLevel.READ_ONLY),
            ToolCall("light", "turn_on", [CANARY_ENTITY], reason="health canary"),
        )
        ok = not verdict.allowed
        runtime.canary.update(
            ok=ok, detail="" if ok else "a read-only identity was allowed"
        )
    except Exception as err:  # noqa: BLE001 - a broken gateway is the finding
        runtime.canary.update(ok=False, detail=f"gateway raised {err!r}"[:200])
    _daily_scorecard(runtime)
    _daily_routines(runtime)
    await _daily_backup(runtime)
    if runtime.mcp is not None:
        try:
            await runtime.mcp.servers()
        except Exception:
            LOGGER.exception("MCP listing failed")


async def _daily_backup(runtime: HgaNewRuntime) -> None:
    """Once a day, write a copy of the memory (a new file, nothing is removed)."""
    backup = getattr(runtime, "backup", None)
    if backup is None:
        return
    day = utcnow().date().isoformat()
    if runtime.backup_day == day:
        return
    runtime.backup_day = day
    try:
        result = await backup()
    except OSError:
        LOGGER.exception("Memory backup failed")
        runtime.audit.record("memory_backup_failed")
        return
    runtime.audit.record("memory_backup", items=result["items"], file=result["file"])


def _daily_routines(runtime: HgaNewRuntime) -> None:
    """Once a day, read the habits out of what was observed (knowledge only)."""
    if getattr(runtime, "memory", None) is None:
        return
    day = utcnow().date().isoformat()
    if runtime.routines_day == day:
        return
    runtime.routines_day = day
    found = mine_routines(runtime.memory)
    if found:
        runtime.audit.record("routines_mined", routines=found)


def _daily_scorecard(runtime: HgaNewRuntime) -> None:
    """Keep one short scorecard per day, so the trend can be read later."""
    if getattr(runtime, "memory", None) is None:
        return
    day = utcnow().date().isoformat()
    key = quality.daily_key(day)
    if any(f"key:{key}" in i.tags for i in runtime.memory.peek(["quality"])):
        return
    rep = quality.build_report(runtime, 24.0)
    summary = {
        "success_rate": rep["1_decisions"]["success_rate"],
        "learned_facts": rep["2_learning"]["learned_facts"],
        "memory_hit_rate": rep["3_memory"]["hit_rate"],
        "understood_share": rep["4_context"]["understood_share"],
        "proposals": rep["5_prediction"].get("proposed"),
        "incidents": rep["6_problem_solving"]["incidents_opened"],
        "model_requests": rep["7_efficiency"]["model_requests_since_restart"],
        "repeats_suppressed": rep["7_efficiency"]["repeated_decisions_suppressed"],
    }
    runtime.memory.remember(
        "semantic",
        f"Ocena kvaliteta mozga za {day}",
        source="quality",
        tags=["quality"],
        data={"day": day, "summary": summary},
        confidence=1.0,
        key=key,
    )


def _sensor_ids(runtime: HgaNewRuntime) -> list[str]:
    env = runtime.environment
    if env is None:
        return []
    e = env.entities
    return [x for x in (e.pm25, e.temperature, e.humidity, e.purifier) if x]
