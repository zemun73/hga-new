"""The checks and repairs for HGA NEW's own components."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from ...agent.memory_fallback import SEARCH_STATS, semantic_search_down  # noqa: TID252
from .readiness import Kind, Readiness, classify_sensor
from .supervisor import Check, CheckResult, Level

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from ..runtime import HgaNewRuntime  # noqa: TID252

_UNREADABLE = {"unavailable", "unknown", None}
ENV_GRACE_S = 900.0
HEARTBEAT_S = 300.0  # the engine and the environment loop beat about every minute


def build_checks(
    hass: HomeAssistant, rt: HgaNewRuntime, ready: Readiness | None = None
) -> list[Check]:
    """Return a check for every component this runtime really has."""
    started = time.time()
    checks: list[Check] = [
        Check("home_assistant", lambda: _ha_probe(hass)),
        Check("memory", lambda: _memory_probe(rt), recover=lambda: _memory_fix(rt)),
        Check("models", lambda: _models_probe(rt), recover=lambda: _models_fix(rt)),
        Check("semantic_memory", _semantic_memory_probe),
    ]
    if getattr(rt, "gateway", None) is not None:
        checks.append(Check("notifications", lambda: _notifications_probe(rt)))
    engine = rt.tasks
    if engine is not None:
        checks.append(
            Check(
                "task_engine",
                lambda: _engine_probe(rt),
                recover=lambda: _engine_fix(rt),
                heartbeat_s=HEARTBEAT_S,
            )
        )
    env = rt.environment
    if env is not None:
        checks.append(
            Check(
                "environment",
                lambda: _env_probe(rt, started),
                recover=lambda: _env_fix(rt),
                heartbeat_s=HEARTBEAT_S,
            )
        )
        checks.append(
            Check(
                "sensors",
                lambda: _sensors_probe(hass, rt),
                candidate=(
                    (lambda: _sensors_candidate(hass, rt, ready)) if ready else None
                ),
                candidate_confirm=3,
            )
        )
    if hasattr(rt, "canary"):
        checks.append(Check("gateway", lambda: _gateway_probe(rt)))
    if getattr(rt, "orchestrator", None) is not None:
        checks.append(Check("agents", lambda: _agents_probe(rt)))
    if getattr(rt, "mcp", None) is not None:
        checks.append(
            Check("mcp", lambda: _mcp_probe(rt), recover=lambda: _mcp_fix(rt))
        )
    if rt.music_adapter is not None:
        checks.append(
            Check("music", lambda: _music_probe(rt), recover=lambda: _music_fix(rt))
        )
    return checks


def _ha_probe(hass: HomeAssistant) -> CheckResult:
    if not hass.is_running:
        return CheckResult(Level.DEGRADED, "Home Assistant is not fully running")
    return CheckResult()


def _memory_probe(rt: HgaNewRuntime) -> CheckResult:
    counts = rt.memory.counts()
    if not isinstance(counts, dict):
        return CheckResult(Level.FAILING, "memory did not answer")
    return CheckResult()


def _semantic_memory_probe() -> CheckResult:
    """Say so when the last memory searches all fell back to keywords."""
    if semantic_search_down():
        streak = int(SEARCH_STATS["streak"])
        return CheckResult(
            Level.DEGRADED,
            f"semantic memory search is down: the last {streak} searches used "
            "keywords (embedding provider unavailable or its quota is used up)",
        )
    return CheckResult()


def _notifications_probe(rt: HgaNewRuntime) -> CheckResult:
    """Say so when a message could not be delivered and none went through since."""
    failed = getattr(rt.gateway, "undelivered", None)
    if not failed:
        return CheckResult()
    what = "; ".join(f"{k}: {v}" for k, v in list(failed.items())[:3])
    return CheckResult(Level.DEGRADED, f"messages are not delivered ({what})"[:300])


def _models_probe(rt: HgaNewRuntime) -> CheckResult:
    snap = rt.router.quota.snapshot()
    if not snap:
        return CheckResult()
    down = [k for k, v in snap.items() if not v["available"]]
    if len(down) == len(snap):
        why = "; ".join(
            f"{k}: {snap[k]['disabled_reason'] or 'cooling down'}" for k in down
        )
        return CheckResult(Level.FAILING, f"no model is available ({why})")
    if down:
        return CheckResult(Level.DEGRADED, f"unavailable: {', '.join(down)}")
    return CheckResult()


async def _models_fix(rt: HgaNewRuntime) -> str:
    """Give a model that was switched off one more chance."""
    snap = rt.router.quota.snapshot()
    tried = [k for k, v in snap.items() if v["disabled_reason"]]
    for key in tried:
        rt.router.quota.enable(key)
    return f"re-enabled {', '.join(tried)}" if tried else "nothing to re-enable"


def _engine_probe(rt: HgaNewRuntime) -> CheckResult:
    eng = rt.tasks
    if eng is None:
        return CheckResult(Level.FAILING, "task engine is missing")
    alive = sum(not t.done() for t in eng._worker_tasks.values())  # noqa: SLF001
    if alive == 0:
        return CheckResult(Level.FAILING, "no worker is alive")
    if alive < eng.workers:
        return CheckResult(Level.DEGRADED, f"{alive}/{eng.workers} workers alive")
    stuck = eng.incidents.incidents.get("queue:stuck")
    if stuck is not None and stuck.open:
        return CheckResult(Level.DEGRADED, "ready tasks are not being picked up")
    return CheckResult()


async def _engine_fix(rt: HgaNewRuntime) -> str:
    eng = rt.tasks
    if eng is None:
        msg = "task engine is missing"
        raise RuntimeError(msg)
    await eng.maintenance_once()  # the watchdog restarts dead workers
    return "ran the watchdog"


def _env_probe(rt: HgaNewRuntime, started: float) -> CheckResult:
    env = rt.environment
    if env is None or time.time() - started < ENV_GRACE_S:
        return CheckResult()
    if env.last is None:
        return CheckResult(Level.DEGRADED, "the environment engine has no reading")
    return CheckResult()


async def _env_fix(rt: HgaNewRuntime) -> str:
    env = rt.environment
    if env is None:
        msg = "no environment engine"
        raise RuntimeError(msg)
    decision = await env.async_evaluate(act=False)
    return f"re-evaluated ({decision.control})"


def _sensors_probe(hass: HomeAssistant, rt: HgaNewRuntime) -> CheckResult:
    env = rt.environment
    if env is None:
        return CheckResult()
    wanted = {
        "pm25": env.entities.pm25,
        "temperature": env.entities.temperature,
        "humidity": env.entities.humidity,
        "purifier": env.entities.purifier,
    }
    bad = []
    for role, eid in wanted.items():
        if not eid:
            continue
        st = hass.states.get(eid)
        if st is None or st.state in _UNREADABLE:
            bad.append(f"{role} ({eid})")
    if bad:
        return CheckResult(Level.DEGRADED, "cannot read " + ", ".join(bad))
    return CheckResult()


def _sensor_roles(rt: HgaNewRuntime) -> dict[str, str]:
    """Return ``entity_id -> role`` for the sensors the environment engine reads."""
    env = rt.environment
    if env is None:
        return {}
    wanted = {
        "pm25": env.entities.pm25,
        "temperature": env.entities.temperature,
        "humidity": env.entities.humidity,
        "purifier": env.entities.purifier,
    }
    return {eid: role for role, eid in wanted.items() if eid}


def _sensors_candidate(
    hass: HomeAssistant, rt: HgaNewRuntime, ready: Readiness
) -> CheckResult:
    """Judge the sensors with the start-up grace and the cause of each gap."""
    findings: list[str] = []
    urgent = False
    for eid, role in _sensor_roles(rt).items():
        verdict = classify_sensor(hass, eid, role, ready)
        if verdict.is_finding:
            findings.append(f"{role} ({eid}): {verdict.kind.value}, {verdict.detail}")
            urgent = urgent or verdict.kind is Kind.IMPLAUSIBLE
    if findings:
        return CheckResult(Level.DEGRADED, "; ".join(findings), urgent=urgent)
    return CheckResult()


def _gateway_probe(rt: HgaNewRuntime) -> CheckResult:
    """Read the canary: the Gateway must still refuse what it must refuse."""
    canary = rt.canary
    if not canary:
        return CheckResult()  # not run yet
    if canary.get("ok"):
        return CheckResult()
    return CheckResult(
        Level.FAILING, f"gateway canary failed: {canary.get('detail', '')}", urgent=True
    )


def _agents_probe(rt: HgaNewRuntime) -> CheckResult:
    orch = rt.orchestrator
    failing = orch.failing_agents() if orch is not None else {}
    if failing:
        return CheckResult(
            Level.DEGRADED,
            "repeated failures: " + ", ".join(sorted(failing)),
        )
    return CheckResult()


def _mcp_probe(rt: HgaNewRuntime) -> CheckResult:
    mcp = rt.mcp
    if mcp is None or not mcp.checked_at:
        return CheckResult()  # not listed yet
    if mcp.errors:
        return CheckResult(
            Level.DEGRADED,
            "MCP server error: "
            + "; ".join(f"{k}: {v}" for k, v in sorted(mcp.errors.items())),
        )
    return CheckResult()


async def _mcp_fix(rt: HgaNewRuntime) -> str:
    if rt.mcp is None:
        msg = "no MCP manager"
        raise RuntimeError(msg)
    servers = await rt.mcp.servers()
    bad = [s.api_id for s in servers if s.error]
    if bad:
        msg = f"still failing: {', '.join(bad)}"
        raise RuntimeError(msg)
    return f"{len(servers)} servers answer"


def _music_probe(rt: HgaNewRuntime) -> CheckResult:
    adapter = rt.music_adapter
    if adapter is None:
        return CheckResult()
    try:
        players = adapter.players()
    except Exception as err:  # noqa: BLE001
        return CheckResult(Level.DEGRADED, f"music players unreadable: {err}")
    if players and not any(p.available for p in players):
        return CheckResult(Level.DEGRADED, "every music player is unavailable")
    return CheckResult()


async def _memory_fix(rt: HgaNewRuntime) -> str:
    """Write the memory to disk now, so nothing waits in the delayed save."""
    return f"wrote {await rt.memory.async_flush()} memories to disk"


async def _music_fix(rt: HgaNewRuntime) -> str:
    """Find the Music Assistant entry again (it may have been reloaded)."""
    adapter = rt.music_adapter
    if adapter is None:
        msg = "no music adapter"
        raise RuntimeError(msg)
    adapter.forget_entry()
    entry = adapter.entry_id()  # raises when Music Assistant is not loaded
    return f"found Music Assistant entry {entry[:8]}"
