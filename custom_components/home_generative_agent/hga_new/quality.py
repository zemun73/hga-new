"""
A scorecard for the brain: seven questions, each answered with counted facts.

Nothing here decides or acts. It reads what the audit trail, the memory, the
logic engine, the planner and the model router already count, and says plainly
what it cannot measure yet (``None``) instead of guessing.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta
from statistics import median
from typing import TYPE_CHECKING, Any

from .types import utcnow

if TYPE_CHECKING:
    from .runtime import HgaNewRuntime

GOOD = {"executed", "verified"}
BAD = {"failed", "verification_failed"}
MIN_ACTIONS_FOR_AGREEMENT = 10
UNHEARD_EXAMPLES = 20


def _rate(part: int, whole: int) -> float | None:
    return round(part / whole, 3) if whole else None


def _since(rows: list[dict[str, Any]], hours: float) -> list[dict[str, Any]]:
    cutoff = utcnow() - timedelta(hours=hours)
    out = []
    for r in rows:
        try:
            if datetime.fromisoformat(str(r.get("ts"))) >= cutoff:
                out.append(r)
        except ValueError:
            continue
    return out


def agreement(rows: list[dict[str, Any]], acted: int) -> dict[str, Any] | None:
    """Share of the brain's actions the user did not change back soon after."""
    corrections = sum(1 for r in rows if r.get("event") == "user_correction")
    if acted < MIN_ACTIONS_FOR_AGREEMENT:
        return None  # too few actions for a share to mean anything
    return {
        "actions": acted,
        "corrected_by_user": corrections,
        "share": round(1 - min(corrections, acted) / acted, 3),
    }


def decisions(rows: list[dict[str, Any]], rt: HgaNewRuntime) -> dict[str, Any]:
    """1. Do the decisions work out? (outcomes of what was decided)."""
    ev = Counter(r.get("event") for r in rows)
    ok = sum(ev[e] for e in GOOD)
    bad = sum(ev[e] for e in BAD)
    logic: dict[str, Any] = {}
    if rt.logic is not None:
        outs = Counter(d.outcome.value for d in rt.logic.last.values())
        logic = {
            "latest_outcomes": dict(outs),
            "unknown_share": _rate(outs.get("unknown", 0), sum(outs.values())),
            "passes": rt.logic.metrics.get("passes", 0),
        }
    return {
        "executed_ok": ok,
        "failed": bad,
        "success_rate": _rate(ok, ok + bad),
        "denied": ev["denied"],
        "awaiting_approval": ev["awaiting_approval"],
        "dry_run": ev["dry_run"],
        "denied_share": _rate(ev["denied"], ok + bad + ev["denied"]),
        "logic": logic,
        "agreement_with_the_user": agreement(rows, ok),
    }


def learning(rt: HgaNewRuntime) -> dict[str, Any]:
    """2. Does experience change anything? (facts learned, used, outdated)."""
    items = rt.memory.peek(["learned"])  # reading must not count as use
    stale = [i for i in items if "stale" in i.tags]
    used = [i for i in items if i.uses > 1]
    prefs = rt.memory.counts().get("preference", 0)
    return {
        "counts_only": "memories tagged 'learned'; 'used' = found by a lookup",
        "learned_facts": len(items),
        "stale": len(stale),
        "used_more_than_once": len(used),
        "used_share": _rate(len(used), len(items)),
        "preferences_and_corrections": prefs,
        "behaviour_changes": None,  # not counted yet: which decision used which fact
    }


def memory_use(rt: HgaNewRuntime) -> dict[str, Any]:
    """3. Does it find what it needs? (lookups and hits)."""
    s = rt.memory.stats
    return {
        "counted": "since the last restart",
        "lookups": s["recalls"],
        "found_something": s["hits"],
        "hit_rate": _rate(s["hits"], s["recalls"]),
        "counts": rt.memory.counts(),
    }


def context(rt: HgaNewRuntime) -> dict[str, Any]:
    """4. Does it understand the house? (knowledge and understood requests)."""
    rooms = len(rt.memory.peek(["house", "room"]))
    rel = len(rt.memory.peek(["house", "relation"]))
    orch = rt.orchestrator
    routed = sum(orch.routes.values()) if orch else 0
    unrouted = orch.unrouted if orch else 0
    heard: list[str] = []
    for r in reversed(rt.audit.records(limit=5000)):
        text = str(r.get("text") or "").strip()
        if r.get("event") == "orchestrator_unrouted" and text and text not in heard:
            heard.append(text)
        if len(heard) >= UNHEARD_EXAMPLES:
            break
    return {
        "rooms_known": rooms,
        "relations_and_rules_known": rel,
        "counted": "since the last restart",
        "requests_understood": routed,
        "requests_not_understood": unrouted,
        "understood_share": _rate(routed, routed + unrouted),
        "not_understood_examples": heard,
    }


def prediction(rt: HgaNewRuntime) -> dict[str, Any]:
    """5. Does it see trouble coming? (proposals made; hits not judged yet)."""
    pl = rt.planner
    if pl is None:
        return {"available": False}
    return {
        "routines_known": len(rt.memory.peek(["routine"])),
        "proposed": pl.stats["proposed"],
        "retired": pl.stats["retired"],
        "open_now": sum(p.state == "open" for p in pl.proposals.values()),
        "precision": None,  # needs the outcome of each proposal: not recorded yet
    }


def problem_solving(rows: list[dict[str, Any]], rt: HgaNewRuntime) -> dict[str, Any]:
    """6. Does it find, fix and check? (incidents and repairs)."""
    opened = [r for r in rows if r.get("event") == "incident_opened"]
    done = {r.get("key"): r for r in rows if r.get("event") == "incident_resolved"}
    minutes: list[float] = []
    for r in opened:
        end = done.get(r.get("key"))
        if end is None:
            continue
        try:
            a = datetime.fromisoformat(str(r["ts"]))
            b = datetime.fromisoformat(str(end["ts"]))
        except (KeyError, ValueError):
            continue
        minutes.append(max(0.0, (b - a).total_seconds() / 60))
    recoveries = gave_up = 0
    if rt.health is not None:
        for c in rt.health.checks.values():
            recoveries += c.recoveries
            gave_up += int(c.given_up)
    return {
        "incidents_opened": len(opened),
        "incidents_resolved": len(done),
        "median_minutes_to_resolve": round(median(minutes), 1) if minutes else None,
        "automatic_repairs": recoveries,
        "gave_up_on": gave_up,
        "root_cause_found_by_the_brain": None,  # no closed loop yet
    }


def efficiency(rows: list[dict[str, Any]], rt: HgaNewRuntime) -> dict[str, Any]:
    """7. What does it cost? (model calls, repeated and duplicate work)."""
    snap = rt.router.quota.snapshot()
    models = {
        k: {
            "requests": v["requests"],
            "failures": v["failures"],
            "rate_limited": v["rate_limited"],
            "tokens": v["tokens"],
        }
        for k, v in snap.items()
    }
    ev = Counter(r.get("event") for r in rows)
    logic_m = rt.logic.metrics if rt.logic else {}
    return {
        "model_requests_since_restart": sum(m["requests"] for m in models.values()),
        "models": models,
        "logic_model_calls": logic_m.get("llm_calls", 0),
        "repeated_decisions_suppressed": logic_m.get("repeats_suppressed", 0),
        "duplicate_calls_blocked": ev["duplicate"],
        "agent_runs_that_crashed": ev["orchestrator_failed"],
        "legacy_embedding_calls": None,  # the old path does not count them
    }


def build_report(rt: HgaNewRuntime, hours: float = 24.0) -> dict[str, Any]:
    """Return the seven answers for the last ``hours`` (counters: since restart)."""
    rows = _since(rt.audit.records(limit=5000), hours)
    return {
        "window_hours": hours,
        "audit_records": len(rows),
        "note": "None = cannot be measured yet; counters marked 'since restart' reset",
        "1_decisions": decisions(rows, rt),
        "2_learning": learning(rt),
        "3_memory": memory_use(rt),
        "4_context": context(rt),
        "5_prediction": prediction(rt),
        "6_problem_solving": problem_solving(rows, rt),
        "7_efficiency": efficiency(rows, rt),
    }


def daily_key(day: str) -> str:
    """Memory key of the scorecard of one day."""
    return f"quality-{day}"
