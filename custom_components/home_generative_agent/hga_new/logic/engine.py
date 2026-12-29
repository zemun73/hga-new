"""
Logic Engine: deterministic decisions about devices, with no language model.

It reads Home Assistant states, drops readings it cannot trust, applies the
registered rules, and says what it would do and why. It is part of the
existing brain, not a second one: physical actions go through the Tool Gateway
(shadow mode only asks it what it *would* do), results are learned by the
existing ledger, repeated suggestions are throttled by the existing
SuggestionTracker and everything it remembers goes into the existing memory.

What it never does: call a model (there is no model in this module), call a
Home Assistant service itself, take over an automation that already manages a
device, or treat a memory, a learned note or a proposal as permission. Iceman
is for what rules cannot settle (conflicts, situations no rule judges); it may
propose rules, which wait as proposals and change nothing.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from homeassistant.core import EventStateChangedData, callback
from homeassistant.helpers.event import async_call_later, async_track_state_change_event

from ..types import (  # noqa: TID252
    AgentIdentity,
    ExecutionOutcome,
    PermissionLevel,
    ToolCall,
    new_task_id,
)
from .context import AutomationInfo, automations_for
from .rules import Rule, blocking, collect

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable

    from homeassistant.core import Event, HomeAssistant

    from ..gateway import AuditLog, ToolGateway  # noqa: TID252
    from ..memory import MemoryStore  # noqa: TID252
    from ..memory.suggestions import SuggestionTracker  # noqa: TID252

LOGGER = logging.getLogger(__name__)
AGENT = AgentIdentity("logic", PermissionLevel.CONTROLLED_EXECUTION)
MODES = ("off", "shadow", "enforce")
REPEAT_TTL_S = 600.0
_LATENCIES = 200


class Outcome(StrEnum):
    """What the engine concluded for one rule."""

    NO_ACTION = "no_action"
    WAITING = "waiting"  # true, but not for long enough yet
    UNKNOWN = "unknown"  # cannot decide: bad sensors or the rule cannot tell
    DEFERRED = "deferred"  # an automation already manages the target
    NOT_OWNED = "not_owned"  # the brain does not own this device
    COOLDOWN = "cooldown"
    CONFLICT = "conflict"
    WOULD_ACT = "would_act"  # shadow: the Gateway would let it through
    BLOCKED = "blocked"  # the Gateway would (or did) refuse it
    ACTED = "acted"
    FAILED = "failed"


_NOTABLE = {
    Outcome.UNKNOWN,
    Outcome.DEFERRED,
    Outcome.CONFLICT,
    Outcome.WOULD_ACT,
    Outcome.BLOCKED,
    Outcome.ACTED,
    Outcome.FAILED,
}


@dataclass(slots=True)
class LogicDecision:
    """One rule, one evaluation: the outcome and every reason for it."""

    rule_id: str
    outcome: Outcome = Outcome.NO_ACTION
    reasons: list[str] = field(default_factory=list)
    facts: list[str] = field(default_factory=list)
    automations: list[dict[str, Any]] = field(default_factory=list)
    action: str | None = None
    detail: str = ""
    latency_ms: float = 0.0
    ts: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dict."""
        return {
            "rule": self.rule_id,
            "outcome": self.outcome.value,
            "reasons": list(self.reasons),
            "facts": list(self.facts),
            "automations": list(self.automations),
            "action": self.action,
            "detail": self.detail,
            "latency_ms": round(self.latency_ms, 3),
        }


@dataclass(frozen=True, slots=True)
class Escalation:
    """A case for Iceman: what rules could not settle."""

    kind: str  # conflict | unknown_situation
    rule_ids: tuple[str, ...]
    entity_ids: tuple[str, ...]
    summary: str


class LogicEngine:
    """Evaluates rules when their inputs change; decides, records, never guesses."""

    def __init__(  # noqa: PLR0913
        self,
        hass: HomeAssistant,
        gateway: ToolGateway,
        audit: AuditLog,
        *,
        memory: MemoryStore | None = None,
        suggestions: SuggestionTracker | None = None,
        mode: str = "shadow",
        allow_enforce: bool = False,
        debounce_s: float = 0.5,
        escalate: Callable[[Escalation], Awaitable[None]] | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
        perf: Callable[[], float] = time.perf_counter,
    ) -> None:
        """``allow_enforce`` is False unless the integration explicitly sets it."""
        self._hass = hass
        self._gw = gateway
        self._audit = audit
        self.memory = memory
        self.suggestions = suggestions
        self._allow_enforce = allow_enforce
        self.mode = "shadow"
        self.set_mode(mode)
        self._debounce_s = debounce_s
        self._escalate = escalate
        self._clock = clock
        self._wall = wall
        self._perf = perf
        self._rules: dict[str, Rule] = {}
        self._by_entity: dict[str, set[str]] = {}
        self._true_since: dict[str, float] = {}
        self._last_acted: dict[str, float] = {}
        self._recorded: dict[str, tuple[tuple[Any, ...], float]] = {}
        self._seen: dict[str, float] = {}
        self._pending: set[str] = set()
        self._lock = asyncio.Lock()
        self._unsub_state: Callable[[], None] | None = None
        self._flush_handle: Callable[[], None] | None = None
        self._recheck_handle: Callable[[], None] | None = None
        self._started = False
        self.last: dict[str, LogicDecision] = {}
        self.escalations: deque[dict[str, Any]] = deque(maxlen=20)
        self.listeners: list[Callable[[], None]] = []
        self._lat: deque[float] = deque(maxlen=_LATENCIES)
        self.metrics: dict[str, Any] = {
            "events": 0,
            "events_deduped": 0,
            "passes": 0,
            "rules_evaluated": 0,
            "decisions_recorded": 0,
            "repeats_suppressed": 0,
            "cpu_s": 0.0,
            "llm_calls": 0,  # always 0: this module has no access to a model
        }

    # -- configuration ---------------------------------------------------

    def set_mode(self, mode: str) -> None:
        """Set off, shadow or enforce (enforce only if the integration allowed it)."""
        if mode not in MODES:
            msg = f"mode must be one of {MODES}"
            raise ValueError(msg)
        if mode == "enforce" and not self._allow_enforce:
            msg = "enforce is not enabled for the logic engine"
            raise ValueError(msg)
        self.mode = mode

    def register(self, rule: Rule) -> None:
        """Add (or replace) a rule."""
        self._rules[rule.id] = rule
        self._index()

    def unregister(self, rule_id: str) -> None:
        """Remove a rule and what is remembered about it."""
        self._rules.pop(rule_id, None)
        for d in (self._true_since, self._last_acted, self.last, self._recorded):
            d.pop(rule_id, None)  # type: ignore[attr-defined]
        self._index()

    @property
    def rules(self) -> list[Rule]:
        """Return the registered rules."""
        return list(self._rules.values())

    def _index(self) -> None:
        self._by_entity = {}
        for rule in self._rules.values():
            for e in rule.entities():
                self._by_entity.setdefault(e, set()).add(rule.id)
        if self._started:
            self._subscribe()

    def _subscribe(self) -> None:
        if self._unsub_state is not None:
            self._unsub_state()
            self._unsub_state = None
        if self._by_entity:
            self._unsub_state = async_track_state_change_event(
                self._hass, list(self._by_entity), self._on_event
            )

    # -- lifecycle ---------------------------------------------------------

    def async_start(self) -> None:
        """Listen for changes of the rules' inputs (no fixed polling loop)."""
        self._started = True
        self._subscribe()
        if self._rules:
            self._pending.update(self._rules)
            self._schedule_flush()

    def async_stop(self) -> None:
        """Cancel the listeners and timers."""
        self._started = False
        for name in ("_unsub_state", "_flush_handle", "_recheck_handle"):
            fn = getattr(self, name)
            if fn is not None:
                fn()
                setattr(self, name, None)

    @callback
    def _on_event(self, event: Event[EventStateChangedData]) -> None:
        """Queue the rules that read this entity; the same event counts once."""
        eid = event.data.get("entity_id", "")
        new = event.data.get("new_state")
        stamp = new.last_updated.timestamp() if new is not None else self._wall()
        self.metrics["events"] += 1
        if self._seen.get(eid) == stamp:
            self.metrics["events_deduped"] += 1
            return
        self._seen[eid] = stamp
        self._pending.update(self._by_entity.get(eid, ()))
        self._schedule_flush()

    def _schedule_flush(self) -> None:
        if self._flush_handle is not None or not self._started:
            return

        async def _go(_: Any) -> None:
            self._flush_handle = None
            await self.async_process_pending()

        self._flush_handle = async_call_later(self._hass, self._debounce_s, _go)

    def _schedule_recheck(self, delay: float) -> None:
        """Look again in ``delay`` s (a dwell timer, or a sensor about to go stale)."""
        if not self._started:
            return
        if self._recheck_handle is not None:
            self._recheck_handle()

        async def _go(_: Any) -> None:
            self._recheck_handle = None
            self._pending.update(self._rules)
            await self.async_process_pending()

        self._recheck_handle = async_call_later(self._hass, max(1.0, delay), _go)

    async def async_process_pending(self) -> list[LogicDecision]:
        """Evaluate the queued rules once (events that arrived together = one pass)."""
        ids = sorted(self._pending)
        self._pending.clear()
        return await self.async_evaluate(ids) if ids else []

    # -- evaluation ----------------------------------------------------------

    async def async_evaluate(
        self, rule_ids: Iterable[str] | None = None
    ) -> list[LogicDecision]:
        """Evaluate rules, settle conflicts, dispatch, record. Returns decisions."""
        if self.mode == "off":
            return []
        async with self._lock:
            t0, c0 = self._perf(), time.process_time()
            now_c, now_w = self._clock(), self._wall()
            chosen = [
                self._rules[i]
                for i in (rule_ids or list(self._rules))
                if i in self._rules
            ]
            decisions: dict[str, LogicDecision] = {}
            for rule in chosen:
                r0 = self._perf()
                d = self._evaluate_rule(rule, now_c, now_w)
                d.latency_ms = (self._perf() - r0) * 1000
                d.ts = now_w
                decisions[rule.id] = d
            self._resolve_conflicts(decisions)
            for rule in chosen:
                d = decisions[rule.id]
                if d.outcome is Outcome.WOULD_ACT:
                    await self._dispatch(rule, d, now_c)
            for rule in chosen:
                self._record(decisions[rule.id])
            await self._escalations(decisions)
            self.metrics["passes"] += 1
            self.metrics["rules_evaluated"] += len(chosen)
            self.metrics["cpu_s"] = round(
                self.metrics["cpu_s"] + (time.process_time() - c0), 6
            )
            self._lat.append((self._perf() - t0) * 1000)
            self._plan_recheck(now_c)
        for listener in list(self.listeners):
            listener()
        return [decisions[r.id] for r in chosen]

    def _evaluate_rule(  # noqa: PLR0911
        self, rule: Rule, now_c: float, now_w: float
    ) -> LogicDecision:
        d = LogicDecision(rule.id)
        facts = collect(self._hass, rule, now=now_w)
        d.facts = facts.summary()
        bad = blocking(rule, facts)
        if bad:
            self._true_since.pop(rule.id, None)
            d.outcome = Outcome.UNKNOWN
            d.reasons = ["ne mogu da odlučim, senzori nisu pouzdani", *bad]
            return d
        try:
            verdict = rule.when(facts)
        except Exception:  # a broken rule must not take the others down
            LOGGER.exception("logic rule %s raised", rule.id)
            d.outcome = Outcome.UNKNOWN
            d.reasons = ["greška u pravilu"]
            return d
        if verdict is None:
            self._true_since.pop(rule.id, None)
            d.outcome = Outcome.UNKNOWN
            d.reasons = ["pravilo ne ume da proceni ovu situaciju"]
            d.detail = "unknown_situation"
            return d
        if not verdict:
            self._true_since.pop(rule.id, None)
            d.reasons = ["uslov ne važi"]
            return d
        since = self._true_since.setdefault(rule.id, now_c)
        held = now_c - since
        if held < rule.hold_s:
            d.outcome = Outcome.WAITING
            d.reasons = [f"uslov važi {held:.0f} s od potrebnih {rule.hold_s:.0f} s"]
            return d
        if rule.action is None:
            d.reasons = ["uslov važi (pravilo samo posmatra)"]
            return d
        act = rule.action
        d.action = f"{act.domain}.{act.service} {', '.join(act.entity_ids)}"
        if rule.ownership_flag:
            flag = self._hass.states.get(rule.ownership_flag)
            if flag is None or flag.state != "on":
                d.outcome = Outcome.NOT_OWNED
                d.reasons = [f"{rule.ownership_flag} nije uključen: samo preporuka"]
                return d
        deferred = self._automation_context(rule, now_w, d)
        if deferred:
            d.outcome = Outcome.DEFERRED
            d.reasons = deferred
            return d
        if self._already_there(act.service, act.entity_ids):
            d.reasons = ["uređaji su već u traženom stanju"]
            return d
        last = self._last_acted.get(rule.id)
        if last is not None and now_c - last < rule.cooldown_s:
            d.outcome = Outcome.COOLDOWN
            d.reasons = [f"pauza još {rule.cooldown_s - (now_c - last):.0f} s"]
            return d
        d.outcome = Outcome.WOULD_ACT
        d.reasons = ["uslov važi i niko drugi ne upravlja ciljem"]
        return d

    def _automation_context(
        self, rule: Rule, now_w: float, d: LogicDecision
    ) -> list[str]:
        """Return reasons to defer: existing automations that already own a target."""
        assert rule.action is not None  # noqa: S101
        ignore = {*rule.tolerate, *rule.replaces}
        reasons: list[str] = []
        for aid in rule.replaces:
            st = self._hass.states.get(aid)
            if st is not None and st.state == "on":
                reasons.append(
                    f"automatizacija {aid} koju pravilo menja je još uključena"
                )
        seen: set[str] = set()
        for target in rule.action.entity_ids:
            for info in automations_for(self._hass, target, now=now_w, ignore=ignore):
                if info.entity_id in seen:
                    continue
                seen.add(info.entity_id)
                d.automations.append(info.as_dict())
                if info.enabled:
                    reasons.append(self._why_deferred(info, target))
        return reasons

    @staticmethod
    def _why_deferred(info: AutomationInfo, target: str) -> str:
        now = " i upravo je radila" if info.recent else ""
        return f"automatizacija '{info.name}' već upravlja {target}{now}"

    def _already_there(self, service: str, entity_ids: tuple[str, ...]) -> bool:
        want = {"turn_on": "on", "turn_off": "off"}.get(service)
        if want is None:
            return False
        states = [self._hass.states.get(e) for e in entity_ids]
        return all(s is not None and s.state == want for s in states)

    def _resolve_conflicts(self, decisions: dict[str, LogicDecision]) -> None:
        """Rules that want different things from one entity: higher priority wins."""
        by_entity: dict[str, list[Rule]] = {}
        for rid, d in decisions.items():
            rule = self._rules[rid]
            if d.outcome is Outcome.WOULD_ACT and rule.action is not None:
                for e in rule.action.entity_ids:
                    by_entity.setdefault(e, []).append(rule)
        for entity, rules in by_entity.items():
            if len({r.action.signature() for r in rules if r.action}) < 2:  # noqa: PLR2004
                continue
            top = max(r.priority for r in rules)
            winners = [r for r in rules if r.priority == top]
            tie = len({r.action.signature() for r in winners if r.action}) > 1
            for r in rules:
                d = decisions[r.id]
                if tie or r.priority < top:
                    d.outcome = Outcome.CONFLICT
                    d.detail = "tie" if tie else "outranked"
                    others = ", ".join(x.id for x in rules if x.id != r.id)
                    d.reasons = [
                        f"sukob oko {entity} sa pravilom {others}"
                        + (
                            ": isti prioritet, ništa se ne radi"
                            if tie
                            else f": pravilo višeg prioriteta ({top}) ima prednost"
                        )
                    ]

    async def _dispatch(self, rule: Rule, d: LogicDecision, now_c: float) -> None:
        act = rule.action
        assert act is not None  # noqa: S101
        self._last_acted[rule.id] = now_c
        call = ToolCall(
            act.domain,
            act.service,
            list(act.entity_ids),
            data=dict(act.data),
            task_id=new_task_id(),
            reason="; ".join([rule.description, *d.reasons])[:300],
            origin="logic-engine",
        )
        if self.mode == "shadow":
            verdict = await self._gw.async_authorize(AGENT, call)
            if verdict.allowed:
                d.detail = "shadow: Gateway bi propustio"
            else:
                d.outcome = Outcome.BLOCKED
                d.detail = f"shadow: Gateway bi odbio ({verdict.reason})"
                d.reasons.append(d.detail)
            return
        result = await self._gw.async_execute(AGENT, call)
        ok = result.outcome in (ExecutionOutcome.VERIFIED, ExecutionOutcome.EXECUTED)
        d.detail = f"{result.outcome.value}: {result.detail}"[:200]
        if ok:
            d.outcome = Outcome.ACTED
        elif result.outcome in (
            ExecutionOutcome.DENIED,
            ExecutionOutcome.AWAITING_APPROVAL,
            ExecutionOutcome.DRY_RUN,
        ):
            d.outcome = Outcome.BLOCKED
        else:
            d.outcome = Outcome.FAILED

    # -- remembering -------------------------------------------------------------

    def _record(self, d: LogicDecision) -> None:
        """Keep the latest decision; write it down only when it changed."""
        self.last[d.rule_id] = d
        key = (d.outcome, tuple(d.reasons[:1]), d.detail)
        prev = self._recorded.get(d.rule_id)
        if prev is not None and prev[0] == key and d.ts - prev[1] < REPEAT_TTL_S:
            self.metrics["repeats_suppressed"] += 1
            return
        self._recorded[d.rule_id] = (key, d.ts)
        if d.outcome is Outcome.NO_ACTION and prev is None:
            return  # first "nothing to do" is not news
        if d.outcome is Outcome.NO_ACTION and d.rule_id.startswith("watch-"):
            return  # these only watch a sensor: shown in the status, never news
        self.metrics["decisions_recorded"] += 1
        self._audit.record("logic_decision", agent=AGENT.agent_id, **d.as_dict())
        if self.memory is not None and d.outcome in _NOTABLE:
            digest = hashlib.sha1(  # noqa: S324 - a dedupe key, not security
                repr(key).encode()
            ).hexdigest()[:8]
            self.memory.remember(
                "episodic",
                f"logika {d.rule_id}: {d.outcome.value} - "
                f"{d.reasons[0] if d.reasons else ''}",
                source="logic engine (determinističko pravilo)",
                tags=["logic", f"rule:{d.rule_id}", f"outcome:{d.outcome.value}"],
                data={"outcome": d.outcome.value, "reasons": d.reasons[:3], "ts": d.ts},
                confidence=0.8,
                key=f"logic-{d.rule_id}-{digest}-{int(d.ts // REPEAT_TTL_S)}",
            )

    def _plan_recheck(self, now_c: float) -> None:
        """Schedule the one timer that is actually needed (dwell, or staleness)."""
        delays: list[float] = []
        for rid, since in self._true_since.items():
            rule = self._rules.get(rid)
            if rule and (left := rule.hold_s - (now_c - since)) > 0:
                delays.append(left)
        ages = [
            i.max_age_s for r in self._rules.values() for i in r.inputs if i.max_age_s
        ]
        if ages:
            delays.append(max(60.0, min(ages) / 2))
        if delays:
            self._schedule_recheck(min(delays))

    # -- Iceman ---------------------------------------------------------------------

    async def _escalations(self, decisions: dict[str, LogicDecision]) -> None:
        """Hand over what rules cannot settle; throttled, never repeated at once."""
        cases: list[Escalation] = []
        conflict_rules = tuple(
            sorted(r for r, d in decisions.items() if d.outcome is Outcome.CONFLICT)
        )
        if any(decisions[r].detail == "tie" for r in conflict_rules):
            ents = tuple(
                sorted(
                    {
                        e
                        for r in conflict_rules
                        if (a := self._rules[r].action) is not None
                        for e in a.entity_ids
                    }
                )
            )
            cases.append(
                Escalation(
                    "conflict",
                    conflict_rules,
                    ents,
                    "Pravila istog prioriteta traže različite stvari od istog uređaja.",
                )
            )
        for rid, d in decisions.items():
            if d.detail == "unknown_situation":
                cases.append(
                    Escalation(
                        "unknown_situation",
                        (rid,),
                        tuple(sorted(self._rules[rid].entities())),
                        f"Pravilo {rid} ne ume da proceni situaciju.",
                    )
                )
        for case in cases:
            key = f"escalate:{case.kind}:{','.join(case.rule_ids)}"
            if self.suggestions is not None and not self.suggestions.offer(key):
                continue
            row = {
                "kind": case.kind,
                "rules": list(case.rule_ids),
                "entities": list(case.entity_ids),
                "summary": case.summary,
                "ts": self._wall(),
            }
            self.escalations.append(row)
            self._audit.record("logic_escalation", agent=AGENT.agent_id, **row)
            if self._escalate is not None:
                try:
                    await self._escalate(case)
                except Exception:
                    LOGGER.exception("escalation handler failed")

    def propose(self, spec: dict[str, Any], *, source: str) -> bool:
        """Store a proposed rule. It waits; nothing registers or runs it."""
        if self.memory is None or not spec.get("id") or not spec.get("description"):
            return False
        self.memory.remember(
            "episodic",
            f"Predlog pravila {spec['id']}: {str(spec['description'])[:200]}",
            source=f"{source} (predlog, nije aktivan)",
            tags=["logic", "proposal", f"rule:{spec['id']}"],
            data={"status": "pending", "spec": spec, "ts": self._wall()},
            confidence=0.5,
            key=f"logic-proposal-{spec['id']}",
        )
        return True

    def proposals(self) -> list[dict[str, Any]]:
        """Return the stored proposals."""
        if self.memory is None:
            return []
        return [
            {"source": m.source, "created": m.created, **m.data}
            for m in self.memory.recall_quiet("", tags=["logic", "proposal"], limit=50)
        ]

    # -- reporting -----------------------------------------------------------------

    def status(self) -> dict[str, Any]:
        """Return mode, rules, the latest decisions and the measurements."""
        lat = sorted(self._lat)
        return {
            "mode": self.mode,
            "rules": [r.id for r in self._rules.values()],
            "decisions": {k: v.as_dict() for k, v in self.last.items()},
            "metrics": {
                **self.metrics,
                "latency_ms_avg": round(sum(lat) / len(lat), 3) if lat else None,
                "latency_ms_p95": (
                    round(lat[min(len(lat) - 1, int(len(lat) * 0.95))], 3)
                    if lat
                    else None
                ),
                "latency_ms_max": round(lat[-1], 3) if lat else None,
            },
            "escalations": list(self.escalations),
        }

    def explain(self, rule_id: str) -> dict[str, Any] | None:
        """Return the latest decision of a rule with its reasons, or None."""
        d = self.last.get(rule_id)
        return d.as_dict() if d else None
