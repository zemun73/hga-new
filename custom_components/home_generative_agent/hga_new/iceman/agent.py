"""
ICEMAN: the operational agent.

Flow (spec 3.3): task -> context of the scoped entities -> Model Router
(OpenCode iceman-free first, big-pickle next) -> JSON action plan -> every
action through the Tool Gateway -> state verification -> result and a
decision record for the central brain.

Only the scoped entities' current states go to the model (minimum data: the
free models' terms allow the provider to keep and train on what is sent).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..model_router import NoModelAvailableError, TaskProfile  # noqa: TID252
from ..types import (  # noqa: TID252
    AgentIdentity,
    DecisionRecord,
    ExecutionOutcome,
    PermissionLevel,
    Statement,
    StatementKind,
    TaskStatus,
    ToolCall,
    new_task_id,
)
from .language import (
    PAYLOAD_KEYS,
    SYSTEM_PROMPTS,
    TEXT,
    Lang,
    detect_language,
    from_ha_language,
)
from .protocol import IcemanPlan, ProtocolError, parse_plan

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from ..gateway import AuditLog, GatewayResult, ToolGateway  # noqa: TID252
    from ..model_router import ModelRouter  # noqa: TID252

AGENT_ID = "iceman"
_ATTR_KEYS = {
    "friendly_name",
    "brightness",
    "color_temp_kelvin",
    "percentage",
    "preset_mode",
    "temperature",
    "current_temperature",
    "hvac_mode",
    "humidity",
    "current_humidity",
    "mode",
    "unit_of_measurement",
    "device_class",
    "volume_level",
    "media_title",
    "source",
}


@dataclass(slots=True)
class IcemanTask:
    """A task the orchestrator gives ICEMAN."""

    goal: str
    entity_ids: list[str]
    granted: PermissionLevel = PermissionLevel.CONTROLLED_EXECUTION
    task_id: str = field(default_factory=new_task_id)
    notes: list[str] = field(default_factory=list)  # relevant memory, rules
    language: Lang | None = None  # None: the goal's language, else HA's
    within_s: float | None = None  # a plan later than this is not carried out


@dataclass(slots=True)
class IcemanResult:
    """What ICEMAN reports back to the brain."""

    task_id: str
    status: TaskStatus
    summary: str
    model_key: str | None
    plan: IcemanPlan | None
    results: list[tuple[ToolCall, GatewayResult]] = field(default_factory=list)
    attempts: list[dict[str, Any]] = field(default_factory=list)
    decision: DecisionRecord | None = None
    error: str | None = None


class IcemanAgent:
    """Plan with a model, act through the gateway, verify, report."""

    def __init__(
        self,
        hass: HomeAssistant,
        router: ModelRouter,
        gateway: ToolGateway,
        audit: AuditLog,
        *,
        repair_attempts: int = 1,
    ) -> None:
        """``repair_attempts``: re-asks when the answer is not valid JSON."""
        self._hass = hass
        self._router = router
        self._gateway = gateway
        self._audit = audit
        self._repairs = max(0, repair_attempts)

    def language_for(self, task: IcemanTask) -> Lang:
        """Return the task's language (explicit, the goal's, or HA's)."""
        if task.language in ("sr", "en"):
            return task.language
        return detect_language(task.goal, from_ha_language(self._hass.config.language))

    def _context(self, entity_ids: list[str], lang: Lang) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for eid in entity_ids:
            st = self._hass.states.get(eid)
            if st is None:
                out[eid] = {"state": TEXT[lang]["missing"]}
                continue
            attrs = {
                k: (v[:120] if isinstance(v, str) else v)
                for k, v in st.attributes.items()
                if k in _ATTR_KEYS
                and isinstance(v, (str, int, float, bool, type(None)))
            }
            out[eid] = {"state": st.state, "attributes": attrs}
        return out

    def _messages(self, task: IcemanTask, lang: Lang) -> list[dict[str, Any]]:
        k_task, k_notes, k_state = PAYLOAD_KEYS[lang]
        payload = {
            k_task: task.goal[:2000],
            k_notes: [n[:500] for n in task.notes[:20]],
            k_state: self._context(task.entity_ids, lang),
        }
        return [
            {"role": "system", "content": SYSTEM_PROMPTS[lang]},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]

    async def async_run(self, task: IcemanTask) -> IcemanResult:
        """Run one task end to end."""
        ident = AgentIdentity(AGENT_ID, task.granted)
        allowed = set(task.entity_ids)
        lang = self.language_for(task)
        messages = self._messages(task, lang)
        self._audit.record(
            "task_started",
            task_id=task.task_id,
            agent=AGENT_ID,
            goal=task.goal[:500],
            entities=task.entity_ids,
            granted=task.granted.name,
            language=lang,
        )
        started = time.monotonic()
        attempts: list[dict[str, Any]] = []
        plan: IcemanPlan | None = None
        model_key: str | None = None
        for round_ in range(self._repairs + 1):
            try:
                routed = await self._router.complete(TaskProfile.PLAN, messages)
            except NoModelAvailableError as err:
                attempts.extend(
                    {"model_key": a.model_key, "outcome": a.outcome, "detail": a.detail}
                    for a in err.attempts
                )
                return self._finish(
                    task,
                    TaskStatus.FAILED,
                    TEXT[lang]["no_model"],
                    None,
                    None,
                    [],
                    attempts,
                    error=str(err),
                )
            attempts.extend(
                {"model_key": a.model_key, "outcome": a.outcome, "detail": a.detail}
                for a in routed.attempts
            )
            model_key = routed.model_key
            try:
                plan = parse_plan(routed.result.text, allowed)
                break
            except ProtocolError as err:
                if round_ >= self._repairs:
                    return self._finish(
                        task,
                        TaskStatus.FAILED,
                        TEXT[lang]["bad_plan"],
                        model_key,
                        None,
                        [],
                        attempts,
                        error=str(err),
                    )
                messages = [
                    *messages,
                    {"role": "assistant", "content": routed.result.text[:4000]},
                    {
                        "role": "user",
                        "content": TEXT[lang]["repair"],
                    },
                ]
        assert plan is not None  # noqa: S101 - loop either breaks with a plan or returns
        if plan.needs_user and not plan.actions:
            return self._finish(
                task,
                TaskStatus.AWAITING_APPROVAL,
                plan.needs_user,
                model_key,
                plan,
                [],
                attempts,
            )
        took = time.monotonic() - started
        if task.within_s is not None and took > task.within_s:
            return self._finish(
                task,
                TaskStatus.FAILED,
                TEXT[lang]["late"],
                model_key,
                plan,
                [],
                attempts,
                error=f"plan took {took:.0f} s, limit {task.within_s:.0f} s",
            )
        results: list[tuple[ToolCall, GatewayResult]] = []
        for action in plan.actions:
            call = ToolCall(
                domain=action.domain,
                service=action.service,
                entity_ids=action.entity_ids,
                data=action.data,
                task_id=task.task_id,
                reason=action.reason,
            )
            res = await self._gateway.async_execute(ident, call)
            results.append((call, res))
            if res.outcome in (ExecutionOutcome.FAILED, ExecutionOutcome.DENIED):
                break  # do not run later steps on top of a failed one
        outcomes = {r.outcome for _, r in results}
        if outcomes & {
            ExecutionOutcome.FAILED,
            ExecutionOutcome.DENIED,
            ExecutionOutcome.VERIFICATION_FAILED,
        }:
            status = TaskStatus.FAILED
        elif ExecutionOutcome.AWAITING_APPROVAL in outcomes:
            status = TaskStatus.AWAITING_APPROVAL
        else:
            status = TaskStatus.SUCCEEDED
        return self._finish(
            task,
            status,
            plan.summary or TEXT[lang]["done"],
            model_key,
            plan,
            results,
            attempts,
        )

    def _finish(  # noqa: PLR0913
        self,
        task: IcemanTask,
        status: TaskStatus,
        summary: str,
        model_key: str | None,
        plan: IcemanPlan | None,
        results: list[tuple[ToolCall, GatewayResult]],
        attempts: list[dict[str, Any]],
        *,
        error: str | None = None,
    ) -> IcemanResult:
        reasoning: list[Statement] = []
        if plan:
            reasoning += [Statement(StatementKind.FACT, f) for f in plan.facts]
            reasoning += [
                Statement(StatementKind.ASSUMPTION, a) for a in plan.assumptions
            ]
            reasoning += [
                Statement(
                    StatementKind.PROPOSAL,
                    f"{a.domain}.{a.service} {a.entity_ids}: {a.reason}",
                )
                for a in plan.actions
            ]
        reasoning += [
            Statement(
                StatementKind.RESULT,
                f"{c.tool_id} {c.entity_ids}: {r.outcome.value} ({r.detail})",
            )
            for c, r in results
        ]
        decision = DecisionRecord(
            task_id=task.task_id,
            inputs={"goal": task.goal[:500], "entities": task.entity_ids},
            context=task.notes[:20],
            model=model_key,
            reasoning=reasoning,
            plan=[
                f"{a.domain}.{a.service} {a.entity_ids}"
                for a in (plan.actions if plan else [])
            ],
            required_permission=task.granted,
            actions=[
                {
                    "tool": c.tool_id,
                    "entities": c.entity_ids,
                    "outcome": r.outcome.value,
                }
                for c, r in results
            ],
            verification=", ".join(r.outcome.value for _, r in results) or None,
        )
        self._audit.record(
            "task_finished",
            task_id=task.task_id,
            agent=AGENT_ID,
            status=status.value,
            summary=summary[:500],
            model=model_key,
            attempts=attempts,
            rejected=plan.rejected if plan else [],
            error=error,
            decision=decision.as_dict(),
        )
        return IcemanResult(
            task_id=task.task_id,
            status=status,
            summary=summary,
            model_key=model_key,
            plan=plan,
            results=results,
            attempts=attempts,
            decision=decision,
            error=error,
        )
