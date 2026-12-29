# ruff: noqa: PLR0911  # one early return per documented check
"""
The Tool Gateway: the single checked path from agents to HA services.

Every agent service call is checked, executed, verified and audited here,
in this order:

1. kill switch                      -> DENIED
2. call validation                  -> DENIED (unknown service or entity,
                                       entity of another domain, bad data)
3. protected entities               -> DENIED
4. permission level vs grant        -> DENIED
5. approval for APPROVAL_REQUIRED
   and ADMINISTRATIVE tools         -> AWAITING_APPROVAL (until approved)
6. hourly execution budget          -> DENIED
7. observe mode                     -> DRY_RUN (nothing is called)
8. per-entity locks, service call   -> FAILED on error or timeout
9. state verification               -> VERIFIED / VERIFICATION_FAILED /
                                       EXECUTED (no check known)

No prompt text can change this order: the model only ever produces a
``ToolCall``; the grant comes from the orchestrator, not from the model.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections import deque
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from ..types import (  # noqa: TID252
    AgentIdentity,
    ExecutionOutcome,
    PermissionLevel,
    ToolCall,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from homeassistant.core import HomeAssistant

    from .audit import AuditLog
    from .policy import ToolPolicy, ToolRule
    from .registry import AgentRegistry

_SCALAR = (str, int, float, bool, type(None))
_MAX_ENTITIES = 20
_MAX_DATA_KEYS = 20
# Domains whose entities are addressed by services of another domain.
LOGGER = logging.getLogger(__name__)

# A message service reads its text as Markdown and refuses the whole message for
# one unpaired sign; entity ids are full of "_". No message here is formatted.
_MARKDOWN = str.maketrans({"_": " ", "*": "", "`": "", "[": "(", "]": ")"})
_MESSAGE_SERVICES = {("notify", "send_message"), ("telegram_bot", "send_message")}


_URL = re.compile(r"https?://\S+")


def _plain_text(text: str) -> str:
    """Drop Markdown signs; in a link they are encoded, so it still works."""
    linked = _URL.sub(
        lambda m: m[0].replace("_", "%5F").replace("*", "%2A").replace("`", "%60"),
        text,
    )
    return linked.translate(_MARKDOWN)


def _plain_message(call: ToolCall) -> ToolCall:
    """Return the call with its message free of Markdown signs."""
    if (call.domain, call.service) not in _MESSAGE_SERVICES:
        return call
    data = dict(call.data or {})
    for key in ("title", "message"):
        if isinstance(data.get(key), str):
            data[key] = _plain_text(data[key])
    return replace(call, data=data)


_CROSS_DOMAIN_OK = {"homeassistant", "notify", "persistent_notification"}
# Services of an integration that act on entities of one other domain only.
_TARGET_DOMAIN = {"music_assistant": "media_player"}
_ON_OFF_DOMAINS = {"light", "switch", "fan", "humidifier", "media_player"}


MESSAGE_DOMAINS = frozenset({"notify", "telegram_bot"})


def _channel(call: ToolCall) -> str:
    """Name the channel a message went to: the tool and who it was for."""
    return f"{call.tool_id} {', '.join(call.entity_ids)}".strip()


def _swallow(task: asyncio.Future[Any]) -> None:
    """Mark the outcome of a call we stopped waiting for as seen (no log noise)."""
    if not task.cancelled():
        task.exception()


@dataclass(slots=True)
class GatewayResult:
    """What happened to one call."""

    outcome: ExecutionOutcome
    detail: str = ""
    states: dict[str, Any] = field(default_factory=dict)
    value: Any = None  # what a runner returned (see ``async_run_envelope``)

    @property
    def ok(self) -> bool:
        """Return True when the call ran (verified or with no check)."""
        return self.outcome in (ExecutionOutcome.VERIFIED, ExecutionOutcome.EXECUTED)


def _validate_data(data: dict[str, Any]) -> str | None:
    if len(data) > _MAX_DATA_KEYS:
        return "too many data fields"
    for key, value in data.items():
        if key in {"entity_id", "device_id", "area_id", "target"}:
            return f"target field {key!r} must not be in data"
        if isinstance(value, list):
            if not all(isinstance(v, _SCALAR) for v in value):
                return f"field {key!r} holds a nested value"
        elif not isinstance(value, _SCALAR):
            return f"field {key!r} holds a nested value"
        if isinstance(value, str) and len(value) > 500:  # noqa: PLR2004
            return f"field {key!r} is too long"
    return None


def expected_state(call: ToolCall) -> tuple[str | None, str | None, Any]:
    """Return (state, attribute, value) the call should lead to, if known."""
    if call.domain in _ON_OFF_DOMAINS and call.service == "turn_on":
        return "on", None, None
    if call.domain in _ON_OFF_DOMAINS and call.service == "turn_off":
        return "off", None, None
    if call.domain == "fan" and call.service == "set_percentage":
        pct = call.data.get("percentage")
        if pct == 0:
            return "off", None, None
        return "on", "percentage", pct
    if call.domain == "fan" and call.service == "set_preset_mode":
        return None, "preset_mode", call.data.get("preset_mode")
    if call.domain == "climate" and call.service == "set_temperature":
        return None, "temperature", call.data.get("temperature")
    if call.domain == "climate" and call.service == "set_hvac_mode":
        return call.data.get("hvac_mode"), None, None
    if call.domain == "climate" and call.service == "set_fan_mode":
        return None, "fan_mode", call.data.get("fan_mode")
    if call.domain == "humidifier" and call.service == "set_humidity":
        return None, "humidity", call.data.get("humidity")
    if call.domain in ("select", "input_select") and call.service == "select_option":
        return call.data.get("option"), None, None
    if call.domain == "media_player" and call.service == "media_pause":
        return "paused", None, None
    if call.domain == "media_player" and call.service == "volume_set":
        return None, "volume_level", call.data.get("volume_level")
    return None, None, None


@dataclass(slots=True, frozen=True)
class Verdict:
    """What the gateway would do with a call, without doing it."""

    allowed: bool
    outcome: ExecutionOutcome | None  # None when allowed
    reason: str = ""
    risk: str = ""
    lacks_level: bool = False  # the agent is not granted what the tool needs


# Agents that act without being asked; "voice-light" is the user speaking, and
# the two music origins are the brain turning the sound down by itself.
_OWN_AGENTS = {"lights", "environment", "logic", "nano_media", "insight"}
_OWN_ORIGINS = {"tv-mute", "call-ducking", "stream-rescue", "logic-engine"}


def _on_its_own(ident: AgentIdentity, call: ToolCall) -> bool:
    """Return whether the brain, not a person, is behind this call."""
    if call.origin in _OWN_ORIGINS:
        return True
    return ident.agent_id in _OWN_AGENTS and call.origin != "voice-light"


IDEMPOTENCY_WINDOW_S = 900.0
_IDEMPOTENCY_MAX = 500


_GROUP_DEPTH = 2


class ToolGateway:
    """Single, audited path from agents to Home Assistant services."""

    def __init__(  # noqa: PLR0913
        self,
        hass: HomeAssistant,
        policy: ToolPolicy,
        audit: AuditLog,
        *,
        execute: bool = False,
        max_actions_per_hour: int = 30,
        call_timeout_s: float = 15.0,
        verify_timeout_s: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
        registry: AgentRegistry | None = None,
        pool_limits: dict[str, int] | None = None,
    ) -> None:
        """``execute=False`` is observe mode: calls are only recorded."""
        self._hass = hass
        self._policy = policy
        self._audit = audit
        self._execute = execute
        self._max_per_hour = max_actions_per_hour
        self._call_timeout = call_timeout_s
        self._verify_timeout = verify_timeout_s
        self._clock = clock
        self._killed = False
        self.registry = registry
        self.strict_identities = False  # True: refuse agents not in the registry
        self._unregistered_seen: set[str] = set()
        self._idem: dict[str, float] = {}
        self._executed: deque[float] = deque()
        self._pool_limits = dict(pool_limits or {})
        self._pool_executed: dict[str, deque[float]] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._pending: dict[str, tuple[AgentIdentity, ToolCall]] = {}
        # message channels whose last send failed: channel -> error
        self.undelivered: dict[str, str] = {}
        # told just before a call that nobody asked for: (entities)
        self.own_calls: list[Callable[[list[str]], None]] = []
        self._observers: list[
            Callable[[AgentIdentity, ToolCall, GatewayResult], None]
        ] = []

    # -- controls ---------------------------------------------------------

    @property
    def execute_enabled(self) -> bool:
        """Return True in execute mode."""
        return self._execute

    def set_execute(self, enabled: bool) -> None:  # noqa: FBT001
        """Switch between observe (False) and execute (True)."""
        self._execute = enabled
        self._audit.record("mode_changed", execute=enabled)

    def describe_rule(
        self,
        domain: str,
        service: str,
        entity_ids: list[str],
        agent_id: str | None = None,
    ) -> dict[str, Any]:
        """Return the rule and protected entities for a call (read-only)."""
        rule = self._policy.rule_for(domain, service)
        return {
            "level": rule.level.name,
            "risk": rule.risk.name,
            "protected": self._policy.protected_hits(entity_ids, agent_id),
        }

    def allow_step(self, agent_id: str, tool: str, entity_id: str) -> None:
        """Let ``agent_id`` do one administrative step on one entity (user-approved)."""
        self._policy.allow_step(agent_id, tool, entity_id)
        self._audit.record("allowed_step", agent=agent_id, tool=tool, entity=entity_id)

    def exempt_protected(self, agent_id: str, entity_ids: list[str]) -> None:
        """Let ``agent_id`` act on exact protected entities (user-approved)."""
        self._policy.exempt_for(agent_id, entity_ids)
        self._audit.record(
            "protected_exemption", agent=agent_id, entities=sorted(entity_ids)
        )

    @property
    def killed(self) -> bool:
        """Return True while the kill switch is on."""
        return self._killed

    def set_kill_switch(self, on: bool, *, by: str = "user") -> None:  # noqa: FBT001
        """Stop (or allow again) every agent action at once."""
        self._killed = on
        if on:
            self._pending.clear()
        self._audit.record("kill_switch", on=on, by=by)

    def pending_approvals(self) -> list[dict[str, Any]]:
        """Return calls waiting for the user's approval."""
        return [
            {
                "call_id": cid,
                "task_id": call.task_id,
                "agent": ident.agent_id,
                "tool": call.tool_id,
                "entities": call.entity_ids,
                "data": call.data,
                "reason": call.reason,
            }
            for cid, (ident, call) in self._pending.items()
        ]

    # -- main path --------------------------------------------------------

    def _deny(self, ident: AgentIdentity, call: ToolCall, why: str) -> GatewayResult:
        self._audit.record(
            "denied",
            task_id=call.task_id,
            call_id=call.call_id,
            agent=ident.agent_id,
            tool=call.tool_id,
            entities=call.entity_ids,
            reason=why,
        )
        return GatewayResult(ExecutionOutcome.DENIED, why)

    def _validate(self, call: ToolCall) -> str | None:
        if not self._hass.services.has_service(call.domain, call.service):
            return f"unknown service {call.tool_id}"
        if len(call.entity_ids) > _MAX_ENTITIES:
            return "too many entities"
        for eid in call.entity_ids:
            if self._hass.states.get(eid) is None:
                return f"unknown entity {eid}"
            want = _TARGET_DOMAIN.get(call.domain, call.domain)
            if call.domain not in _CROSS_DOMAIN_OK and eid.split(".", 1)[0] != want:
                return f"{eid} is not a {want} entity"
        return _validate_data(call.data)

    def add_observer(
        self, observer: Callable[[AgentIdentity, ToolCall, GatewayResult], None]
    ) -> None:
        """Call ``observer`` after every call, whatever its outcome."""
        self._observers.append(observer)

    async def async_execute(
        self, ident: AgentIdentity, call: ToolCall, *, approved_by: str | None = None
    ) -> GatewayResult:
        """Run one call through every check, then tell the observers."""
        return await self._finish(ident, _plain_message(call), approved_by, None)

    async def async_run_envelope(
        self,
        ident: AgentIdentity,
        call: ToolCall,
        runner: Callable[[], Awaitable[Any]],
        *,
        approved_by: str | None = None,
    ) -> GatewayResult:
        """
        Run ``runner`` under the gateway's checks, locks, timeout and audit.

        For paths whose own code makes the Home Assistant call (an LLM tool that
        resolves a name into entities itself): the checks are the same as for
        ``async_execute``, the call is the one ``runner`` makes. What it returns
        is in ``GatewayResult.value``.
        """
        return await self._finish(ident, call, approved_by, runner)

    async def _finish(
        self,
        ident: AgentIdentity,
        call: ToolCall,
        approved_by: str | None,
        runner: Callable[[], Awaitable[Any]] | None,
    ) -> GatewayResult:
        result = await self._check_and_run(
            ident, call, approved_by=approved_by, runner=runner
        )
        for observer in list(self._observers):
            try:
                observer(ident, call, result)
            except Exception:
                LOGGER.exception("gateway observer failed")
        return result

    def _with_members(self, entity_ids: list[str]) -> list[str]:
        """
        Return the entities plus, for a group, the members it acts on.

        A call on a group reaches every member, so a protected member protects
        the group. Only ever stricter: a group is looked up from its state's
        ``entity_id`` list, two levels deep, and an unreadable one adds nothing.
        """
        seen: list[str] = []
        todo = [(e, 0) for e in entity_ids]
        while todo:
            eid, depth = todo.pop()
            if eid in seen:
                continue
            seen.append(eid)
            if depth >= _GROUP_DEPTH:
                continue
            state = self._hass.states.get(eid)
            members = state.attributes.get("entity_id") if state else None
            if isinstance(members, (list, tuple)):
                todo.extend((str(m), depth + 1) for m in members)
        return seen

    def _preflight(
        self, ident: AgentIdentity, call: ToolCall, approved_by: str | None
    ) -> tuple[str | None, ToolRule | None, bool]:
        """
        Return (reason to refuse, rule, needs approval); no side effects.

        The checks that need no state of their own, in the order of the module
        docstring: kill switch, identity, validation, protected entities, level.
        """
        if self._killed:
            return "kill switch is on", None, False
        if self.registry is not None:
            why = self.registry.check(ident, call.domain)
            if why is not None:
                if self.strict_identities:
                    return why, None, False
                if ident.agent_id not in self._unregistered_seen:
                    self._unregistered_seen.add(ident.agent_id)
                    self._audit.record("identity_unregistered", agent=ident.agent_id)
        if why := self._validate(call):
            return why, None, False
        if hits := self._policy.protected_hits(
            self._with_members(call.entity_ids), ident.agent_id
        ):
            return f"protected entities: {', '.join(hits)}", None, False
        rule = self._policy.rule_for_call(
            ident.agent_id, call.domain, call.service, call.entity_ids
        )
        needs_grant = (
            PermissionLevel.CONTROLLED_EXECUTION
            if rule.level == PermissionLevel.APPROVAL_REQUIRED
            else rule.level
        )
        if ident.granted < needs_grant:
            lack = (
                f"{call.tool_id} needs {needs_grant.name}, granted {ident.granted.name}"
            )
            return lack, rule, False
        needs_approval = rule.level >= PermissionLevel.APPROVAL_REQUIRED and not (
            approved_by
        )
        return None, rule, needs_approval

    def _limit(self, call: ToolCall) -> int:
        """Return the hourly limit that applies to a call: its pool's or the shared."""
        return self._pool_limits.get(call.budget_pool, self._max_per_hour)

    def _over_budget(self, call: ToolCall | None = None) -> bool:
        now = self._clock()
        pool = call.budget_pool if call is not None else ""
        if pool and pool in self._pool_limits:
            used = self._pool_executed.setdefault(pool, deque())
            limit = self._pool_limits[pool]
        else:
            used, limit = self._executed, self._max_per_hour
        while used and now - used[0] >= 3600:  # noqa: PLR2004
            used.popleft()
        return len(used) >= limit

    async def async_authorize(
        self, ident: AgentIdentity, call: ToolCall, *, approved_by: str | None = None
    ) -> Verdict:
        """
        Say what the gateway would do with a call, and do nothing.

        Writes an ``authorize`` record to the audit log (never ``denied``, so a
        shadow check is not mistaken for a refusal). Used before an old path
        makes its own call, to learn what enforcing would change.
        """
        why, rule, needs_approval = self._preflight(ident, call, approved_by)
        risk = rule.risk.value if rule else ""
        if why is not None:
            verdict = Verdict(
                allowed=False,
                outcome=ExecutionOutcome.DENIED,
                reason=why,
                risk=risk,
                lacks_level=rule is not None,
            )
        elif needs_approval:
            verdict = Verdict(
                allowed=False,
                outcome=ExecutionOutcome.AWAITING_APPROVAL,
                reason=f"{risk} risk",
                risk=risk,
            )
        elif self._over_budget(call):
            verdict = Verdict(
                allowed=False,
                outcome=ExecutionOutcome.DENIED,
                reason=f"budget of {self._limit(call)}/h used",
                risk=risk,
            )
        else:
            verdict = Verdict(allowed=True, outcome=None, reason="allowed", risk=risk)
        self._audit.record(
            "authorize",
            task_id=call.task_id,
            call_id=call.call_id,
            agent=ident.agent_id,
            origin=call.origin,
            tool=call.tool_id,
            entities=call.entity_ids,
            allowed=verdict.allowed,
            would=verdict.outcome.value if verdict.outcome else "run",
            reason=verdict.reason,
            risk=risk,
        )
        return verdict

    def _duplicate(self, ident: AgentIdentity, call: ToolCall) -> bool:
        """Return True when this idempotency key ran lately; remember new keys."""
        if not call.idempotency_key:
            return False
        now = self._clock()
        key = f"{ident.agent_id}:{call.idempotency_key}"
        for k in [k for k, t in self._idem.items() if now - t >= IDEMPOTENCY_WINDOW_S]:
            del self._idem[k]
        if key in self._idem:
            return True
        if len(self._idem) >= _IDEMPOTENCY_MAX:
            self._idem.pop(next(iter(self._idem)))
        self._idem[key] = now
        return False

    async def _check_and_run(
        self,
        ident: AgentIdentity,
        call: ToolCall,
        *,
        approved_by: str | None = None,
        runner: Callable[[], Awaitable[Any]] | None = None,
    ) -> GatewayResult:
        """Run one call through every check (see module docstring)."""
        why, rule, needs_approval = self._preflight(ident, call, approved_by)
        if why is not None:
            return self._deny(ident, call, why)
        assert rule is not None  # noqa: S101
        if needs_approval:
            self._pending[call.call_id] = (ident, call)
            self._audit.record(
                "awaiting_approval",
                task_id=call.task_id,
                call_id=call.call_id,
                agent=ident.agent_id,
                origin=call.origin,
                tool=call.tool_id,
                entities=call.entity_ids,
                risk=rule.risk.value,
            )
            return GatewayResult(
                ExecutionOutcome.AWAITING_APPROVAL, f"{rule.risk.value} risk"
            )
        if self._over_budget(call):
            return self._deny(ident, call, f"budget of {self._limit(call)}/h used")
        if not self._execute:
            self._audit.record(
                "dry_run",
                task_id=call.task_id,
                call_id=call.call_id,
                agent=ident.agent_id,
                origin=call.origin,
                tool=call.tool_id,
                entities=call.entity_ids,
                data=call.data,
                reason=call.reason,
            )
            return GatewayResult(
                ExecutionOutcome.DRY_RUN,
                f"would run {call.tool_id} on {call.entity_ids}",
            )
        if self._duplicate(ident, call):
            self._audit.record(
                "duplicate",
                task_id=call.task_id,
                call_id=call.call_id,
                agent=ident.agent_id,
                origin=call.origin,
                tool=call.tool_id,
                entities=call.entity_ids,
                key=call.idempotency_key,
            )
            return GatewayResult(
                ExecutionOutcome.DUPLICATE, "the same call already ran lately"
            )
        if call.budget_pool and call.budget_pool in self._pool_limits:
            self._pool_executed.setdefault(call.budget_pool, deque()).append(
                self._clock()
            )
        else:
            self._executed.append(self._clock())
        return await self._run(ident, call, rule.risk.value, approved_by, runner)

    async def async_approve(self, call_id: str, user: str) -> GatewayResult:
        """Run a pending call the user approved; the grant check is repeated."""
        pending = self._pending.pop(call_id, None)
        if pending is None:
            return GatewayResult(ExecutionOutcome.DENIED, "no such pending call")
        ident, call = pending
        return await self.async_execute(ident, call, approved_by=user)

    def reject(self, call_id: str, user: str) -> bool:
        """Drop a pending call."""
        pending = self._pending.pop(call_id, None)
        if pending:
            self._audit.record(
                "rejected", call_id=call_id, by=user, task_id=pending[1].task_id
            )
        return pending is not None

    def _tell_own(self, ident: AgentIdentity, call: ToolCall) -> None:
        """Tell who learns from corrections that this change is the brain's."""
        if _on_its_own(ident, call):
            for hear in self.own_calls:
                hear(call.entity_ids)

    async def _run(
        self,
        ident: AgentIdentity,
        call: ToolCall,
        risk: str,
        approved_by: str | None,
        runner: Callable[[], Awaitable[Any]] | None = None,
    ) -> GatewayResult:
        locks = [
            self._locks.setdefault(e, asyncio.Lock()) for e in sorted(call.entity_ids)
        ]
        self._tell_own(ident, call)
        for lock in locks:
            await lock.acquire()
        value: Any = None
        timeout = call.timeout_s or self._call_timeout
        try:
            try:
                if runner is None:
                    awaitable: Awaitable[Any] = self._hass.services.async_call(
                        call.domain,
                        call.service,
                        {
                            **call.data,
                            **(
                                {"entity_id": call.entity_ids}
                                if call.entity_ids
                                else {}
                            ),
                        },
                        blocking=True,
                        context=call.context,
                    )
                else:
                    awaitable = runner()
                if call.cancel_on_timeout:
                    value = await asyncio.wait_for(awaitable, timeout=timeout)
                else:
                    # A slow device is waited for, not cut off half-way: past
                    # the limit the call goes on and the gateway stops waiting.
                    task = asyncio.ensure_future(awaitable)
                    done, _ = await asyncio.wait({task}, timeout=timeout)
                    if not done:
                        task.add_done_callback(_swallow)
                        raise TimeoutError  # noqa: TRY301
                    value = task.result()
            # Every failure of the service is a failed call, not a crash of the
            # caller: a blocked Telegram bot raises its library's own error, and
            # that once stopped the spoken warning that came after it.
            except Exception as err:  # noqa: BLE001
                detail = f"{type(err).__name__}: {err}"[:300]
                if call.domain in MESSAGE_DOMAINS:
                    self.undelivered[_channel(call)] = detail
                self._audit.record(
                    "failed",
                    task_id=call.task_id,
                    call_id=call.call_id,
                    agent=ident.agent_id,
                    origin=call.origin,
                    tool=call.tool_id,
                    entities=call.entity_ids,
                    error=detail,
                )
                return GatewayResult(ExecutionOutcome.FAILED, detail)
            result = await self._verify(call)
            result.value = value
            if call.domain in MESSAGE_DOMAINS:
                self.undelivered.pop(_channel(call), None)
        finally:
            for lock in reversed(locks):
                lock.release()
        self._audit.record(
            result.outcome.value,
            task_id=call.task_id,
            call_id=call.call_id,
            agent=ident.agent_id,
            origin=call.origin,
            tool=call.tool_id,
            entities=call.entity_ids,
            data=call.data,
            risk=risk,
            approved_by=approved_by,
            approval_evidence=call.approval_evidence,
            reason=call.reason,
            detail=result.detail,
            states=result.states,
        )
        return result

    def _read(self, eid: str) -> dict[str, Any]:
        st = self._hass.states.get(eid)
        if st is None:
            return {"state": None}
        return {"state": st.state, "attributes": dict(st.attributes)}

    def _matches(self, eid: str, want: tuple[str | None, str | None, Any]) -> bool:
        state, attr, value = want
        st = self._hass.states.get(eid)
        if st is None:
            return False
        if state is not None and st.state != state:
            return False
        if attr is not None and value is not None:
            have = st.attributes.get(attr)
            if isinstance(value, (int, float)) and isinstance(have, (int, float)):
                # Devices round to their own step (66 -> 66.67 on 3 speeds).
                tolerance = 2.0 if attr == "percentage" else 0.51
                return abs(float(have) - float(value)) <= tolerance
            return have == value
        return True

    def _assumed(self, entity_id: str) -> bool:
        st = self._hass.states.get(entity_id)
        return bool(st and st.attributes.get("assumed_state"))

    async def _verify(self, call: ToolCall) -> GatewayResult:
        want = expected_state(call)
        if want == (None, None, None) or not call.entity_ids:
            states = {e: self._read(e)["state"] for e in call.entity_ids}
            return GatewayResult(
                ExecutionOutcome.EXECUTED, "no check for this tool", states
            )
        deadline = self._clock() + self._verify_timeout
        while True:
            pending = [e for e in call.entity_ids if not self._matches(e, want)]
            if not pending or self._clock() >= deadline:
                break
            await asyncio.sleep(0.25)
        states = {e: self._read(e)["state"] for e in call.entity_ids}
        blind = [e for e in call.entity_ids if self._assumed(e)]
        if blind:
            # An IR remote reports what it sent, not what the device did:
            # never call that a confirmation.
            return GatewayResult(
                ExecutionOutcome.EXECUTED,
                f"sent; no feedback from {', '.join(blind)} (assumed state)",
                states,
            )
        if pending:
            return GatewayResult(
                ExecutionOutcome.VERIFICATION_FAILED,
                f"not confirmed for {', '.join(pending)}",
                states,
            )
        return GatewayResult(ExecutionOutcome.VERIFIED, "state confirmed", states)
