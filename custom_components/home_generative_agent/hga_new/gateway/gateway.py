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
import time
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from homeassistant.exceptions import HomeAssistantError

from ..types import (  # noqa: TID252
    AgentIdentity,
    ExecutionOutcome,
    PermissionLevel,
    ToolCall,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.core import HomeAssistant

    from .audit import AuditLog
    from .policy import ToolPolicy

_SCALAR = (str, int, float, bool, type(None))
_MAX_ENTITIES = 20
_MAX_DATA_KEYS = 20
# Domains whose entities are addressed by services of another domain.
LOGGER = logging.getLogger(__name__)
_CROSS_DOMAIN_OK = {"homeassistant", "notify", "persistent_notification"}
# Services of an integration that act on entities of one other domain only.
_TARGET_DOMAIN = {"music_assistant": "media_player"}
_ON_OFF_DOMAINS = {"light", "switch", "fan", "humidifier", "media_player"}


@dataclass(slots=True)
class GatewayResult:
    """What happened to one call."""

    outcome: ExecutionOutcome
    detail: str = ""
    states: dict[str, Any] = field(default_factory=dict)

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
    if call.domain == "humidifier" and call.service == "set_humidity":
        return None, "humidity", call.data.get("humidity")
    if call.domain in ("select", "input_select") and call.service == "select_option":
        return call.data.get("option"), None, None
    if call.domain == "media_player" and call.service == "media_pause":
        return "paused", None, None
    if call.domain == "media_player" and call.service == "volume_set":
        return None, "volume_level", call.data.get("volume_level")
    return None, None, None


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
        self._executed: deque[float] = deque()
        self._locks: dict[str, asyncio.Lock] = {}
        self._pending: dict[str, tuple[AgentIdentity, ToolCall]] = {}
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
        result = await self._check_and_run(ident, call, approved_by=approved_by)
        for observer in list(self._observers):
            try:
                observer(ident, call, result)
            except Exception:
                LOGGER.exception("gateway observer failed")
        return result

    async def _check_and_run(
        self, ident: AgentIdentity, call: ToolCall, *, approved_by: str | None = None
    ) -> GatewayResult:
        """Run one call through every check (see module docstring)."""
        if self._killed:
            return self._deny(ident, call, "kill switch is on")
        if why := self._validate(call):
            return self._deny(ident, call, why)
        if hits := self._policy.protected_hits(call.entity_ids):
            return self._deny(ident, call, f"protected entities: {', '.join(hits)}")
        rule = self._policy.rule_for(call.domain, call.service)
        needs_grant = (
            PermissionLevel.CONTROLLED_EXECUTION
            if rule.level == PermissionLevel.APPROVAL_REQUIRED
            else rule.level
        )
        if ident.granted < needs_grant:
            return self._deny(
                ident,
                call,
                f"{call.tool_id} needs {needs_grant.name}, "
                f"granted {ident.granted.name}",
            )
        if rule.level >= PermissionLevel.APPROVAL_REQUIRED and not approved_by:
            self._pending[call.call_id] = (ident, call)
            self._audit.record(
                "awaiting_approval",
                task_id=call.task_id,
                call_id=call.call_id,
                agent=ident.agent_id,
                tool=call.tool_id,
                entities=call.entity_ids,
                risk=rule.risk.value,
            )
            return GatewayResult(
                ExecutionOutcome.AWAITING_APPROVAL, f"{rule.risk.value} risk"
            )
        now = self._clock()
        while self._executed and now - self._executed[0] >= 3600:  # noqa: PLR2004
            self._executed.popleft()
        if len(self._executed) >= self._max_per_hour:
            return self._deny(ident, call, f"budget of {self._max_per_hour}/h used")
        if not self._execute:
            self._audit.record(
                "dry_run",
                task_id=call.task_id,
                call_id=call.call_id,
                agent=ident.agent_id,
                tool=call.tool_id,
                entities=call.entity_ids,
                data=call.data,
                reason=call.reason,
            )
            return GatewayResult(
                ExecutionOutcome.DRY_RUN,
                f"would run {call.tool_id} on {call.entity_ids}",
            )
        self._executed.append(now)
        return await self._run(ident, call, rule.risk.value, approved_by)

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

    async def _run(
        self, ident: AgentIdentity, call: ToolCall, risk: str, approved_by: str | None
    ) -> GatewayResult:
        locks = [
            self._locks.setdefault(e, asyncio.Lock()) for e in sorted(call.entity_ids)
        ]
        for lock in locks:
            await lock.acquire()
        try:
            try:
                await asyncio.wait_for(
                    self._hass.services.async_call(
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
                    ),
                    timeout=self._call_timeout,
                )
            except (HomeAssistantError, TimeoutError, ValueError) as err:
                detail = f"{type(err).__name__}: {err}"[:300]
                self._audit.record(
                    "failed",
                    task_id=call.task_id,
                    call_id=call.call_id,
                    agent=ident.agent_id,
                    tool=call.tool_id,
                    entities=call.entity_ids,
                    error=detail,
                )
                return GatewayResult(ExecutionOutcome.FAILED, detail)
            result = await self._verify(call)
        finally:
            for lock in reversed(locks):
                lock.release()
        self._audit.record(
            result.outcome.value,
            task_id=call.task_id,
            call_id=call.call_id,
            agent=ident.agent_id,
            tool=call.tool_id,
            entities=call.entity_ids,
            data=call.data,
            risk=risk,
            approved_by=approved_by,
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
