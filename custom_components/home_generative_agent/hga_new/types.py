"""Shared identities, permission levels, task states and decision records."""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import IntEnum, StrEnum
from typing import Any


class PermissionLevel(IntEnum):
    """
    Permission levels, ordered: a grant of level N allows every level <= N.

    APPROVAL_REQUIRED sits above CONTROLLED_EXECUTION on purpose: a tool that
    needs it never runs on an agent's own grant; it waits for a user's
    approval recorded against the exact call.
    """

    READ_ONLY = 1
    ANALYSIS = 2
    RECOMMENDATION = 3
    CONTROLLED_EXECUTION = 4
    APPROVAL_REQUIRED = 5
    ADMINISTRATIVE = 6


class Risk(StrEnum):
    """Risk classification of one tool call."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class TaskStatus(StrEnum):
    """Planner task states (spec section 9)."""

    PLANNED = "planirano"
    STARTED = "pokrenuto"
    RUNNING = "u_toku"
    SUCCEEDED = "uspesno"
    FAILED = "neuspesno"
    AWAITING_APPROVAL = "ceka_dozvolu"
    CANCELLED = "otkazano"


class StatementKind(StrEnum):
    """What a statement in a decision is: kept apart so none passes as fact."""

    FACT = "cinjenica"
    ASSUMPTION = "pretpostavka"
    PROPOSAL = "predlog"
    RESULT = "rezultat"


class ExecutionOutcome(StrEnum):
    """What the gateway did with one call."""

    EXECUTED = "executed"
    VERIFIED = "verified"
    VERIFICATION_FAILED = "verification_failed"
    DRY_RUN = "dry_run"
    DENIED = "denied"
    AWAITING_APPROVAL = "awaiting_approval"
    FAILED = "failed"
    DUPLICATE = "duplicate"


def new_task_id() -> str:
    """Return a new task id (one id format for every component)."""
    return f"task-{uuid.uuid4().hex}"


def new_call_id() -> str:
    """Return a new tool call id."""
    return f"call-{uuid.uuid4().hex}"


def utcnow() -> datetime:
    """Return the current time in UTC (timezone aware)."""
    return datetime.now(UTC)


@dataclass(frozen=True, slots=True)
class AgentIdentity:
    """Who is acting, and the highest level it was granted for this task."""

    agent_id: str
    granted: PermissionLevel


@dataclass(slots=True)
class ToolCall:
    """One Home Assistant service call requested by an agent."""

    domain: str
    service: str
    entity_ids: list[str]
    data: dict[str, Any] = field(default_factory=dict)
    task_id: str = field(default_factory=new_task_id)
    call_id: str = field(default_factory=new_call_id)
    reason: str = ""
    # Added for the unification of execution paths; every one is optional and
    # a call without them behaves as before.
    origin: str = ""  # which path asked: "llm-conversation", "sentinel", ...
    context: Any = None  # the Home Assistant Context (who, for the logbook)
    idempotency_key: str | None = None  # the same key twice runs once
    timeout_s: float | None = None  # overrides the gateway's call timeout
    cancel_on_timeout: bool = True  # False: wait for a slow call, do not cut it
    approval_evidence: str | None = None  # e.g. "pin:Marko" (never the secret)
    # A named budget of its own (see Gateway ``pool_limits``). Empty: the shared
    # hourly budget. A pool never raises the shared budget and never lets a call
    # past the other checks; it only keeps a routine, harmless call (a volume
    # that has to come back) from using up what the other agents need.
    budget_pool: str = ""

    @property
    def tool_id(self) -> str:
        """Return the tool id, e.g. ``light.turn_on``."""
        return f"{self.domain}.{self.service}"


@dataclass(slots=True)
class Statement:
    """One labelled statement inside a decision record."""

    kind: StatementKind
    text: str


@dataclass(slots=True)
class DecisionRecord:
    """Everything an important decision must carry (spec section 2)."""

    task_id: str
    inputs: dict[str, Any]
    context: list[str] = field(default_factory=list)
    model: str | None = None
    reasoning: list[Statement] = field(default_factory=list)
    plan: list[str] = field(default_factory=list)
    required_permission: PermissionLevel | None = None
    actions: list[dict[str, Any]] = field(default_factory=list)
    verification: str | None = None
    created_at: datetime = field(default_factory=utcnow)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dict."""
        out = asdict(self)
        out["created_at"] = self.created_at.isoformat()
        if self.required_permission is not None:
            out["required_permission"] = self.required_permission.name
        out["reasoning"] = [
            {"kind": s.kind.value, "text": s.text} for s in self.reasoning
        ]
        return out
