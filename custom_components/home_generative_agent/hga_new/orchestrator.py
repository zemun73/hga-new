"""
Agent orchestrator: one entry, the right agent, an auditable choice.

Agents register with a name, a permission level and two functions: ``wants``
(is this sentence mine?) and ``run``. The orchestrator asks them in priority
order, takes the first that wants it, records the routing decision in the
audit log and returns the answer. A sentence nobody wants is not answered
(``handled`` False), so the caller can hand it to the language model instead.
Agents never call each other: whatever changes the house still goes through
the Tool Gateway with the agent's own identity.
"""

from __future__ import annotations

import logging
import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .heard import HeardFixer
from .music.models import fold

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from .gateway.audit import AuditLog
    from .memory import WorkingMemory
    from .types import PermissionLevel

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class AgentSpec:
    """One registered agent."""

    name: str
    level: PermissionLevel
    description: str
    wants: Callable[[str], bool]
    run: Callable[[str], Awaitable[BrainReply]]
    priority: int = 50  # lower runs first


@dataclass(slots=True)
class BrainReply:
    """What the orchestrator answers."""

    handled: bool
    text: str = ""
    agent: str | None = None
    ok: bool = True
    asked: bool = False
    data: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class PlanStep:
    """One step of a plan: a sentence, the agent that owns it, how it ended."""

    text: str
    agent: str
    state: str = "pending"  # pending | done | failed | asked | skipped
    reply: str = ""

    def as_dict(self) -> dict[str, Any]:
        """Return the step as plain data."""
        return {
            "text": self.text,
            "agent": self.agent,
            "state": self.state,
            "reply": self.reply,
        }


FAILURE_RUN = 3  # this many failed requests in a row is a finding
FOLLOWUP_TTL_S = 300.0
# "again" in plain words; only while the last request is fresh, and it is routed
# like any other sentence (the Gateway still stops a duplicate of a recent call).
_FOLLOWUP = re.compile(
    r"(ponovi( to| opet)?|opet|jos jednom|isto( to)?|isto opet|repeat( that)?|again)"
)

# Words that put two requests in order ("pusti muziku pa ugasi svetlo").
_SEQUENCE = re.compile(
    r"\s*(?:,|;|\.)?\s+(?:pa|zatim|onda|posle toga|nakon toga|a zatim|then|and then)\s+"
    r"|\s*;\s*|\s+i\s+",
    re.IGNORECASE,
)


class AgentOrchestrator:
    """Routes one sentence to the agent that owns it."""

    def __init__(self, audit: AuditLog, working: WorkingMemory | None = None) -> None:
        """Start with no agents; ``working`` is the short-term context."""
        self._audit = audit
        self._working = working
        self._agents: list[AgentSpec] = []
        self.routes: dict[str, int] = {}
        self.outcomes: dict[str, deque[bool]] = {}
        self.unrouted = 0
        self.last_unrouted: tuple[str, float] | None = None  # (sentence, when)
        self._last: tuple[str, float] | None = None  # (request, when)
        self.heard = HeardFixer()

    def register(self, spec: AgentSpec) -> None:
        """Add (or replace) an agent."""
        self._agents = [a for a in self._agents if a.name != spec.name]
        self._agents.append(spec)
        self._agents.sort(key=lambda a: a.priority)

    @property
    def agents(self) -> list[AgentSpec]:
        """Return the registered agents in routing order."""
        return list(self._agents)

    def _remember(self, text: str, agent: str) -> None:
        """Keep what was asked, so "ponovi" means something and habits show."""
        self._last = (text, time.monotonic())
        if self._working is not None:
            self._working.note(f"zahtev ({agent}): {text[:120]}", ["brain", agent])

    def _resolve_followup(self, text: str) -> str:
        """Turn "ponovi" / "opet" into the last request while it is fresh."""
        if self._last is None or not _FOLLOWUP.fullmatch(fold(text).strip(" .!?")):
            return text
        last, at = self._last
        if time.monotonic() - at > FOLLOWUP_TTL_S:
            return text
        return last

    def heard_fix(self, text: str) -> str:
        """
        Return the sentence with a mis-heard verb repaired, or ``text`` as it is.

        Only when no rule owns the sentence as heard and a rule owns the
        repaired one ("Ustiti televizor" -> "pusti televizor").
        """
        owner = self._owner(text)
        if owner is not None and owner.name != "intent":
            return text
        fixed, repairs = self.heard.correct(text)
        if not repairs:
            return text
        new_owner = self._owner(fixed)
        if new_owner is None or new_owner.name == "intent":
            return text
        self.heard.note_attempt(repairs)
        self._audit.record(
            "heard_repaired",
            heard=text[:120],
            meant=fixed[:120],
            agent=new_owner.name,
        )
        return fixed

    async def handle(self, text: str, *, source: str = "user") -> BrainReply:
        """Route ``text``; unhandled sentences are reported, never guessed."""
        text = self._resolve_followup(text)
        text = self.heard_fix(text)
        for agent in self._agents:
            try:
                mine = agent.wants(text)
            except Exception:
                LOGGER.exception("agent %s failed to judge a sentence", agent.name)
                continue
            if not mine:
                continue
            self.routes[agent.name] = self.routes.get(agent.name, 0) + 1
            self._audit.record(
                "orchestrator_route",
                agent=agent.name,
                source=source,
                level=int(agent.level),
                text=text[:120],
            )
            try:
                reply = await agent.run(text)
            except Exception as err:
                LOGGER.exception("agent %s failed", agent.name)
                self._audit.record(
                    "orchestrator_failed", agent=agent.name, error=str(err)[:200]
                )
                self._outcome(agent.name, ok=False)
                self.heard.note_result(ok=False)
                return BrainReply(handled=False, agent=agent.name, ok=False)
            reply.agent = agent.name
            self._outcome(agent.name, ok=bool(reply.ok) or reply.asked)
            self.heard.note_result(ok=bool(reply.handled and reply.ok))
            if reply.handled and reply.ok and not reply.asked:
                self._remember(text, agent.name)
            return reply
        self.unrouted += 1
        self.last_unrouted = (text, time.monotonic())
        self._audit.record("orchestrator_unrouted", source=source, text=text[:120])
        return BrainReply(handled=False)

    def _outcome(self, agent: str, *, ok: bool) -> None:
        self.outcomes.setdefault(agent, deque(maxlen=FAILURE_RUN * 2)).append(ok)

    def failing_agents(self) -> dict[str, int]:
        """Return agents whose last ``FAILURE_RUN`` requests all failed."""
        return {
            name: len(runs)
            for name, runs in self.outcomes.items()
            if len(runs) >= FAILURE_RUN and not any(list(runs)[-FAILURE_RUN:])
        }

    def _owner(self, text: str) -> AgentSpec | None:
        for agent in self._agents:
            try:
                if agent.wants(text):
                    return agent
            except Exception:
                LOGGER.exception("agent %s failed to judge a sentence", agent.name)
        return None

    def plan_for(self, text: str) -> list[PlanStep] | None:
        """
        Split one request into ordered steps, or return ``None``.

        A request is a plan only when every part has an owner *and* at least
        two different agents are involved. Anything else is one sentence for one
        agent ("pusti Simon i Garfunkel" is not split), and a part nobody owns
        is never guessed at: the whole request stays unsplit.
        """
        parts = [
            p.strip(" ,.;") for p in _SEQUENCE.split(text) if p and p.strip(" ,.;")
        ]
        if len(parts) < 2:  # noqa: PLR2004
            return None
        steps: list[PlanStep] = []
        for part in parts:
            owner = self._owner(part)
            if owner is None:
                return None
            steps.append(PlanStep(part, owner.name))
        if len({s.agent for s in steps}) < 2:  # noqa: PLR2004
            return None
        return steps

    async def run_plan(
        self, steps: list[PlanStep], *, source: str = "user"
    ) -> BrainReply:
        """
        Run the steps in order and check each result before the next.

        A step that fails, is not handled, or asks the user a question stops
        the plan; the rest are marked skipped, not run on a guess. Every step is
        still routed through ``handle``, so each agent acts only through the
        Tool Gateway with its own identity. This is the one orchestrator
        sequencing work, not a second one.
        """
        self._audit.record(
            "orchestrator_plan",
            source=source,
            steps=[{"text": s.text[:80], "agent": s.agent} for s in steps],
        )
        stopped = ""
        replies: list[str] = []
        asked = False
        for step in steps:
            if stopped:
                step.state = "skipped"
                step.reply = stopped
                continue
            reply = await self.handle(step.text, source=source)
            step.reply = reply.text
            if reply.asked:
                step.state = "asked"
                asked = True
                stopped = f"waiting for an answer to: {step.text[:60]}"
            elif not reply.handled or not reply.ok:
                step.state = "failed"
                stopped = f"step failed: {step.text[:60]}"
            else:
                step.state = "done"
            if reply.text:
                replies.append(reply.text)
        ok = all(s.state == "done" for s in steps)
        self._audit.record(
            "orchestrator_plan_done",
            ok=ok,
            states=[s.state for s in steps],
        )
        return BrainReply(
            handled=any(s.state == "done" for s in steps),
            text=" ".join(replies),
            agent="plan",
            ok=ok,
            asked=asked,
            data={"steps": [s.as_dict() for s in steps]},
        )

    async def handle_request(self, text: str, *, source: str = "user") -> BrainReply:
        """Run a request as a plan when it is one, otherwise route it as it is."""
        steps = self.plan_for(text)
        if steps is not None:
            return await self.run_plan(steps, source=source)
        return await self.handle(text, source=source)

    def status(self) -> dict[str, Any]:
        """Return the agents and how often each was chosen."""
        return {
            "agents": [
                {
                    "name": a.name,
                    "level": int(a.level),
                    "priority": a.priority,
                    "description": a.description,
                }
                for a in self._agents
            ],
            "routes": dict(self.routes),
            "failing": self.failing_agents(),
            "heard": self.heard.status(),
        }


_AIR_WORDS = re.compile(
    r"\b(pm|vazduh\w*|vlaznost\w*|vlaznos\w*|temperatur\w*|ovlazivac\w*|"
    r"precisc\w*|klim\w*|air|humidity|purifier|humidifier|temperature)\b"
)


_PAST_WORDS = re.compile(
    r"\b(najvis\w*|najniz\w*|prosecn\w*|bil[aeio]|juce|jucer\w*|sinoc|"
    r"poslednj\w*|zadnj\w*|prosl\w*|tokom|trend\w*|history|yesterday|was)\b"
)


def is_air_question(text: str) -> bool:
    """Return whether a sentence asks about air, humidity or temperature now."""
    f = fold(text)
    if _PAST_WORDS.search(f):
        return False  # a question about the past goes to the assistant (history)
    return bool(_AIR_WORDS.search(f)) and bool(
        re.search(
            r"\b(kolik\w*|kak\w*|stanje|status|sta|how|what|is|da li|koliko)\b", f
        )
    )


_LIGHT_WORDS = re.compile(r"\b(svetl\w*|lamp\w*|osvetljen\w*|lux|lx|light\w*)\b")
_COMMAND_WORDS = re.compile(
    r"^\s*(molim\s+te\s+)?(upali|ugasi|pali|gasi|zatamni|zapali|pojacaj|smanji|"
    r"ukljuci|iskljuci|podesi|promeni|turn|switch|set|dim)\b"
)


def is_light_question(text: str) -> bool:
    """Return whether a sentence asks about the lights (never a command)."""
    f = fold(text)
    if _COMMAND_WORDS.search(f) or not _LIGHT_WORDS.search(f):
        return False
    return bool(
        re.search(
            r"\b(kolik\w*|kak\w*|stanje|status|sta|zasto|kako|da li|koje|koja|"
            r"which|what|why|is|are)\b|\?",
            f,
        )
    )
