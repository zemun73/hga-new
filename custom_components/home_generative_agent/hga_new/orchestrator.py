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
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .music.models import fold

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from .gateway.audit import AuditLog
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


class AgentOrchestrator:
    """Routes one sentence to the agent that owns it."""

    def __init__(self, audit: AuditLog) -> None:
        """Start with no agents."""
        self._audit = audit
        self._agents: list[AgentSpec] = []
        self.routes: dict[str, int] = {}

    def register(self, spec: AgentSpec) -> None:
        """Add (or replace) an agent."""
        self._agents = [a for a in self._agents if a.name != spec.name]
        self._agents.append(spec)
        self._agents.sort(key=lambda a: a.priority)

    @property
    def agents(self) -> list[AgentSpec]:
        """Return the registered agents in routing order."""
        return list(self._agents)

    async def handle(self, text: str, *, source: str = "user") -> BrainReply:
        """Route ``text``; unhandled sentences are reported, never guessed."""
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
                return BrainReply(handled=False, agent=agent.name, ok=False)
            reply.agent = agent.name
            return reply
        self._audit.record("orchestrator_unrouted", source=source, text=text[:120])
        return BrainReply(handled=False)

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
        }


_AIR_WORDS = re.compile(
    r"\b(pm|vazduh\w*|vlaznost\w*|vlaznos\w*|temperatur\w*|ovlazivac\w*|"
    r"precisc\w*|klim\w*|air|humidity|purifier|humidifier|temperature)\b"
)


def is_air_question(text: str) -> bool:
    """Return whether a sentence asks about air, humidity or temperature."""
    f = fold(text)
    return bool(_AIR_WORDS.search(f)) and bool(
        re.search(
            r"\b(kolik\w*|kakv\w*|kako|stanje|status|sta|how|what|is|da li|koliko)\b", f
        )
    )
