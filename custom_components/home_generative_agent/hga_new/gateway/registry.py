"""
Who may act: the agent registry.

An ``AgentIdentity`` is only a name and a level; anything in the process can make
one. The registry is the list of identities the brain actually issues, each with a
ceiling (the highest level it may ever be granted) and, optionally, the service
domains it may touch. The gateway can check a call's identity against it.

Until the registry is set to *strict*, an identity that is not on the list is only
reported in the audit log (once per agent), never refused: the list is built
before it is enforced.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..types import AgentIdentity, PermissionLevel  # noqa: TID252


@dataclass(frozen=True, slots=True)
class AgentCard:
    """What the registry knows about one agent."""

    agent_id: str
    ceiling: PermissionLevel
    domains: frozenset[str] | None = None  # None: any domain the policy allows
    description: str = ""


class AgentRegistry:
    """The identities the brain issues."""

    def __init__(self) -> None:
        """Start empty."""
        self._cards: dict[str, AgentCard] = {}

    def register(
        self,
        agent_id: str,
        ceiling: PermissionLevel,
        *,
        domains: frozenset[str] | set[str] | None = None,
        description: str = "",
    ) -> AgentCard:
        """Add (or replace) an agent."""
        card = AgentCard(
            agent_id,
            ceiling,
            frozenset(domains) if domains is not None else None,
            description,
        )
        self._cards[agent_id] = card
        return card

    def card(self, agent_id: str) -> AgentCard | None:
        """Return the card of an agent, if it is registered."""
        return self._cards.get(agent_id)

    def issue(self, agent_id: str, granted: PermissionLevel) -> AgentIdentity:
        """Return an identity for a registered agent, never above its ceiling."""
        card = self._cards[agent_id]
        return AgentIdentity(agent_id, min(granted, card.ceiling))

    def check(self, ident: AgentIdentity, domain: str) -> str | None:
        """Return why this identity may not touch ``domain``, or None."""
        card = self._cards.get(ident.agent_id)
        if card is None:
            return f"agent {ident.agent_id} is not registered"
        if ident.granted > card.ceiling:
            return (
                f"{ident.agent_id} is granted {ident.granted.name}, "
                f"its ceiling is {card.ceiling.name}"
            )
        if card.domains is not None and domain not in card.domains:
            return f"{ident.agent_id} may not use {domain}"
        return None

    def all(self) -> list[AgentCard]:
        """Return every card."""
        return list(self._cards.values())
