"""
Gateway checks for the old paths: watch them, or hold them to its answer.

Each old path that acts on Home Assistant calls ``observe`` just before its own
call. The gateway says what it would do and the answer is counted and kept in
the audit log.

- ``shadow`` (the start value): nothing is blocked or changed, and a failure
  here is swallowed; the old path behaves as before.
- ``enforce``: a call the gateway denies is not made, and neither is one it
  could not judge. "Needs approval" does not block: the old paths have their
  own PIN and approval steps. Nor does a missing grant when the user asked for
  the action in person: grants limit what agents do by themselves.

Secrets never enter: only the service, the target entities and the origin are
passed, never service data (an alarm code travels in data).
"""

from __future__ import annotations

import asyncio
import logging
from collections import Counter, deque
from typing import TYPE_CHECKING, Any

from .types import AgentIdentity, ExecutionOutcome, PermissionLevel, ToolCall

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from .gateway import ToolGateway

LOGGER = logging.getLogger(__name__)

DATA_KEY = "hga_new_shadow"
MODES = ("off", "shadow", "enforce")
ORIGINS = (
    "llm-conversation",
    "llm-pending-action",
    "alarm",
    "sentinel",
    "undo",
    "automation-writer",
    "camera",
    "notification",
)
# The user asked for these in person.
_ASKED = frozenset({"llm-conversation", "llm-pending-action", "alarm", "undo"})
_UNJUDGED = "the gateway could not check this call"
_TIMEOUT_S = 1.0
_RECENT = 50

# An old path is judged as the agent it stands for.
_AGENT_OF = {
    "llm-conversation": "iceman",
    "llm-pending-action": "iceman",
    "alarm": "iceman",
    "sentinel": "sentinel",
    "undo": "sentinel",
    "automation-writer": "iceman",
    "camera": "iceman",
    "notification": "watchdog",
}


class Shadow:
    """The shadow state for one Home Assistant instance."""

    def __init__(self, gateway: ToolGateway) -> None:
        """Hold the gateway and start with every origin in shadow mode."""
        self.gateway = gateway
        self.modes: dict[str, str] = dict.fromkeys(ORIGINS, "shadow")
        self.counts: Counter[str] = Counter()
        self.recent: deque[dict[str, Any]] = deque(maxlen=_RECENT)
        self.other_tools: Counter[str] = Counter()  # tools it has no list for

    def note_tool(self, tool_name: str) -> None:
        """Count a tool the gate cannot judge, by name."""
        name = tool_name[:80]
        if name in self.other_tools or len(self.other_tools) < _RECENT:
            self.other_tools[name] += 1

    def set_mode(self, origin: str, mode: str) -> None:
        """Set one origin (or ``*`` for all) to one of ``MODES``."""
        if mode not in MODES:
            msg = f"mode must be one of {MODES}"
            raise ValueError(msg)
        for o in ORIGINS if origin == "*" else (origin,):
            if o not in self.modes:
                msg = f"unknown origin {o}"
                raise ValueError(msg)
            self.modes[o] = mode

    async def observe(
        self, origin: str, domain: str, service: str, entity_ids: list[str]
    ) -> str | None:
        """Record the gateway's answer; return why the call must not be made."""
        mode = self.modes.get(origin, "off")
        if mode == "off":
            return None
        agent = _AGENT_OF.get(origin, origin)
        try:
            ident = AgentIdentity(agent, PermissionLevel.CONTROLLED_EXECUTION)
            call = ToolCall(
                domain=domain,
                service=service,
                entity_ids=[str(e) for e in entity_ids],
                origin=origin,
                reason="shadow",
            )
            verdict = await asyncio.wait_for(
                self.gateway.async_authorize(ident, call), _TIMEOUT_S
            )
        except Exception:
            self.counts[f"{origin}:error"] += 1
            LOGGER.debug("Shadow check failed for %s", origin, exc_info=True)
            return _UNJUDGED if mode == "enforce" else None
        key = "allow" if verdict.allowed else "would_block"
        self.counts[f"{origin}:{key}"] += 1
        if not verdict.allowed:
            self.recent.append(
                {
                    "origin": origin,
                    "tool": f"{domain}.{service}",
                    "entities": list(call.entity_ids)[:5],
                    "would": verdict.outcome.value if verdict.outcome else "",
                    "reason": verdict.reason,
                }
            )
            if (
                mode == "enforce"
                and verdict.outcome is ExecutionOutcome.DENIED
                and not (verdict.lacks_level and origin in _ASKED)
            ):
                self.counts[f"{origin}:blocked"] += 1
                LOGGER.warning(
                    "Gateway blocked %s.%s from %s: %s",
                    domain,
                    service,
                    origin,
                    verdict.reason,
                )
                return verdict.reason or "denied"
        return None

    def summary(self) -> dict[str, Any]:
        """Return modes, per-origin counts and the latest would-block cases."""
        by_origin: dict[str, dict[str, int]] = {}
        for key, n in self.counts.items():
            origin, _, what = key.rpartition(":")
            by_origin.setdefault(origin, {})[what] = n
        return {
            "modes": dict(self.modes),
            "counts": by_origin,
            "would_block": list(self.recent),
            "other_tools": dict(self.other_tools),
        }


def install(hass: HomeAssistant, shadow: Shadow | None) -> None:
    """Make the shadow reachable from the old paths (None removes it)."""
    if shadow is None:
        hass.data.pop(DATA_KEY, None)
    else:
        hass.data[DATA_KEY] = shadow


def _find(hass: HomeAssistant) -> Shadow | None:
    """Return the installed shadow; anything else (a test double) is none."""
    try:
        found = hass.data.get(DATA_KEY)
    except Exception:  # noqa: BLE001 - the old path must not notice
        return None
    return found if isinstance(found, Shadow) else None


async def observe(
    hass: HomeAssistant,
    origin: str,
    domain: str,
    service: str,
    entity_ids: list[str] | str | None,
) -> str | None:
    """
    Check one call from an old path; return why it must not be made, or None.

    A no-op until the brain is up.
    """
    shadow = _find(hass)
    if shadow is None:
        return None
    ids = [entity_ids] if isinstance(entity_ids, str) else list(entity_ids or [])
    return await shadow.observe(origin, domain, service, ids)


async def observe_tool(
    hass: HomeAssistant, origin: str, tool_name: str, tool_args: dict[str, Any]
) -> str | None:
    """
    Check an LLM tool call, once per service call the intent makes.

    Return why the tool must not run, or None.
    """
    # Late: the agent package imports this module.
    from custom_components.home_generative_agent.agent.tool_targets import (  # noqa: PLC0415
        tool_calls,
    )

    shadow = _find(hass)
    if shadow is None or (mode := shadow.modes.get(origin, "off")) == "off":
        return None
    try:
        kind, calls = tool_calls(hass, tool_name, tool_args)
    except Exception:  # noqa: BLE001 - never break the tool call
        kind, calls = "unresolved", []
    if not calls:
        # read: it only asks. no_target: Home Assistant refuses it itself.
        # other: a tool this gate has no list for, kept by name to be read later.
        shadow.counts[f"{origin}:{kind}"] += 1
        if kind == "other":
            shadow.note_tool(tool_name)
        if kind == "unresolved" and mode == "enforce":
            shadow.counts[f"{origin}:blocked"] += 1
            LOGGER.warning("Blocked %s: its targets could not be read", tool_name)
            return _UNJUDGED
        return None
    denied = None
    for call in calls:
        if call.entity_id:
            why = await shadow.observe(
                origin, call.domain, call.service, [call.entity_id]
            )
            denied = denied or why
    return denied
