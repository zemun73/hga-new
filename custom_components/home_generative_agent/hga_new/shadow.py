"""
Shadow checks: ask the gateway what it would do, let the old path go on.

Each old path that acts on Home Assistant calls ``observe`` just before its own
call. The gateway says what it would have done and the answer is counted and
kept in the audit log; nothing is blocked, changed or delayed beyond one quick
lookup. A failure here is swallowed: the old path must behave as before.

Secrets never enter: only the service, the target entities and the origin are
passed, never service data (an alarm code travels in data).
"""

from __future__ import annotations

import asyncio
import logging
from collections import Counter, deque
from typing import TYPE_CHECKING, Any

from .types import AgentIdentity, PermissionLevel, ToolCall

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from .gateway import ToolGateway

LOGGER = logging.getLogger(__name__)

DATA_KEY = "hga_new_shadow"
MODES = ("off", "shadow")  # "enforce" is a later step, after the results are read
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

    def set_mode(self, origin: str, mode: str) -> None:
        """Set one origin (or ``*`` for all) to ``off`` or ``shadow``."""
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
    ) -> None:
        """Record what the gateway would say; never raise, never block."""
        if self.modes.get(origin, "off") == "off":
            return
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
            return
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
) -> None:
    """Shadow-check one call from an old path; a no-op until the brain is up."""
    shadow = _find(hass)
    if shadow is None:
        return
    ids = [entity_ids] if isinstance(entity_ids, str) else list(entity_ids or [])
    await shadow.observe(origin, domain, service, ids)


async def observe_tool(
    hass: HomeAssistant, origin: str, tool_name: str, tool_args: dict[str, Any]
) -> None:
    """Shadow-check an LLM tool call: one check per service call the intent makes."""
    # Late: the agent package imports this module.
    from custom_components.home_generative_agent.agent.helpers import (  # noqa: PLC0415
        intent_service_calls,
    )

    shadow = _find(hass)
    if shadow is None or shadow.modes.get(origin, "off") == "off":
        return
    try:
        calls = intent_service_calls(hass, tool_name, tool_args)
    except Exception:  # noqa: BLE001 - never break the tool call
        calls = None
    if not calls:
        # Not an actuating intent, or its targets cannot be read: nothing to judge.
        shadow.counts[f"{origin}:unresolved"] += 1
        return
    for call in calls:
        if call.entity_id:
            await shadow.observe(origin, call.domain, call.service, [call.entity_id])
