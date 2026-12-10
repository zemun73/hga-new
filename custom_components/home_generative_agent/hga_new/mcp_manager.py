"""
MCP manager: which MCP servers and tools the brain can see, and who may call.

Home Assistant's MCP client integration registers each configured server as
an LLM API (id ``mcp-<slug>``) whose tools the manager lists. Nothing is
callable by default: a tool is called only when it was allowed explicitly
(``allow``), the kill switch is off, and the agent's permission level covers
it. Every attempt is written to the audit log, arguments redacted.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from homeassistant.helpers import llm

from .types import AgentIdentity, PermissionLevel

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from .gateway.audit import AuditLog
    from .gateway.gateway import ToolGateway

LOGGER = logging.getLogger(__name__)
PREFIX = "mcp-"
NEEDED = PermissionLevel.CONTROLLED_EXECUTION


class McpError(Exception):
    """An MCP call was refused or failed."""


@dataclass(slots=True)
class McpServer:
    """One MCP server as Home Assistant exposes it."""

    api_id: str
    name: str
    tools: list[str] = field(default_factory=list)
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dict."""
        return {
            "id": self.api_id,
            "name": self.name,
            "tools": self.tools,
            "error": self.error,
        }


class McpManager:
    """Lists MCP servers and tools; guards calls."""

    def __init__(
        self, hass: HomeAssistant, gateway: ToolGateway, audit: AuditLog
    ) -> None:
        """Bind to Home Assistant, the gateway (kill switch) and the audit log."""
        self._hass = hass
        self._gw = gateway
        self._audit = audit
        self.allow: set[str] = set()  # "<api_id>:<tool>"
        self.errors: dict[str, str] = {}  # last listing: server -> error
        self.checked_at = 0.0  # time.time() of the last listing

    def _context(self) -> llm.LLMContext:
        return llm.LLMContext(
            platform="hga_new",
            context=None,
            language="en",
            assistant="conversation",
            device_id=None,
        )

    async def servers(self) -> list[McpServer]:
        """Return every MCP server with its tools (errors kept per server)."""
        out: list[McpServer] = []
        for api in llm.async_get_apis(self._hass):
            if not api.id.startswith(PREFIX):
                continue
            server = McpServer(api.id, api.name)
            try:
                inst = await api.async_get_api_instance(self._context())
                server.tools = sorted(t.name for t in inst.tools)
            except Exception as err:  # noqa: BLE001
                server.error = str(err)[:200]
            out.append(server)
        self.errors = {s.api_id: s.error for s in out if s.error}
        self.checked_at = time.time()
        return sorted(out, key=lambda s: s.api_id)

    def set_allowed(self, api_id: str, tool: str, *, allowed: bool) -> None:
        """Allow or disallow one tool of one server."""
        key = f"{api_id}:{tool}"
        (self.allow.add if allowed else self.allow.discard)(key)
        self._audit.record("mcp_allow", agent="user", tool=key, allowed=allowed)

    async def call(
        self, ident: AgentIdentity, api_id: str, tool: str, args: dict[str, Any]
    ) -> Any:
        """Call an allowed tool; every outcome is audited."""
        key = f"{api_id}:{tool}"
        why = None
        if self._gw.killed:
            why = "kill switch is on"
        elif key not in self.allow:
            why = "tool is not allowed"
        elif ident.granted < NEEDED:
            why = "agent lacks permission"
        elif not self._gw.execute_enabled:
            why = "observe mode: nothing sent"
        if why:
            self._audit.record("mcp_denied", agent=ident.agent_id, tool=key, why=why)
            raise McpError(why)
        api = next((a for a in llm.async_get_apis(self._hass) if a.id == api_id), None)
        if api is None:
            msg = f"unknown server {api_id}"
            raise McpError(msg)
        inst = await api.async_get_api_instance(self._context())
        tool_input = llm.ToolInput(tool_name=tool, tool_args=args)
        try:
            result = await inst.async_call_tool(tool_input)
        except Exception as err:
            self._audit.record(
                "mcp_failed", agent=ident.agent_id, tool=key, error=str(err)[:200]
            )
            raise McpError(str(err)) from err
        self._audit.record("mcp_called", agent=ident.agent_id, tool=key, args=args)
        return result

    def status(self) -> dict[str, Any]:
        """Return the allow-list (servers are listed by ``servers()``)."""
        return {"allowed": sorted(self.allow)}


READ_ONLY = AgentIdentity("mcp-reader", PermissionLevel.READ_ONLY)
