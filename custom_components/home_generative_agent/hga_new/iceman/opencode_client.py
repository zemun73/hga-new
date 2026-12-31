# ruff: noqa: ASYNC109, PLR0913  # timeouts are forwarded to aiohttp by design
"""
Client for the OpenCode app's LAN API (OpenCode V2 server).

Interface used, as documented by OpenCode (https://opencode.ai/docs/server,
openapi.json) and the Home Assistant app (magnusoverli/opencode, DOCS.md):

- HTTP Basic auth, user ``opencode``, password = the app's ``lan_password``
- ``GET  /api/info``                                   health/identity
- ``POST /api/session``                                {title, model, permissions}
- ``POST /api/session/{id}/prompt``                    {text}; returns once queued
- ``POST /api/experimental/session/{id}/wait``         204 when the agent stopped
- ``GET  /api/session/{id}/message``                   {data: [...], cursor}
- ``POST /api/session/{id}/interrupt``

``Model.Ref`` is ``{"id": <model>, "providerID": <provider>}``;
``Permission.Rule`` is ``{"action", "resource", "effect"}`` with effect
``allow|deny|ask``.

It is also a router ``ChatAdapter`` for provider ``opencode``: each chat call
runs in a fresh session whose permissions deny every tool, so the model can
only answer in text. If a tool still shows up in the answer, the call fails
closed (``BadRequestError``) and the session is interrupted.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
import time
from typing import TYPE_CHECKING, Any, cast

import aiohttp

from ..model_router.adapters import ChatResult, classify_http_error  # noqa: TID252
from ..model_router.errors import (  # noqa: TID252
    BadRequestError,
    ModelGoneError,
    RateLimitedError,
    TransientError,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..model_router.http import HttpResponse, HttpTransport  # noqa: TID252

PROVIDER = "opencode"
_LIMIT_WORDS = re.compile(
    r"usage limit|rate limit|quota|too many requests", re.IGNORECASE
)
LAN_USER = "opencode"
# Deny every action on every resource: the session may only produce text.
DENY_ALL: list[dict[str, str]] = [{"action": "*", "resource": "*", "effect": "deny"}]


def model_ref(model: str) -> dict[str, str]:
    """
    Return OpenCode's ``Model.Ref`` for ``model``.

    ``iceman-free`` means the OpenCode Zen provider; ``provider/model`` (for
    example ``opencode-go/kimi-k2`` or ``anthropic/claude-sonnet-5``) names
    any provider connected in the OpenCode app, including paid ones.
    """
    if "/" in model:
        provider, _, model_id = model.partition("/")
        return {"id": model_id, "providerID": provider}
    return {"id": model, "providerID": PROVIDER}


def render_messages(messages: list[dict[str, Any]]) -> str:
    """Flatten chat messages into one prompt (OpenCode takes plain text)."""
    parts: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "user")).upper()
        content = msg.get("content")
        if isinstance(content, list):
            content = "\n".join(
                str(c.get("text", "")) for c in content if isinstance(c, dict)
            )
        parts.append(f"### {role}\n{content}")
    return "\n\n".join(parts)


class OpenCodeClient:
    """Talk to one OpenCode app; also usable as the router's ChatAdapter."""

    provider = PROVIDER

    def __init__(
        self,
        base_url: str,
        password: str,
        transport: HttpTransport,
        *,
        permissions: list[dict[str, str]] | None = None,
        poll_interval_s: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """``base_url`` is the app's server URL (proxy or direct-subnet)."""
        self._base = base_url.rstrip("/")
        self._auth = aiohttp.BasicAuth(LAN_USER, password)
        self._http = transport
        self._permissions = permissions if permissions is not None else DENY_ALL
        self._poll = poll_interval_s
        self._clock = clock
        self._stopping: set[asyncio.Future[None]] = set()

    def __repr__(self) -> str:
        """Never show the password."""
        return f"OpenCodeClient({self._base!r})"

    async def _req(
        self, method: str, path: str, *, json: Any = None, timeout: float = 30.0
    ) -> HttpResponse:
        resp = await self._http.request(
            method, f"{self._base}{path}", json=json, timeout=timeout, auth=self._auth
        )
        if resp.status >= 400:  # noqa: PLR2004
            raise classify_http_error(resp, PROVIDER)
        return resp

    async def info(self) -> dict[str, Any]:
        """Return the server identity and readiness (``/api/info``)."""
        resp = await self._req("GET", "/api/info")
        return resp.json if isinstance(resp.json, dict) else {}

    async def list_models(self) -> list[dict[str, Any]]:
        """Return the models the OpenCode app offers (``GET /api/model``)."""
        resp = await self._req("GET", "/api/model")
        data = resp.json.get("data") if isinstance(resp.json, dict) else resp.json
        out: list[dict[str, Any]] = []
        for item in data or []:
            if not isinstance(item, dict):
                continue
            cost = item.get("cost") if isinstance(item.get("cost"), dict) else {}
            out.append(
                {
                    "model": f"{item.get('providerID')}/{item.get('id')}",
                    "name": item.get("name"),
                    "status": item.get("status"),
                    "enabled": item.get("enabled"),
                    "free": not any(
                        isinstance(v, (int, float)) and v > 0
                        for v in cast("dict[str, Any]", cost).values()
                    ),
                }
            )
        return out

    async def create_session(self, model: str, *, title: str) -> str:
        """Create a tool-less session for ``model``; return its id."""
        body = {
            "title": title[:120],
            "model": model_ref(model),
            "permissions": self._permissions,
        }
        resp = await self._req("POST", "/api/session", json=body)
        data = resp.json.get("data") if isinstance(resp.json, dict) else None
        sid = data.get("id") if isinstance(data, dict) else None
        if not isinstance(sid, str) or not sid.startswith("ses"):
            msg = "OpenCode did not return a session id"
            raise TransientError(msg, provider=PROVIDER)
        return sid

    async def prompt(self, session_id: str, text: str) -> None:
        """Queue one user message (returns before the agent answers)."""
        await self._req(
            "POST", f"/api/session/{session_id}/prompt", json={"text": text}
        )

    async def interrupt(self, session_id: str) -> None:
        """Stop a running agent; errors are ignored (best effort)."""
        try:
            await self._req("POST", f"/api/session/{session_id}/interrupt", json={})
        except Exception:  # noqa: BLE001
            return

    async def messages(self, session_id: str) -> list[dict[str, Any]]:
        """Return the session's messages (first page is enough here)."""
        resp = await self._req("GET", f"/api/session/{session_id}/message")
        data = resp.json.get("data") if isinstance(resp.json, dict) else None
        return [m for m in data or [] if isinstance(m, dict)]

    @staticmethod
    def last_assistant(messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        """Return the newest assistant message."""
        for msg in reversed(messages):
            if msg.get("type") == "assistant":
                return msg
        return None

    async def _wait(self, session_id: str, timeout: float) -> dict[str, Any]:
        """Wait for the agent to stop; fall back to polling if wait is missing."""
        deadline = self._clock() + timeout
        # The experimental route may be absent or changed: poll instead.
        with contextlib.suppress(ModelGoneError, BadRequestError):
            await self._req(
                "POST",
                f"/api/experimental/session/{session_id}/wait",
                json=None,
                timeout=timeout,
            )
        while True:
            msg = self.last_assistant(await self.messages(session_id))
            if msg is not None and (msg.get("finish") or msg.get("error")):
                return msg
            if self._clock() >= deadline:
                await self.interrupt(session_id)
                msg_ = f"OpenCode did not finish within {timeout:.0f}s"
                raise TransientError(msg_, provider=PROVIDER)
            await asyncio.sleep(self._poll)

    async def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,  # noqa: ARG002 - set by OpenCode
        temperature: float | None = None,  # noqa: ARG002
        response_json: bool = False,  # noqa: ARG002 - asked for in the prompt
        timeout: float = 180.0,
    ) -> ChatResult:
        """Run one prompt in a fresh tool-less session and return the text."""
        if tools:
            msg = "tool calling is not offered through OpenCode sessions"
            raise BadRequestError(msg, provider=PROVIDER)
        started = self._clock()
        sid = await self.create_session(model, title="HGA ICEMAN task")
        try:
            await self.prompt(sid, render_messages(messages))
            msg = await self._wait(sid, timeout)
        except asyncio.CancelledError:
            # Another model answered first: do not leave this one working.
            stop = asyncio.ensure_future(self.interrupt(sid))
            self._stopping.add(stop)
            stop.add_done_callback(self._stopping.discard)
            raise
        if msg.get("error"):
            err = msg["error"]
            text = str(err.get("message") if isinstance(err, dict) else err)
            if _LIMIT_WORDS.search(text):
                # e.g. "Free usage limit reached": cool the model down instead
                # of counting it towards the circuit breaker.
                raise RateLimitedError(f"model limit: {text}"[:300], provider=PROVIDER)
            raise TransientError(f"model error: {text}"[:300], provider=PROVIDER)
        content = msg.get("content") or []
        if any(isinstance(c, dict) and c.get("type") == "tool" for c in content):
            await self.interrupt(sid)
            text = "session used a tool despite deny-all permissions"
            raise BadRequestError(text, provider=PROVIDER)
        text = "".join(
            str(c.get("text", ""))
            for c in content
            if isinstance(c, dict) and c.get("type") == "text"
        )
        tokens: dict[str, Any] = (
            msg["tokens"] if isinstance(msg.get("tokens"), dict) else {}
        )
        return ChatResult(
            text=text,
            model=model if "/" in model else f"{PROVIDER}/{model}",
            prompt_tokens=tokens.get("input"),
            completion_tokens=tokens.get("output"),
            latency_s=self._clock() - started,
        )
