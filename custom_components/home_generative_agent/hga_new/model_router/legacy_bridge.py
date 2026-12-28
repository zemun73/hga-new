"""
Last-resort chat member for the old HGA model chain.

When every configured provider of the old chat chain fails (for example the
Gemini free quota is spent), the chain can end in OpenCode's free models
(``iceman-free``, then ``big-pickle``) through the HGA NEW router.

OpenCode sessions run without tools, so this member only answers in text. It
cannot control a device, and it is told so: the reply must never claim that an
action was done. It is never the first choice and never loosens anything: tool
calls of the old chain still go through their own guards and the Gateway.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, cast

from homeassistant.exceptions import HomeAssistantError
from langchain_core.messages import AIMessage

from .errors import NoModelAvailableError
from .router import TaskProfile

if TYPE_CHECKING:
    from collections.abc import Callable

    from .router import ModelRouter

LOGGER = logging.getLogger(__name__)

PROVIDER_ID = "hga_new_opencode"
DEPLOYMENT = "cloud"

NO_TOOLS_NOTICE = (
    "IMPORTANT: the normal AI models are unavailable right now, so you are a "
    "reserve model without any tools. You cannot control devices, read "
    "sensors or change anything. Answer only in plain text. Never say or "
    "suggest that you performed an action; if the user asks for one, say you "
    "cannot do it at the moment and to try again later."
)

_ROLES = {"human": "user", "ai": "assistant", "system": "system"}


def _text(content: Any) -> str:
    """Return the text of a message content (string or list of blocks)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type", "text") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return "" if content is None else str(content)


def _one_message(item: Any) -> dict[str, str] | None:
    """Convert one LangChain message, tuple or dict to a role/content dict."""
    if isinstance(item, str):
        return {"role": "user", "content": item}
    if isinstance(item, tuple) and len(item) == 2:  # noqa: PLR2004
        role, content = item
        return {"role": _ROLES.get(str(role), str(role)), "content": _text(content)}
    if isinstance(item, dict):
        role = str(item.get("role", "user"))
        return {"role": _ROLES.get(role, role), "content": _text(item.get("content"))}
    kind = getattr(item, "type", None)
    if kind is None:
        return None
    if kind == "tool":
        return {
            "role": "user",
            "content": f"[tool result] {_text(cast('Any', item).content)}",
        }
    return {
        "role": _ROLES.get(str(kind), "user"),
        "content": _text(cast("Any", item).content),
    }


def to_router_messages(input_data: Any) -> list[dict[str, str]]:
    """Convert any LangChain model input to router chat messages."""
    items = input_data if isinstance(input_data, list) else [input_data]
    out: list[dict[str, str]] = []
    for item in items:
        converted = _one_message(item)
        if converted and converted["content"]:
            out.append(converted)
    return out


class OpenCodeRouterChatModel:
    """Text-only chat member that answers through the HGA NEW model router."""

    def __init__(self, get_router: Callable[[], ModelRouter | None]) -> None:
        """``get_router`` is looked up per call: HGA NEW starts after the chain."""
        self._get_router = get_router

    def bind_tools(self, _tools: list[Any], **_kwargs: Any) -> OpenCodeRouterChatModel:
        """Accept the call and ignore the tools: this member never uses them."""
        return self

    def with_config(self, *_args: Any, **_kwargs: Any) -> OpenCodeRouterChatModel:
        """Nothing to configure: OpenCode sets its own sampling."""
        return self

    async def ainvoke(
        self,
        input_data: Any,
        config: dict[str, Any] | None = None,  # noqa: ARG002
        **_kwargs: Any,
    ) -> AIMessage:
        """Answer with iceman-free, then big-pickle; raise when neither can."""
        router = self._get_router()
        if router is None:
            msg = "OpenCode reserve is not running (HGA NEW is not loaded)"
            raise HomeAssistantError(msg)
        LOGGER.warning(
            "All normal chat models failed; answering with the OpenCode reserve "
            "(text only, no device control)"
        )
        messages = to_router_messages(input_data)
        messages.insert(0, {"role": "system", "content": NO_TOOLS_NOTICE})
        try:
            routed = await router.complete(TaskProfile.FAST, messages)
        except NoModelAvailableError as err:
            msg = f"OpenCode reserve models unavailable: {err}"
            raise HomeAssistantError(msg) from err
        return AIMessage(content=routed.result.text)
