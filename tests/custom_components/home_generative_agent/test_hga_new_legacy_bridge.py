# ruff: noqa: S101
"""The old chat chain ends in OpenCode's free models through the router."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from homeassistant.exceptions import HomeAssistantError
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from custom_components.home_generative_agent.core.fallback import FallbackChatModel
from custom_components.home_generative_agent.hga_new.model_router import (
    NoModelAvailableError,
)
from custom_components.home_generative_agent.hga_new.model_router.legacy_bridge import (
    NO_TOOLS_NOTICE,
    OpenCodeRouterChatModel,
    to_router_messages,
)


class _Failing:
    """A primary provider whose quota is spent."""

    async def ainvoke(self, *_a: object, **_k: object) -> None:
        msg = "429 quota exceeded"
        raise HomeAssistantError(msg)


def _router(text: str = "ok") -> SimpleNamespace:
    router = SimpleNamespace()
    router.complete = AsyncMock(
        return_value=SimpleNamespace(result=SimpleNamespace(text=text))
    )
    return router


def test_message_conversion() -> None:
    out = to_router_messages(
        [SystemMessage("s"), HumanMessage("h"), AIMessage("a"), "plain"]
    )
    assert [m["role"] for m in out] == ["system", "user", "assistant", "user"]


@pytest.mark.asyncio
async def test_answers_text_with_no_tools_notice() -> None:
    router = _router("bok")
    model = OpenCodeRouterChatModel(lambda: router)
    result = await model.bind_tools([object()]).ainvoke([HumanMessage("zdravo")])
    assert result.content == "bok"
    sent = router.complete.await_args.args[1]
    assert sent[0] == {"role": "system", "content": NO_TOOLS_NOTICE}
    assert "tools" not in router.complete.await_args.kwargs


@pytest.mark.asyncio
async def test_missing_router_or_no_model_raises() -> None:
    with pytest.raises(HomeAssistantError):
        await OpenCodeRouterChatModel(lambda: None).ainvoke("x")
    router = _router()
    router.complete.side_effect = NoModelAvailableError("none")
    with pytest.raises(HomeAssistantError):
        await OpenCodeRouterChatModel(lambda: router).ainvoke("x")


@pytest.mark.asyncio
async def test_chain_falls_to_opencode_when_primary_fails() -> None:
    router = _router("rezerva")
    chain = [
        (_Failing(), "cloud", "gemini"),
        (OpenCodeRouterChatModel(lambda: router), "cloud", "hga_new_opencode"),
    ]
    result = await FallbackChatModel(chain).ainvoke([HumanMessage("hej")])
    assert result.content == "rezerva"
    router.complete.assert_awaited_once()
