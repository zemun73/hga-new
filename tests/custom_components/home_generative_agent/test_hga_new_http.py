# ruff: noqa: S101, ANN202
"""
HGA NEW adapters over real HTTP, against local fake servers.

These are simulation tests: the servers below imitate the documented
OpenAI-compatible and OpenCode V2 APIs. They exercise the real aiohttp
transport, authentication and parsing, but not the real providers.
"""

from __future__ import annotations

import base64
from typing import Any

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from custom_components.home_generative_agent.hga_new.iceman import (
    DENY_ALL,
    OpenCodeClient,
)
from custom_components.home_generative_agent.hga_new.model_router import (
    AiohttpTransport,
    AuthError,
    BadRequestError,
    OpenAICompatibleAdapter,
    RateLimitedError,
    TransientError,
)

PASSWORD = "test-lan-password-123"  # noqa: S105 - test value


@pytest.fixture
async def session(socket_enabled: None):  # noqa: ARG001
    async with aiohttp.ClientSession() as s:
        yield s


async def _serve(app: web.Application) -> TestServer:
    server = TestServer(app, host="127.0.0.1")
    await server.start_server()
    return server


# --------------------------------------------------------------------------
# OpenAI-compatible adapter
# --------------------------------------------------------------------------


def _openai_app(state: dict[str, Any]) -> web.Application:
    async def chat(request: web.Request) -> web.Response:
        state["auth"] = request.headers.get("Authorization")
        body = await request.json()
        state["body"] = body
        mode = state.get("mode", "ok")
        if mode == "429":
            return web.json_response(
                {"error": {"message": "rate limit"}},
                status=429,
                headers={"retry-after": "12"},
            )
        if mode == "401":
            return web.json_response({"error": {"message": "invalid key"}}, status=401)
        if mode == "200error":
            return web.json_response({"error": {"message": "upstream", "code": 503}})
        if mode == "500":
            return web.Response(status=500, text="boom")
        msg: dict[str, Any] = {"role": "assistant", "content": "zdravo"}
        if body.get("tools"):
            msg["tool_calls"] = [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "turn_on",
                        "arguments": '{"entity_id": "light.x"}',
                    },
                }
            ]
        return web.json_response(
            {
                "model": body["model"],
                "choices": [{"message": msg}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            }
        )

    async def models(_: web.Request) -> web.Response:
        return web.json_response(
            {
                "data": [
                    {
                        "id": "x/free:free",
                        "context_length": 32000,
                        "supported_parameters": ["tools", "temperature"],
                        "pricing": {"prompt": "0", "completion": "0"},
                    },
                    {"id": "models/gemini-x"},
                ]
            }
        )

    app = web.Application()
    app.router.add_post("/v1/chat/completions", chat)
    app.router.add_get("/v1/models", models)
    return app


async def test_openai_adapter_chat_tools_and_errors(session) -> None:
    state: dict[str, Any] = {}
    server = await _serve(_openai_app(state))
    try:
        adapter = OpenAICompatibleAdapter(
            "groq",
            "sk-test-123456789",
            AiohttpTransport(session),
            base_url=str(server.make_url("/v1")),
        )
        assert "sk-test" not in repr(adapter)
        res = await adapter.chat(
            "m1", [{"role": "user", "content": "hi"}], max_tokens=10
        )
        assert res.text == "zdravo"
        assert res.prompt_tokens == 5
        assert state["auth"] == "Bearer sk-test-123456789"
        assert state["body"]["max_tokens"] == 10

        res = await adapter.chat(
            "m1", [], tools=[{"type": "function", "function": {"name": "turn_on"}}]
        )
        assert res.tool_calls[0].name == "turn_on"
        assert res.tool_calls[0].arguments == {"entity_id": "light.x"}

        state["mode"] = "429"
        with pytest.raises(RateLimitedError) as rl:
            await adapter.chat("m1", [])
        assert rl.value.retry_after == 12

        state["mode"] = "401"
        with pytest.raises(AuthError):
            await adapter.chat("m1", [])

        state["mode"] = "200error"
        with pytest.raises(TransientError):
            await adapter.chat("m1", [])

        state["mode"] = "500"
        with pytest.raises(TransientError):
            await adapter.chat("m1", [])

        models = await adapter.list_models()
        assert models[0].model_id == "x/free:free"
        assert models[0].supports_tools is True
        assert models[0].free is True
        assert models[1].model_id == "gemini-x"
        assert models[1].supports_tools is None
    finally:
        await server.close()


async def test_transport_turns_connection_failure_into_transient(session) -> None:
    adapter = OpenAICompatibleAdapter(
        "groq", "k", AiohttpTransport(session), base_url="http://127.0.0.1:9/v1"
    )
    with pytest.raises(TransientError):
        await adapter.chat("m", [])


# --------------------------------------------------------------------------
# OpenCode V2 LAN API
# --------------------------------------------------------------------------


def _opencode_app(state: dict[str, Any]) -> web.Application:
    expected = "Basic " + base64.b64encode(f"opencode:{PASSWORD}".encode()).decode()

    @web.middleware
    async def auth(request: web.Request, handler):
        if request.headers.get("Authorization") != expected:
            return web.json_response({"error": "unauthorized"}, status=401)
        return await handler(request)

    async def info(_: web.Request) -> web.Response:
        return web.json_response({"version": "2.x", "ready": True})

    async def create(request: web.Request) -> web.Response:
        state["create"] = await request.json()
        return web.json_response({"data": {"id": "ses_1", "projectID": "p"}})

    async def prompt(request: web.Request) -> web.Response:
        state.setdefault("prompts", []).append(await request.json())
        return web.json_response({"data": {"id": "msg_u"}})

    async def wait(_: web.Request) -> web.Response:
        if state.get("no_wait"):
            return web.json_response({"error": "not found"}, status=404)
        return web.Response(status=204)

    async def interrupt(_: web.Request) -> web.Response:
        state["interrupted"] = True
        return web.json_response({})

    async def messages(_: web.Request) -> web.Response:
        state["polls"] = state.get("polls", 0) + 1
        if state.get("never_finish"):
            return web.json_response(
                {"data": [], "cursor": {"previous": None, "next": None}}
            )
        content = state.get("content", [{"type": "text", "text": '{"summary": "ok"}'}])
        return web.json_response(
            {
                "data": [
                    {"id": "m0", "type": "user"},
                    {
                        "id": "m1",
                        "type": "assistant",
                        "agent": "build",
                        "model": {"id": "iceman-free", "providerID": "opencode"},
                        "content": content,
                        "finish": "stop",
                        "tokens": {"input": 11, "output": 7},
                        **({"error": state["error"]} if "error" in state else {}),
                    },
                ],
                "cursor": {"previous": None, "next": None},
            }
        )

    app = web.Application(middlewares=[auth])
    app.router.add_get("/api/info", info)
    app.router.add_post("/api/session", create)
    app.router.add_post("/api/session/{sid}/prompt", prompt)
    app.router.add_post("/api/experimental/session/{sid}/wait", wait)
    app.router.add_post("/api/session/{sid}/interrupt", interrupt)
    app.router.add_get("/api/session/{sid}/message", messages)
    return app


async def test_opencode_chat_runs_in_tool_less_session(session) -> None:
    state: dict[str, Any] = {}
    server = await _serve(_opencode_app(state))
    try:
        client = OpenCodeClient(
            str(server.make_url("")), PASSWORD, AiohttpTransport(session)
        )
        assert PASSWORD not in repr(client)
        assert (await client.info())["ready"] is True
        res = await client.chat(
            "iceman-free",
            [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}],
        )
        assert res.text == '{"summary": "ok"}'
        assert res.model == "opencode/iceman-free"
        assert res.prompt_tokens == 11
        assert state["create"]["model"] == {
            "id": "iceman-free",
            "providerID": "opencode",
        }
        assert state["create"]["permissions"] == DENY_ALL
        assert "### SYSTEM\nS" in state["prompts"][0]["text"]
        assert "### USER\nU" in state["prompts"][0]["text"]
    finally:
        await server.close()


async def test_opencode_wrong_password_is_auth_error(session) -> None:
    server = await _serve(_opencode_app({}))
    try:
        client = OpenCodeClient(
            str(server.make_url("")), "wrong-password-xx", AiohttpTransport(session)
        )
        with pytest.raises(AuthError):
            await client.chat("iceman-free", [{"role": "user", "content": "x"}])
    finally:
        await server.close()


async def test_opencode_tool_use_fails_closed(session) -> None:
    state: dict[str, Any] = {
        "content": [
            {"type": "tool", "name": "bash"},
            {"type": "text", "text": "done"},
        ]
    }
    server = await _serve(_opencode_app(state))
    try:
        client = OpenCodeClient(
            str(server.make_url("")), PASSWORD, AiohttpTransport(session)
        )
        with pytest.raises(BadRequestError):
            await client.chat("iceman-free", [{"role": "user", "content": "x"}])
        assert state["interrupted"] is True
    finally:
        await server.close()


async def test_opencode_tools_request_is_refused_without_calling(session) -> None:
    client = OpenCodeClient("http://127.0.0.1:9", PASSWORD, AiohttpTransport(session))
    with pytest.raises(BadRequestError):
        await client.chat("iceman-free", [], tools=[{"type": "function"}])


async def test_opencode_polls_when_wait_route_is_missing(session) -> None:
    state: dict[str, Any] = {"no_wait": True}
    server = await _serve(_opencode_app(state))
    try:
        client = OpenCodeClient(
            str(server.make_url("")),
            PASSWORD,
            AiohttpTransport(session),
            poll_interval_s=0.01,
        )
        res = await client.chat("big-pickle", [{"role": "user", "content": "x"}])
        assert res.text
        assert state["polls"] >= 1
    finally:
        await server.close()


async def test_opencode_timeout_interrupts(session) -> None:
    state: dict[str, Any] = {"never_finish": True}
    server = await _serve(_opencode_app(state))
    try:
        client = OpenCodeClient(
            str(server.make_url("")),
            PASSWORD,
            AiohttpTransport(session),
            poll_interval_s=0.01,
        )
        with pytest.raises(TransientError):
            await client.chat(
                "iceman-free", [{"role": "user", "content": "x"}], timeout=0.2
            )
        assert state["interrupted"] is True
    finally:
        await server.close()


async def test_opencode_free_limit_is_a_rate_limit(session) -> None:
    """A real answer seen on 2026-12-09 from both free models."""
    state: dict[str, Any] = {
        "content": [],
        "error": {
            "message": "Free usage limit reached. Connect a provider or "
            "subscribe to OpenCode Go to keep going, or switch models."
        },
    }
    server = await _serve(_opencode_app(state))
    try:
        client = OpenCodeClient(
            str(server.make_url("")), PASSWORD, AiohttpTransport(session)
        )
        with pytest.raises(RateLimitedError, match="Free usage limit"):
            await client.chat("iceman-free", [{"role": "user", "content": "x"}])
    finally:
        await server.close()
