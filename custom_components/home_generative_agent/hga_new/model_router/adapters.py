# ruff: noqa: ASYNC109, PLR0913  # timeouts are forwarded to aiohttp by design
"""
OpenAI-compatible chat adapter, with presets for the free cloud providers.

Gemini, Groq and OpenRouter all serve the OpenAI Chat Completions shape, so
one adapter covers them; what differs (base URL, model list format, rate
limit headers) is handled here. Capabilities are never assumed: OpenRouter
reports them per model, and a model that rejects ``tools`` is reported as
``BadRequestError`` so the router stops sending it tools.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .errors import (
    AuthError,
    BadRequestError,
    ModelGoneError,
    ProviderError,
    RateLimitedError,
    TransientError,
)

if TYPE_CHECKING:
    from .http import HttpResponse, HttpTransport


@dataclass(frozen=True, slots=True)
class ProviderPreset:
    """Where a provider's OpenAI-compatible API lives."""

    name: str
    base_url: str
    docs: str


PRESETS: dict[str, ProviderPreset] = {
    "gemini": ProviderPreset(
        "gemini",
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "https://ai.google.dev/gemini-api/docs/openai",
    ),
    "groq": ProviderPreset(
        "groq",
        "https://api.groq.com/openai/v1",
        "https://console.groq.com/docs/openai",
    ),
    "openrouter": ProviderPreset(
        "openrouter",
        "https://openrouter.ai/api/v1",
        "https://openrouter.ai/docs",
    ),
}


@dataclass(slots=True)
class ModelInfo:
    """A model as the provider's model list reports it."""

    model_id: str
    context_window: int | None = None
    supports_tools: bool | None = None  # None: the provider does not say
    free: bool | None = None
    available: bool | None = None  # FreeLLMAPI: usable with the keys it has


@dataclass(slots=True)
class ToolCallRequest:
    """A structured tool call the model asked for."""

    name: str
    arguments: dict[str, Any]
    call_id: str | None = None


@dataclass(slots=True)
class ChatResult:
    """A completed chat call."""

    text: str
    model: str
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_s: float = 0.0


_DURATION_RE = re.compile(
    r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m(?!s))?"
    r"(?:(\d+(?:\.\d+)?)s)?(?:(\d+(?:\.\d+)?)ms)?$"
)


_EPOCH_MS = 1e12  # larger values are epoch milliseconds
_EPOCH_S = 1e9  # larger values are epoch seconds


def parse_retry_after(
    headers: dict[str, str], now: float | None = None
) -> float | None:
    """
    Read how long to wait from the headers the providers send.

    ``retry-after`` (seconds) first; Groq's ``x-ratelimit-reset-requests``
    duration ("2m59.56s"); OpenRouter's ``x-ratelimit-reset`` (epoch ms).
    """
    raw = headers.get("retry-after")
    if raw:
        try:
            return max(0.0, float(raw))
        except ValueError:
            pass
    for key in ("x-ratelimit-reset-requests", "x-ratelimit-reset-tokens"):
        raw = headers.get(key)
        if raw:
            match = _DURATION_RE.match(raw.strip())
            if match and any(match.groups()):
                h, m, s, ms = (float(g) if g else 0.0 for g in match.groups())
                return h * 3600 + m * 60 + s + ms / 1000
    raw = headers.get("x-ratelimit-reset")
    if raw:
        try:
            reset = float(raw)
        except ValueError:
            return None
        current = time.time() if now is None else now
        if reset > _EPOCH_MS:
            reset /= 1000
        if reset > _EPOCH_S:
            return max(0.0, reset - current)
        return max(0.0, reset)
    return None


def _error_message(resp: HttpResponse) -> str:
    body = resp.json
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])[:300]
        if isinstance(err, str):
            return err[:300]
    return (resp.text or f"HTTP {resp.status}")[:300]


def classify_http_error(resp: HttpResponse, provider: str) -> ProviderError:
    """Map an HTTP error answer to the router's error classes."""
    msg = _error_message(resp)
    status = resp.status
    if status == 429:  # noqa: PLR2004
        return RateLimitedError(
            msg, provider=provider, retry_after=parse_retry_after(resp.headers)
        )
    if status in (401, 403):
        return AuthError(msg, provider=provider, status=status)
    if status == 404:  # noqa: PLR2004
        return ModelGoneError(msg, provider=provider, status=status)
    if status in (400, 413, 422):
        return BadRequestError(msg, provider=provider, status=status)
    # 402 on OpenRouter: credits needed (free quota used up). Treat as a
    # rate limit with no hint so the model cools down instead of being dropped.
    if status == 402:  # noqa: PLR2004
        return RateLimitedError(msg, provider=provider, status=status)
    return TransientError(msg, provider=provider, status=status)


class OpenAICompatibleAdapter:
    """Chat Completions and model listing for one provider and key."""

    def __init__(
        self,
        provider: str,
        api_key: str,
        transport: HttpTransport,
        *,
        base_url: str | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        """Use a preset base URL unless one is given."""
        if base_url is None:
            if provider not in PRESETS:
                msg = f"unknown provider {provider!r} and no base_url"
                raise ValueError(msg)
            base_url = PRESETS[provider].base_url
        self.provider = provider
        self._base = base_url.rstrip("/")
        self._key = api_key
        self._http = transport
        self._extra = dict(extra_headers or {})

    def __repr__(self) -> str:
        """Never show the key."""
        return f"OpenAICompatibleAdapter({self.provider!r}, {self._base!r})"

    def _headers(self) -> dict[str, str]:
        if not self._key:  # a provider with open access (OVHcloud)
            return dict(self._extra)
        return {"Authorization": f"Bearer {self._key}", **self._extra}

    async def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        response_json: bool = False,
        timeout: float = 60.0,
    ) -> ChatResult:
        """Send one chat completion; raise a classified ProviderError."""
        body: dict[str, Any] = {"model": model, "messages": messages}
        if tools:
            body["tools"] = tools
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if temperature is not None:
            body["temperature"] = temperature
        if response_json:
            body["response_format"] = {"type": "json_object"}
        started = time.monotonic()
        resp = await self._http.request(
            "POST",
            f"{self._base}/chat/completions",
            headers=self._headers(),
            json=body,
            timeout=timeout,
        )
        latency = time.monotonic() - started
        if resp.status >= 400:  # noqa: PLR2004
            raise classify_http_error(resp, self.provider)
        return self._parse_chat(resp, model, latency)

    def _parse_chat(self, resp: HttpResponse, model: str, latency: float) -> ChatResult:
        data = resp.json
        if not isinstance(data, dict):
            msg = "non-JSON answer from provider"
            raise TransientError(msg, provider=self.provider, status=resp.status)
        if "error" in data and not data.get("choices"):
            # OpenRouter can answer 200 with an error object (upstream failed).
            err = data["error"] if isinstance(data["error"], dict) else {}
            code = err.get("code")
            fake = type(resp)(
                status=int(code) if isinstance(code, int) else 502,
                headers=resp.headers,
                json=data,
                text=resp.text,
            )
            raise classify_http_error(fake, self.provider)
        choices = data.get("choices") or []
        if not choices:
            msg = "answer without choices"
            raise TransientError(msg, provider=self.provider)
        message = choices[0].get("message") or {}
        calls: list[ToolCallRequest] = []
        for raw in message.get("tool_calls") or []:
            fn = raw.get("function") or {}
            args_raw = fn.get("arguments") or "{}"
            try:
                args = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
            except json.JSONDecodeError:
                args = {"_unparsed": str(args_raw)[:2000]}
            if not isinstance(args, dict):
                args = {"_value": args}
            calls.append(ToolCallRequest(str(fn.get("name", "")), args, raw.get("id")))
        usage = data.get("usage") or {}
        return ChatResult(
            text=str(message.get("content") or ""),
            model=str(data.get("model") or model),
            tool_calls=calls,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            latency_s=latency,
        )

    async def list_models(self, *, timeout: float = 30.0) -> list[ModelInfo]:
        """Return the provider's model list with what it says about each."""
        resp = await self._http.request(
            "GET", f"{self._base}/models", headers=self._headers(), timeout=timeout
        )
        if resp.status >= 400:  # noqa: PLR2004
            raise classify_http_error(resp, self.provider)
        data = resp.json
        items = data.get("data") if isinstance(data, dict) else data
        out: list[ModelInfo] = []
        for item in items or []:
            if not isinstance(item, dict) or not item.get("id"):
                continue
            model_id = str(item["id"])
            if model_id.startswith("models/"):  # Gemini lists "models/<id>"
                model_id = model_id.removeprefix("models/")
            params = item.get("supported_parameters")
            pricing = item.get("pricing") or {}
            free: bool | None = None
            if pricing:
                try:
                    free = (
                        float(pricing.get("prompt", 1)) == 0
                        and float(pricing.get("completion", 1)) == 0
                    )
                except (TypeError, ValueError):
                    free = None
            out.append(
                ModelInfo(
                    model_id=model_id,
                    context_window=item.get("context_length")
                    or item.get("context_window"),
                    supports_tools=("tools" in params)
                    if isinstance(params, list)
                    else None,
                    free=free,
                    available=item.get("available"),
                )
            )
        return out
