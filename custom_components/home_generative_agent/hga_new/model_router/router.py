# ruff: noqa: ASYNC109, PLR0913  # timeouts are forwarded to aiohttp by design
"""
Pick a model for a task, call it, and fall back without looping forever.

A request goes to the first candidate that serves the task profile, fits the
request, supports what it needs (tools) and is not cooling down. A failure
moves to the next candidate with the same messages, so the task keeps its
state. The number of attempts per request is bounded. A slow model does not hold
the request up either: after ``hedge_s`` the next one is asked side by side.
A quick question goes to a swarm instead: several independent models at once, the
first usable answer wins and the others are stopped.
A ``last_resort`` model is asked only when no other model is left to ask.
"""

from __future__ import annotations

import asyncio
import json
from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Protocol

from .errors import (
    AuthError,
    BadRequestError,
    ModelGoneError,
    NoModelAvailableError,
    ProviderError,
    RateLimitedError,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from .adapters import ChatResult, ModelInfo
    from .quota import QuotaTracker


class TaskProfile(StrEnum):
    """What a request is for; each model lists the profiles it serves."""

    FAST = "fast"
    REASONING = "reasoning"
    CLASSIFY = "classify"
    SUMMARIZE = "summarize"
    PLAN = "plan"
    TOOL_CALLING = "tool_calling"


class ChatAdapter(Protocol):
    """What the router needs from a provider adapter."""

    provider: str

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
        """Complete one chat request."""
        ...


@dataclass(slots=True)
class ModelSpec:
    """
    One routable model. ``priority``: lower goes first (primary = 0).

    ``supports_tools`` is True/False when known (configured, reported by the
    provider, or learned from a refusal) and None when unknown; a request
    that needs tools skips models known not to support them and tries
    unknown ones last.
    """

    provider: str
    model: str
    profiles: frozenset[TaskProfile]
    priority: int = 100
    context_window: int | None = None
    supports_tools: bool | None = None
    rpm: int | None = None
    rpd: int | None = None
    max_request_tokens: int | None = None
    timeout_s: float = 60.0
    limit_group: str | None = None  # models that share one free allowance
    # Its provider may keep what it is sent: only when every other model failed.
    last_resort: bool = False

    @property
    def key(self) -> str:
        """Return ``provider/model``."""
        return f"{self.provider}/{self.model}"


@dataclass(slots=True)
class Attempt:
    """One try (or skip) recorded for audit and diagnostics."""

    model_key: str
    # ok | slow | unusable | skipped | rate_limited | transient | auth
    # | bad_request | gone
    outcome: str
    detail: str | None = None


@dataclass(slots=True)
class RoutedResult:
    """The answer and how it was obtained."""

    result: ChatResult
    model_key: str
    attempts: list[Attempt] = field(default_factory=list)


def estimate_tokens(messages: list[dict[str, Any]], tools: list | None = None) -> int:
    """Rough token count (4 characters per token) for size checks."""
    size = len(json.dumps(messages, ensure_ascii=False))
    if tools:
        size += len(json.dumps(tools, ensure_ascii=False))
    return size // 4 + 1


SWARM_PROFILES = frozenset({TaskProfile.FAST})
MAX_AT_ONCE = 2  # models asked side by side when the first is slow
GRADE_WINDOW = 20  # last answers kept per model
GRADE_MIN = 5  # fewer than this: no verdict yet
BAD_RATIO_LIMIT = 0.4  # above it the model goes behind the reliable ones


class ModelRouter:
    """Route chat requests across adapters with quotas and bounded fallback."""

    def __init__(
        self,
        adapters: dict[str, ChatAdapter],
        specs: list[ModelSpec],
        quota: QuotaTracker,
        *,
        max_attempts: int = 4,
        max_parallel_per_provider: int = 2,
        hedge_s: float | None = None,
        swarm: int = 1,
    ) -> None:
        """
        Only specs whose provider has an adapter are routable.

        ``hedge_s``: a model that has not answered by then is not waited for
        alone; the next one is asked too and the first good answer wins.
        ``swarm``: how many models a quick question goes to at once.
        """
        self._hedge_s = hedge_s
        self._swarm = max(1, swarm)
        self._adapters = adapters
        self._specs = [s for s in specs if s.provider in adapters]
        self._quota = quota
        self._max_attempts = max(1, max_attempts)
        self._grades: dict[str, deque[bool]] = {}
        self._sems = {
            name: asyncio.Semaphore(max(1, max_parallel_per_provider))
            for name in adapters
        }

    def grade(self, key: str, *, good: bool) -> None:
        """Remember whether a model's last answer was usable and logical."""
        self._grades.setdefault(key, deque(maxlen=GRADE_WINDOW)).append(good)

    def bad_ratio(self, key: str) -> float | None:
        """Return the share of bad answers lately, or ``None`` if too few."""
        g = self._grades.get(key)
        if not g or len(g) < GRADE_MIN:
            return None
        return sum(1 for x in g if not x) / len(g)

    def scores(self) -> dict[str, dict[str, Any]]:
        """Return per-model grades for monitoring."""
        return {
            k: {"answers": len(g), "bad": sum(1 for x in g if not x)}
            for k, g in self._grades.items()
        }

    def adapter(self, provider: str) -> ChatAdapter | None:
        """Return the adapter of a provider, if it is set up."""
        return self._adapters.get(provider)

    @property
    def quota(self) -> QuotaTracker:
        """Return the tracker (for monitoring)."""
        return self._quota

    @property
    def specs(self) -> list[ModelSpec]:
        """Return the routable specs."""
        return list(self._specs)

    def add_specs(self, specs: list[ModelSpec]) -> None:
        """Add specs (e.g. discovered free models), skipping known keys."""
        known = {s.key for s in self._specs}
        for spec in specs:
            if spec.provider in self._adapters and spec.key not in known:
                self._specs.append(spec)
                known.add(spec.key)

    def apply_model_list(self, provider: str, models: list[ModelInfo]) -> list[str]:
        """
        Check configured models against the provider's list.

        Models missing from the list are disabled; reported capabilities fill
        in unknown ones. Returns the keys that were disabled.
        """
        by_id = {m.model_id: m for m in models}
        disabled: list[str] = []
        for spec in self._specs:
            if spec.provider != provider:
                continue
            info = by_id.get(spec.model)
            if info is None:
                self._quota.disable(spec.key, "not in provider model list")
                disabled.append(spec.key)
                continue
            if spec.supports_tools is None and info.supports_tools is not None:
                spec.supports_tools = info.supports_tools
            if spec.context_window is None and info.context_window:
                spec.context_window = int(info.context_window)
        return disabled

    def candidates(
        self,
        profile: TaskProfile,
        *,
        needs_tools: bool = False,
        est_tokens: int = 0,
        avoid: frozenset[str] = frozenset(),
        prefer: tuple[str, ...] = (),
    ) -> tuple[list[ModelSpec], list[Attempt]]:
        """Return usable specs in order, and the skips with reasons."""
        usable: list[ModelSpec] = []
        skipped: list[Attempt] = []
        for spec in self._specs:
            if profile not in spec.profiles or spec.key in avoid:
                continue
            if spec.last_resort and avoid:
                continue  # a second opinion is no reason to use a last resort
            if needs_tools and spec.supports_tools is False:
                skipped.append(Attempt(spec.key, "skipped", "no tool support"))
                continue
            limit = spec.max_request_tokens or spec.context_window
            if limit and est_tokens > limit:
                skipped.append(
                    Attempt(spec.key, "skipped", f"request {est_tokens} > {limit}")
                )
                continue
            ok, why = self._quota.can_use(spec.key, rpm=spec.rpm, rpd=spec.rpd)
            if not ok:
                skipped.append(Attempt(spec.key, "skipped", why))
                continue
            usable.append(spec)

        def order(s: ModelSpec) -> tuple[bool, int, int, int, int]:
            unknown_tools = 1 if needs_tools and s.supports_tools is None else 0
            ratio = self.bad_ratio(s.key)
            unreliable = 1 if ratio is not None and ratio > BAD_RATIO_LIMIT else 0
            wanted = 0 if any(p in s.key for p in prefer) else 1
            return (s.last_resort, unknown_tools, unreliable, wanted, s.priority)

        usable.sort(key=order)
        return usable, skipped

    def _swarm_first(self, usable: list[ModelSpec]) -> tuple[list[ModelSpec], int]:
        """
        Put the swarm in front and return its size.

        One model per allowance: two that share one would only spend it twice.
        A last resort, or a model that often answers badly, is never in it.
        """
        members: list[ModelSpec] = []
        taken: set[tuple[str, str | None]] = set()
        for spec in usable:
            source = (spec.provider, spec.limit_group)
            if spec.last_resort or source in taken:
                continue
            if (self.bad_ratio(spec.key) or 0.0) > BAD_RATIO_LIMIT:
                continue
            members.append(spec)
            taken.add(source)
            if len(members) == self._swarm:
                break
        keys = {s.key for s in members}
        return members + [s for s in usable if s.key not in keys], len(members)

    async def ask_model(
        self,
        key: str,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 2500,
        timeout: float = 90.0,
    ) -> ChatResult:
        """Ask one named model directly (self-test): no fallback, no grading."""
        spec = next((s for s in self._specs if s.key == key), None)
        if spec is None:
            msg = f"unknown model {key}"
            raise KeyError(msg)
        self._quota.record_request(key)
        async with self._sems[spec.provider]:
            return await self._adapters[spec.provider].chat(
                spec.model, messages, max_tokens=max_tokens, timeout=timeout
            )

    async def complete(  # noqa: PLR0912, PLR0915
        self,
        profile: TaskProfile,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        response_json: bool = False,
        avoid: frozenset[str] = frozenset(),
        prefer: tuple[str, ...] = (),
        accept: Callable[[str], bool] | None = None,
    ) -> RoutedResult:
        """
        Answer with the first model that succeeds; raise when none does.

        ``accept`` says whether a swarm member's text is usable (default: not
        empty). When no answer is, the last one is returned for the caller to judge.
        A caller that prefers certain models wants quality, so it gets no swarm.
        """
        est = estimate_tokens(messages, tools)
        usable, attempts = self.candidates(
            profile, needs_tools=bool(tools), est_tokens=est, avoid=avoid, prefer=prefer
        )
        size = 0
        if self._swarm > 1 and profile in SWARM_PROFILES and not (prefer or tools):
            usable, size = self._swarm_first(usable)
        swarming = size > 1
        refused: RoutedResult | None = None
        waiting = deque(usable)
        running: dict[asyncio.Task[ChatResult], ModelSpec] = {}
        tries = 0
        untried = False  # an ordinary model was left out by the attempt budget

        async def ask(spec: ModelSpec) -> ChatResult:
            async with self._sems[spec.provider]:
                return await self._adapters[spec.provider].chat(
                    spec.model,
                    messages,
                    tools=tools,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    response_json=response_json,
                    timeout=spec.timeout_s,
                )

        def start_next() -> bool:
            nonlocal tries, untried
            while waiting:
                if waiting[0].last_resort and running:
                    return False  # someone may still answer
                spec = waiting.popleft()
                if spec.last_resort:
                    if untried or refused:
                        attempts.append(Attempt(spec.key, "skipped", "last resort"))
                        continue
                elif tries >= self._max_attempts:
                    untried = True
                    attempts.append(Attempt(spec.key, "skipped", "attempt budget used"))
                    continue
                # Another request may have cooled this model down meanwhile.
                ok, why = self._quota.can_use(spec.key, rpm=spec.rpm, rpd=spec.rpd)
                if not ok:
                    attempts.append(Attempt(spec.key, "skipped", why))
                    continue
                tries += 1
                self._quota.record_request(spec.key)
                running[asyncio.ensure_future(ask(spec))] = spec
                return True
            return False

        try:
            for _ in range(size if swarming else 0):
                start_next()
            while running or start_next():
                more = (
                    self._hedge_s
                    and len(running) < MAX_AT_ONCE
                    and any(not s.last_resort for s in waiting)
                )
                done, _ = await asyncio.wait(
                    running,
                    timeout=self._hedge_s if more else None,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done:
                    start_next()  # slow, not failed: ask the next one alongside
                    continue
                # Finished together: the one asked first wins.
                for task in [t for t in running if t in done]:
                    spec = running.pop(task)
                    err = task.exception()
                    if err is not None:
                        attempts.append(self._failed(spec, err, tools=bool(tools)))
                        if swarming:
                            start_next()  # the next in line takes its place
                        continue
                    result = task.result()
                    self._answered(spec, result, tools=bool(tools))
                    if swarming and not (accept or str.strip)(result.text or ""):
                        attempts.append(Attempt(spec.key, "unusable"))
                        if refused:
                            self.grade(refused.model_key, good=False)
                        refused = RoutedResult(result, spec.key, attempts)
                        start_next()
                        continue
                    if refused:
                        self.grade(refused.model_key, good=False)
                    attempts.extend(
                        Attempt(s.key, "slow", "another model answered first")
                        for s in running.values()
                    )
                    attempts.append(Attempt(spec.key, "ok"))
                    return RoutedResult(
                        result=result, model_key=spec.key, attempts=attempts
                    )
        finally:
            for task in running:
                task.cancel()
            if running:
                await asyncio.gather(*running, return_exceptions=True)
        if refused:
            return refused
        msg = f"no model could answer the {profile.value} request"
        raise NoModelAvailableError(msg, attempts)

    def _answered(self, spec: ModelSpec, result: ChatResult, *, tools: bool) -> None:
        """Count a good answer."""
        tokens = (result.prompt_tokens or 0) + (result.completion_tokens or 0)
        self._quota.record_success(
            spec.key, tokens=tokens or None, latency_s=result.latency_s
        )
        if tools and result.tool_calls and spec.supports_tools is None:
            spec.supports_tools = True

    def _failed(self, spec: ModelSpec, err: BaseException, *, tools: bool) -> Attempt:
        """Count a failure and say what it was; anything unexpected is raised."""
        if isinstance(err, RateLimitedError):
            wait = self._quota.record_rate_limit(spec.key, err.retry_after)
            for other in self._specs:
                if spec.limit_group and other.limit_group == spec.limit_group:
                    self._quota.hold(other.key, wait)
            return Attempt(spec.key, "rate_limited", f"cooldown {wait:.0f}s")
        if isinstance(err, AuthError):
            # The key is per provider: every model of it is unusable.
            for other in self._specs:
                if other.provider == spec.provider:
                    self._quota.disable(other.key, f"auth: {err}")
            return Attempt(spec.key, "auth", str(err)[:200])
        if isinstance(err, ModelGoneError):
            self._quota.disable(spec.key, f"model gone: {err}")
            return Attempt(spec.key, "gone", str(err)[:200])
        if isinstance(err, BadRequestError):
            if tools and "tool" in str(err).lower():
                spec.supports_tools = False
            self._quota.record_transient(spec.key, f"bad request: {err}")
            return Attempt(spec.key, "bad_request", str(err)[:200])
        if isinstance(err, ProviderError):
            self._quota.record_transient(spec.key, str(err))
            return Attempt(spec.key, "transient", str(err)[:200])
        raise err
