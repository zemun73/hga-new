"""
Free-tier quota and health bookkeeping per model.

Nothing here assumes a provider is free or what its limits are: limits come
from configuration (``ModelSpec``) and are tightened by what the provider
answers (429 with Retry-After, 402, auth failures). State can be exported for
the Control Center and persisted across restarts.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

# Cooldown when a 429 carries no hint: 30 s, doubling, at most 15 min.
_BASE_COOLDOWN_S = 30.0
_MAX_COOLDOWN_S = 900.0
# Consecutive transient failures that open the circuit, and for how long.
_CIRCUIT_THRESHOLD = 3
_CIRCUIT_OPEN_S = 60.0
_MINUTE = 60.0
_DAY = 86400.0


@dataclass(slots=True)
class _ModelState:
    minute: deque[float] = field(default_factory=deque)
    day: deque[float] = field(default_factory=deque)
    cooldown_until: float = 0.0
    rate_limit_streak: int = 0
    transient_streak: int = 0
    disabled_reason: str | None = None
    requests: int = 0
    successes: int = 0
    failures: int = 0
    rate_limited: int = 0
    tokens: int = 0
    last_error: str | None = None
    last_latency_s: float | None = None


class QuotaTracker:
    """Sliding-window request counts, cooldowns and a circuit per model key."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        """Use ``clock`` (monotonic seconds) so tests can move time."""
        self._clock = clock
        self._state: dict[str, _ModelState] = {}

    def _get(self, key: str) -> _ModelState:
        return self._state.setdefault(key, _ModelState())

    def _prune(self, st: _ModelState, now: float) -> None:
        while st.minute and now - st.minute[0] >= _MINUTE:
            st.minute.popleft()
        while st.day and now - st.day[0] >= _DAY:
            st.day.popleft()

    def can_use(
        self, key: str, *, rpm: int | None = None, rpd: int | None = None
    ) -> tuple[bool, str | None]:
        """Say whether a request may go to ``key`` now, and why not."""
        st = self._get(key)
        if st.disabled_reason:
            return False, f"disabled: {st.disabled_reason}"
        now = self._clock()
        if now < st.cooldown_until:
            return False, f"cooldown {st.cooldown_until - now:.0f}s"
        self._prune(st, now)
        if rpm is not None and len(st.minute) >= rpm:
            return False, f"rpm limit {rpm} reached"
        if rpd is not None and len(st.day) >= rpd:
            return False, f"daily limit {rpd} reached"
        return True, None

    def record_request(self, key: str) -> None:
        """Count a request as sent (before the answer arrives)."""
        st = self._get(key)
        now = self._clock()
        st.minute.append(now)
        st.day.append(now)
        st.requests += 1

    def record_success(
        self, key: str, *, tokens: int | None = None, latency_s: float | None = None
    ) -> None:
        """Reset failure streaks after a good answer."""
        st = self._get(key)
        st.successes += 1
        st.rate_limit_streak = 0
        st.transient_streak = 0
        st.last_error = None
        if tokens:
            st.tokens += int(tokens)
        if latency_s is not None:
            st.last_latency_s = latency_s

    def record_rate_limit(self, key: str, retry_after: float | None) -> float:
        """Start a cooldown; return its length in seconds."""
        st = self._get(key)
        st.rate_limited += 1
        st.rate_limit_streak += 1
        if retry_after is not None and retry_after > 0:
            wait = min(retry_after, _MAX_COOLDOWN_S * 4)
        else:
            wait = min(
                _BASE_COOLDOWN_S * (2 ** (st.rate_limit_streak - 1)), _MAX_COOLDOWN_S
            )
        st.cooldown_until = self._clock() + wait
        st.last_error = "rate limited"
        return wait

    def hold(self, key: str, wait_s: float) -> None:
        """Rest a model because another one used up the allowance they share."""
        st = self._get(key)
        st.cooldown_until = max(st.cooldown_until, self._clock() + wait_s)

    def record_transient(self, key: str, error: str) -> bool:
        """Count a transient failure; return True when the circuit just opened."""
        st = self._get(key)
        st.failures += 1
        st.transient_streak += 1
        st.last_error = error[:200]
        if st.transient_streak >= _CIRCUIT_THRESHOLD:
            st.cooldown_until = self._clock() + _CIRCUIT_OPEN_S
            st.transient_streak = 0
            return True
        return False

    def disable(self, key: str, reason: str) -> None:
        """Stop using ``key`` until ``enable`` (bad key, model gone)."""
        st = self._get(key)
        st.failures += 1
        st.disabled_reason = reason[:200]
        st.last_error = reason[:200]

    def enable(self, key: str) -> None:
        """Clear a disable, e.g. after the user changed the key."""
        st = self._get(key)
        st.disabled_reason = None
        st.cooldown_until = 0.0

    def snapshot(self) -> dict[str, dict[str, Any]]:
        """Return per-model counters for monitoring (no secrets)."""
        now = self._clock()
        out: dict[str, dict[str, Any]] = {}
        for key, st in self._state.items():
            self._prune(st, now)
            out[key] = {
                "available": st.disabled_reason is None and now >= st.cooldown_until,
                "cooldown_s": max(0.0, round(st.cooldown_until - now, 1)),
                "disabled_reason": st.disabled_reason,
                "requests_last_minute": len(st.minute),
                "requests_last_day": len(st.day),
                "requests": st.requests,
                "successes": st.successes,
                "failures": st.failures,
                "rate_limited": st.rate_limited,
                "tokens": st.tokens,
                "last_error": st.last_error,
                "last_latency_s": st.last_latency_s,
            }
        return out
