"""A restart must not embed every tool again, and a used-up quota must not cost time."""

from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest

from custom_components.home_generative_agent import conversation as conv
from custom_components.home_generative_agent.core.fallback import (
    EmbeddingsTimedOutError,
    FallbackEmbeddings,
    quota_hold_s,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

DAILY = (
    "Error embedding content: 429 You exceeded your current quota. Quota exceeded "
    "for metric: embed_content_free_tier_requests, limit: 1000, description: Embed "
    "content requests per day limit exceeded. Please retry in 13h36m58.65s."
)


@pytest.mark.parametrize(
    ("text", "want"),
    [
        (DAILY, 6 * 3600.0),
        ("Quota exceeded: requests per day. Please retry in 12m5s.", 725.0),
        ("quota_id: RequestsPerDayPerUser", 3600.0),
        ("429 quota exceeded: requests per minute. Please retry in 20s", None),
        ("connection refused", None),
    ],
)
def test_only_a_daily_quota_holds(text: str, want: float | None) -> None:
    assert quota_hold_s(RuntimeError(text)) == want


async def test_a_used_up_quota_is_asked_once() -> None:
    model = AsyncMock()
    model.aembed_query.side_effect = RuntimeError(DAILY)
    chain = FallbackEmbeddings([(model, "cloud", "gemini")], circuit_breaker=None)
    for _ in range(3):
        with pytest.raises(EmbeddingsTimedOutError):
            await chain.aembed_query("hello")
    assert model.aembed_query.await_count == 1


class _Pool:
    closed = False

    def __init__(self, rows: list[dict[str, str]] | Exception) -> None:
        self.rows = rows
        self.asked = 0

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[Any]:
        self.asked += 1
        if isinstance(self.rows, Exception):
            raise self.rows
        cursor = SimpleNamespace(fetchall=AsyncMock(return_value=self.rows))
        yield SimpleNamespace(execute=AsyncMock(return_value=cursor))


def _data(pool: _Pool | None) -> Any:
    return SimpleNamespace(
        pool=pool,
        tool_content_hashes={},
        tool_hashes_loaded=False,
        embedding_fingerprint=SimpleNamespace(label="Gemini gemini-embedding-1.0"),
    )


async def test_saved_tools_are_recognised_once() -> None:
    pool = _Pool([{"key": "assist::HassTurnOn", "hash": "abc"}])
    data = _data(pool)
    await conv._async_load_index_hashes(data)
    assert data.tool_content_hashes == {"assist::HassTurnOn": "abc"}
    data.tool_content_hashes.clear()  # another embedder: build it again
    await conv._async_load_index_hashes(data)
    assert data.tool_content_hashes == {}
    assert pool.asked == 1


async def test_an_unreadable_index_only_means_indexing_again() -> None:
    data = _data(_Pool(RuntimeError("no table")))
    await conv._async_load_index_hashes(data)
    assert data.tool_content_hashes == {}
    await conv._async_load_index_hashes(_data(None))


def test_another_embedder_changes_the_hash() -> None:
    one, two = _data(None), _data(None)
    two.embedding_fingerprint = SimpleNamespace(label="OpenAI text-embedding-3")
    assert conv._index_hash("x", one) == conv._index_hash("x", _data(None))
    assert conv._index_hash("x", one) != conv._index_hash("x", two)
