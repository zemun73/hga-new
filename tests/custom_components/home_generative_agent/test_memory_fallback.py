# ruff: noqa: S101
"""Tests for the keyword ranking used when semantic memory search is down."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from custom_components.home_generative_agent.agent.graph import _search_memories
from custom_components.home_generative_agent.agent.memory_fallback import (
    rank_by_keywords,
    stems,
)
from custom_components.home_generative_agent.core.embedding_store import (
    UnavailableEmbeddings,
)


def _mem(key: str, content: str) -> Any:
    return SimpleNamespace(key=key, value={"content": content, "context": ""})


def test_stems_meet_across_case_diacritics_and_script() -> None:
    assert stems("Svetlo") == stems("svetla") == stems("светлу")
    assert stems("Spavaća soba") >= stems("spavaca")


def test_short_words_are_ignored() -> None:
    assert stems("u i na je") == set()


def test_an_old_matching_rule_beats_newer_unrelated_ones() -> None:
    newest_first = [_mem(f"n{i}", f"unrelated note {i}") for i in range(30)]
    rule = _mem("rule", "Ne gasi svetlo u spavaćoj sobi kada kažem laku noć")
    newest_first.append(rule)

    ranked = rank_by_keywords(newest_first, "Laku noć, ugasi svetlo", 10)

    assert ranked[0] is rule
    assert len(ranked) == 10


def test_more_shared_words_rank_higher() -> None:
    weak = _mem("weak", "svetlo u kuhinji")
    strong = _mem("strong", "svetlo u spavaćoj sobi uveče")

    ranked = rank_by_keywords([weak, strong], "svetlo spavaća soba", 2)

    assert ranked == [strong, weak]


def test_no_overlap_keeps_recency_order() -> None:
    items = [_mem("a", "alfa beta"), _mem("b", "gama delta")]

    assert rank_by_keywords(items, "xyzzy qwerty", 10) == items


def test_empty_query_and_odd_items_do_not_fail() -> None:
    items: list[Any] = ["plain string", SimpleNamespace(value=None), _mem("a", "x")]

    assert rank_by_keywords(items, "", 10) == items
    assert rank_by_keywords(items, "svetlo", 2) == items[:2]


@pytest.mark.asyncio
async def test_search_without_embeddings_ranks_instead_of_taking_the_newest() -> None:
    pool = [_mem(f"n{i}", f"unrelated note {i}") for i in range(15)]
    rule = _mem("rule", "Ne diraj Pre-Amp kembridz pojačalo")
    pool.append(rule)
    seen: list[dict[str, Any]] = []

    class _Store:
        async def asearch(self, _namespace: Any, **kwargs: Any) -> list[Any]:
            seen.append(kwargs)
            if kwargs.get("query") is not None:
                await UnavailableEmbeddings("Ollama").aembed_query("q")
            return pool

    result = await _search_memories(_Store(), "user", "pojačalo kembridz")  # type: ignore[arg-type]

    assert result[0] is rule
    assert len(result) == 10
    assert seen[-1] == {"limit": 200}


def test_health_notices_a_run_of_keyword_searches() -> None:
    from custom_components.home_generative_agent.agent import (  # noqa: PLC0415
        memory_fallback as mf,
    )

    mf.SEARCH_STATS.update(semantic=0, fallback=0, streak=0, last_fallback=0.0)
    assert not mf.semantic_search_down()
    for _ in range(mf.STREAK_LIMIT):
        mf.note_keyword_search()
    assert mf.semantic_search_down()
    assert not mf.semantic_search_down(now=mf.SEARCH_STATS["last_fallback"] + 4000)
    mf.note_semantic_search()
    assert not mf.semantic_search_down()
