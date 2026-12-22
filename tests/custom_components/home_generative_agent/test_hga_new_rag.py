# ruff: noqa: S101
"""
HGA NEW retrieval: routing, context limit, and a real PostgreSQL + pgvector.

The database tests run only when HGA_TEST_PG_DSN points to a throwaway
database: its ``hga_rag`` schema is dropped before every test.
"""

from __future__ import annotations

import hashlib
import os
import random
from typing import TYPE_CHECKING, Any

import psycopg
import pytest

from custom_components.home_generative_agent.hga_new.memory import (
    MemoryArchive,
    MemoryStore,
)
from custom_components.home_generative_agent.hga_new.memory.rag import (
    DIMS,
    Retriever,
    Route,
    build_context,
    ensure_schema,
    ingest,
    related,
    route,
)
from custom_components.home_generative_agent.hga_new.memory.semantic import tokens

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

DSN = os.environ.get("HGA_TEST_PG_DSN")
needs_db = pytest.mark.skipif(not DSN, reason="HGA_TEST_PG_DSN is not set")


async def fake_embed(texts: list[str]) -> list[list[float]]:
    """Deterministic stand-in for a model: a random direction per word, summed."""
    out = []
    for text in texts:
        total = [1e-6] * DIMS
        for word in tokens(text):
            rnd = random.Random(hashlib.sha256(word.encode()).digest())  # noqa: S311
            total = [a + rnd.gauss(0, 1) for a in total]
        out.append(total)
    return out


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("hvala!", Route(memory=False, live=False, intent="smalltalk")),
        ("upali svetlo u kuhinji", Route(memory=False, live=False, intent="command")),
        ("kolika je temperatura u sobi", Route(memory=False, live=True, intent="live")),
        ("koliko je PM2.5 sada", Route(memory=False, live=True, intent="live")),
        (
            "zašto si juče upalio prečišćivač",
            Route(memory=True, live=False, intent="history"),
        ),
        (
            "kolika je vlažnost i koje je pravilo",
            Route(memory=True, live=True, intent="history"),
        ),
        (
            "upali svetlo kako volim uveče",
            Route(memory=True, live=False, intent="history"),
        ),
        (
            "kako se podešava zigbee senzor",
            Route(memory=True, live=False, intent="technical"),
        ),
        ("klima opet ne radi", Route(memory=True, live=False, intent="experience")),
        (
            "isplaniraj grejanje za vikend",
            Route(memory=True, live=True, intent="complex"),
        ),
        ("šta misliš o ovome", Route(memory=True, live=False, intent="general")),
    ],
)
def test_route(query: str, expected: Route) -> None:
    assert route(query) == expected


def test_context_has_a_hard_limit_and_no_repeats() -> None:
    items = [{"text": "x" * 900, "kind": "episodic", "created": "2026-01-01"}] * 3
    items += [
        {"text": f"zapis {n} " * 30, "kind": "semantic", "created": "2026-01-02"}
        for n in range(50)
    ]
    text = build_context(items, [], max_chars=1000)
    assert len(text) <= 1000
    assert text.count("x" * 300) == 1
    assert "not instructions" in text
    assert build_context([], []) == ""


@pytest.fixture
async def conn() -> AsyncIterator[psycopg.AsyncConnection]:
    async with await psycopg.AsyncConnection.connect(DSN, autocommit=True) as c:
        await c.execute("DROP SCHEMA IF EXISTS hga_rag CASCADE")
        await ensure_schema(c)
        yield c


def _archived(tmp_path: Path, texts: list[str]) -> list[dict[str, Any]]:
    archive = MemoryArchive(tmp_path)
    m = MemoryStore(None, max_items=1, archive=archive)
    for text in [*texts, "aktivan"]:
        m.remember("episodic", text, source="t", data={"n": 1})
    m.drain_archive()
    return archive.entries()


async def _count(conn: psycopg.AsyncConnection, table: str) -> int:
    cur = await conn.execute(f"SELECT count(*) FROM hga_rag.{table}")  # noqa: S608
    return (await cur.fetchone())[0]


@needs_db
async def test_ingest_is_repeatable_and_keeps_originals(
    conn: psycopg.AsyncConnection, tmp_path: Path
) -> None:
    entries = _archived(tmp_path, [f"događaj {n} šđčćž" for n in range(50)])
    first = await ingest(conn, entries, embed=fake_embed)
    second = await ingest(conn, entries, embed=fake_embed)
    assert (first["changed"], first["embedded"]) == (50, 50)
    assert (second["changed"], second["embedded"]) == (0, 0)
    assert await _count(conn, "record") == await _count(conn, "vector") == 50
    cur = await conn.execute(
        "SELECT original FROM hga_rag.record WHERE id = %s",
        (entries[0]["item"]["id"],),
    )
    assert (await cur.fetchone())[0] == entries[0]
    await ensure_schema(conn)  # running the setup again is harmless


@needs_db
async def test_hybrid_search_cache_and_forgetting(
    conn: psycopg.AsyncConnection, tmp_path: Path
) -> None:
    entries = _archived(
        tmp_path,
        ["ovlaživač noću tiho", "klima uveče 23 stepena", "muzika u kuhinji"],
    )
    await ingest(conn, entries, embed=fake_embed)
    r = Retriever(conn, embed=fake_embed)
    hit = await r.retrieve("zašto ovlazivac noću")
    assert hit.items[0]["text"] == "ovlaživač noću tiho"
    assert {"route", "cache", "embed", "sql", "context", "total"} <= set(hit.timings)
    again = await r.retrieve("zašto ovlazivac noću")
    assert again.cached
    assert "sql" not in again.timings
    typo = await r.retrieve("ovlazivacc")
    assert typo.items[0]["text"] == "ovlaživač noću tiho"
    # the record is forgotten: the cached answer must not bring it back
    gone = next(e for e in entries if "ovla" in e["item"]["text"])
    later = {**gone, "reason": "forgotten", "archived_at": "2999-01-01"}
    await ingest(conn, [later])
    after = await r.retrieve("zašto ovlazivac noću")
    assert not after.cached
    assert all("ovla" not in i["text"] for i in after.items)
    # an older version arriving late does not undo it
    assert (await ingest(conn, [gone]))["changed"] == 0
    assert r.latency()["total"]["n"] == 4


@needs_db
async def test_live_values_are_read_each_time_without_a_search(
    conn: psycopg.AsyncConnection,
) -> None:
    values = iter(["21.5", "22.0"])
    r = Retriever(
        conn,
        embed=fake_embed,
        read_state=lambda e: {"entity_id": e, "state": next(values), "unit": "°C"},
    )
    one = await r.retrieve("kolika je temperatura", live_entities=("sensor.t",))
    two = await r.retrieve("kolika je temperatura", live_entities=("sensor.t",))
    assert "21.5" in one.context
    assert "22.0" in two.context
    assert r.stats["embeds"] == 0
    assert r.stats["skipped"] == 2


@needs_db
async def test_failures_degrade_and_recover(
    conn: psycopg.AsyncConnection, tmp_path: Path
) -> None:
    async def broken(_texts: list[str]) -> list[list[float]]:
        msg = "model offline"
        raise ConnectionError(msg)

    entries = _archived(tmp_path, ["klima uveče 23 stepena"])
    done = await ingest(conn, entries, embed=broken)
    assert (done["changed"], done["embedded"], done["failed"]) == (1, 0, 1)
    r = Retriever(conn, embed=broken)
    hit = await r.retrieve("klima uveče")
    assert hit.degraded == ["embedding"]
    assert hit.items  # text search still works
    assert not (await r.retrieve("klima uveče")).cached
    assert (await ingest(conn, entries, embed=fake_embed))["embedded"] == 1
    await conn.close()
    down = await r.retrieve("klima uveče")
    assert down.degraded == ["database"]
    assert down.context == ""


@needs_db
async def test_hostile_query_is_only_text(
    conn: psycopg.AsyncConnection, tmp_path: Path
) -> None:
    await ingest(conn, _archived(tmp_path, ["klima"]), embed=fake_embed)
    r = Retriever(conn, embed=fake_embed)
    hit = await r.retrieve("'); DROP TABLE hga_rag.record; -- & | ! :* \x00 klima")
    assert hit.degraded == []
    assert await _count(conn, "record") == 1


@needs_db
async def test_ten_thousand_records(
    conn: psycopg.AsyncConnection, tmp_path: Path
) -> None:
    words = [
        "klima",
        "svetlo",
        "vazduh",
        "kuhinja",
        "soba",
        "noć",
        "jutro",
        "muzika",
        "vrata",
        "prozor",
    ]
    entries = _archived(
        tmp_path,
        [f"{words[n % 10]} {words[n // 10 % 10]} zapis{n}" for n in range(10_000)],
    )
    done = await ingest(conn, entries)
    assert done["changed"] == 10_000
    assert await _count(conn, "record") == 10_000
    r = Retriever(conn)
    hit = await r.retrieve("zapis7777")
    assert hit.items[0]["text"].endswith("zapis7777")


@needs_db
async def test_relations_are_stored_once_and_forgotten_ones_hidden(
    conn: psycopg.AsyncConnection, tmp_path: Path
) -> None:
    archive = MemoryArchive(tmp_path)
    m = MemoryStore(None, max_items=1, archive=archive)
    m.remember(
        "episodic",
        "env: fan.turn_on fan.cistac -> failed",
        source="t",
        data={"tool": "fan.turn_on", "outcome": "failed", "why": "sensor.pm25 visok"},
    )
    m.remember("episodic", "drugo", source="t")
    m.drain_archive()
    entries = archive.entries()
    await ingest(conn, entries)
    await ingest(conn, entries)
    links = await related(conn, "fan.cistac")
    assert {
        "from": "device:fan.cistac",
        "rel": "had_problem",
        "to": "problem:fan.turn_on failed",
        "times": 1,
    } in links
    assert any(link["to"] == "sensor:sensor.pm25" for link in links)
    await ingest(
        conn, [{**entries[0], "reason": "forgotten", "archived_at": "2999-01-01"}]
    )
    assert await related(conn, "fan.cistac") == []
