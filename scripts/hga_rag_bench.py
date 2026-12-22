#!/usr/bin/env python3
# ruff: noqa: T201
"""
Measure retrieval before and after the optimisations, on synthetic data.

Needs a THROWAWAY database: its ``hga_rag`` schema is dropped.
The embedder is a deterministic stand-in, so model time is NOT measured;
the report counts how many model calls each variant would make.

  hga_rag_bench.py --dsn "host=127.0.0.1 dbname=ragtest user=tester" [--records N]
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import random
import statistics
import tempfile
import time
from typing import Any

from hga_rag import load_memory_modules

archive_mod, rag = load_memory_modules()
WORDS = [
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
    "senzor",
    "ventilator",
    "ovlaživač",
    "kupatilo",
    "hodnik",
    "spavaća",
    "dnevna",
    "grejanje",
    "hlađenje",
    "uključen",
    "isključen",
    "korisnik",
    "pravilo",
    "nivo",
    "brzina",
    "tišina",
    "alarm",
    "televizor",
    "pojačalo",
    "plan",
    "rezultat",
]


def word_vector(word: str, cache: dict[str, list[float]]) -> list[float]:
    """Return a fixed random direction for a word."""
    if word not in cache:
        rnd = random.Random(hashlib.sha256(word.encode()).digest())  # noqa: S311
        cache[word] = [rnd.gauss(0, 1) for _ in range(rag.DIMS)]
    return cache[word]


class Embedder:
    """Sum of word directions; counts its calls."""

    def __init__(self) -> None:
        """Start with no calls."""
        self.cache: dict[str, list[float]] = {}
        self.calls = 0

    async def __call__(self, texts: list[str]) -> list[list[float]]:
        """Embed each text."""
        self.calls += 1
        out = []
        for text in texts:
            total = [1e-6] * rag.DIMS
            for word in text.lower().split():
                if word.startswith("zapis"):  # an id: let text search find it
                    continue
                total = [
                    a + b
                    for a, b in zip(total, word_vector(word, self.cache), strict=True)
                ]
            out.append(total)
        return out


def make_entries(count: int) -> list[dict[str, Any]]:
    """Return ``count`` synthetic archive entries, each with a unique token."""
    rnd = random.Random(7)  # noqa: S311
    return [
        archive_mod.make_entry(
            "limit",
            {
                "id": f"r{n}",
                "kind": "episodic",
                "text": " ".join(rnd.sample(WORDS, 6)) + f" zapis{n}",
                "source": "bench",
                "created": "2026-12-01T00:00:00+00:00",
            },
        )
        for n in range(count)
    ]


def make_requests(entries: list[dict[str, Any]]) -> list[tuple[str, str | None]]:
    """Return a fixed mix of requests: (text, id that should be found)."""
    rnd = random.Random(11)  # noqa: S311
    asked = rnd.sample(entries, 20)
    history = [(f"zašto {e['item']['text']}", e["item"]["id"]) for e in asked]
    other = [("upali svetlo u kuhinji", None), ("hvala", None),
             ("kolika je temperatura", None), ("ugasi televizor", None)]  # fmt: skip
    mix = [rnd.choice(history) for _ in range(100)]
    mix += [rnd.choice(other) for _ in range(100)]
    rnd.shuffle(mix)
    return mix


def percentile(values: list[float], part: float) -> float:
    """Return the value at ``part`` (0..1) of the sorted list."""
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * part))]


async def run(
    conn: Any, requests: list[tuple[str, str | None]], *, optimised: bool
) -> dict[str, Any]:
    """Run all requests one variant's way and summarise them."""
    embed = Embedder()
    retriever = rag.Retriever(
        conn,
        embed=embed,
        cache_size=256 if optimised else 0,
        max_chars=2000 if optimised else 10**9,
        db_timeout=60,
        embed_timeout=60,
        read_state=lambda e: {"entity_id": e, "state": "21", "unit": "°C"},
    )
    times, chars, hits, asked = [], 0, 0, 0
    for text, want in requests:
        start = time.perf_counter()
        if optimised:
            out = await retriever.retrieve(text, live_entities=("sensor.t",))
            items, context = out.items, out.context
        else:  # every request searches and takes everything it got back
            items, _ = await retriever.search(text)
            context = "\n".join(i["text"] for i in items)
        times.append((time.perf_counter() - start) * 1000)
        chars += len(context)
        if want:
            asked += 1
            hits += any(i["id"] == want for i in items)
    return {
        "p50_ms": round(percentile(times, 0.5), 2),
        "p95_ms": round(percentile(times, 0.95), 2),
        "mean_ms": round(statistics.fmean(times), 2),
        "total_s": round(sum(times) / 1000, 2),
        "model_calls": embed.calls,
        "context_chars": chars,
        "hit_at_8": f"{hits}/{asked}",
    }


async def hnsw_recall(conn: Any, queries: list[str]) -> str:
    """Compare the index's 10 nearest with an exact scan."""
    embed = Embedder()
    sql = (
        "SELECT record_id FROM hga_rag.vector ORDER BY embedding <=> %s::vector "
        "LIMIT 10"
    )
    found = total = 0
    for query in queries:
        vec = rag._vector((await embed([query]))[0])  # noqa: SLF001
        near = {r[0] for r in await (await conn.execute(sql, (vec,))).fetchall()}
        async with conn.transaction():
            await conn.execute("SET LOCAL enable_indexscan = off")
            exact = {r[0] for r in await (await conn.execute(sql, (vec,))).fetchall()}
        found += len(near & exact)
        total += len(exact)
    return f"{found / total:.2f}"


async def main() -> None:
    """Load the data, then measure both variants."""
    import psycopg  # noqa: PLC0415

    parser = argparse.ArgumentParser()
    parser.add_argument("--dsn", required=True)
    parser.add_argument("--records", type=int, default=10_000)
    args = parser.parse_args()
    entries = make_entries(args.records)
    requests = make_requests(entries)
    async with await psycopg.AsyncConnection.connect(args.dsn, autocommit=True) as conn:
        await conn.execute("DROP SCHEMA IF EXISTS hga_rag CASCADE")
        await rag.ensure_schema(conn, indexes=False)
        start = time.perf_counter()
        await rag.ingest(conn, entries, embed=Embedder(), batch=200)
        print(f"records={args.records} load_s={time.perf_counter() - start:.1f}")
        await conn.execute("ANALYZE")
        print("before:", await run(conn, requests, optimised=False))
        start = time.perf_counter()
        await rag.ensure_schema(conn)
        await conn.execute("ANALYZE")
        print(f"index_build_s={time.perf_counter() - start:.1f}")
        print("indexes_only:", await run(conn, requests, optimised=False))
        print("after: ", await run(conn, requests, optimised=True))
        texts = [t for t, w in requests if w][:20]
        print("hnsw_recall_at_10:", await hnsw_recall(conn, texts))
        cur = await conn.execute(
            "SELECT pg_size_pretty(sum(pg_total_relation_size(c.oid))) FROM pg_class c"
            " JOIN pg_namespace n ON n.oid = relnamespace WHERE nspname = 'hga_rag'"
            " AND relkind = 'r'"
        )
        print("schema_size:", (await cur.fetchone())[0])
    for count in (1000, args.records):  # the file search used without a database
        with tempfile.TemporaryDirectory() as directory:
            archive = archive_mod.MemoryArchive(directory)
            archive.append(entries[:count])
            start = time.perf_counter()
            fresh = archive_mod.MemoryArchive(directory)
            matched = [
                e
                for e in fresh.entries()
                if archive_mod.matches(entries[5]["item"]["text"], e["item"])
            ]
            print(
                f"file_search records={count} ms="
                f"{(time.perf_counter() - start) * 1000:.0f} matched={len(matched)}"
            )


if __name__ == "__main__":
    asyncio.run(main())
