#!/usr/bin/env python3
"""
Load the memory archive into PostgreSQL (schema ``hga_rag``) and search it.

The password is never passed on the command line: PostgreSQL's own
``~/.pgpass`` or ``PGPASSWORD`` supplies it.

  hga_rag.py ingest --archive /config/hga_archive --dsn "host=H dbname=hga user=U"
  hga_rag.py search "ovlaživač noću" --dsn "..."

Add ``--ollama http://PC:11434`` to embed with BGE-M3; without it the search
is by text only.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import sys
import types
import urllib.request
from pathlib import Path
from typing import Any


def load_memory_modules() -> Any:
    """Import archive and rag without importing the Home Assistant integration."""
    root = Path(__file__).resolve().parents[1]
    memory = root / "custom_components/home_generative_agent/hga_new/memory"
    package = types.ModuleType("hga_memory")
    package.__path__ = [str(memory)]
    sys.modules["hga_memory"] = package
    return (
        importlib.import_module("hga_memory.archive"),
        importlib.import_module("hga_memory.rag"),
    )


def ollama_embed(url: str, model: str) -> Any:
    """Return an embedder that asks an Ollama server."""

    def call(texts: list[str]) -> list[list[float]]:
        request = urllib.request.Request(  # noqa: S310 - address given by the user
            f"{url.rstrip('/')}/api/embed",
            data=json.dumps({"model": model, "input": texts}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=120) as reply:  # noqa: S310
            return json.load(reply)["embeddings"]

    async def embed(texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(call, texts)

    return embed


async def main() -> None:
    """Run ``ingest`` or ``search``."""
    parser = argparse.ArgumentParser(description="HGA memory archive and RAG")
    parser.add_argument("command", choices=("ingest", "search"))
    parser.add_argument("query", nargs="?", default="")
    parser.add_argument("--dsn", required=True, help="without a password")
    parser.add_argument("--archive", help="the hga_archive directory (ingest)")
    parser.add_argument("--ollama", help="Ollama address for embeddings")
    parser.add_argument("--model", default="bge-m3")
    args = parser.parse_args()
    if "password" in args.dsn:
        parser.error("do not put the password in --dsn; use ~/.pgpass or PGPASSWORD")

    import psycopg  # noqa: PLC0415 - not needed for --help

    archive_mod, rag = load_memory_modules()
    embed = ollama_embed(args.ollama, args.model) if args.ollama else None
    async with await psycopg.AsyncConnection.connect(args.dsn, autocommit=True) as conn:
        if args.command == "ingest":
            if not args.archive:
                parser.error("ingest needs --archive")
            entries = archive_mod.MemoryArchive(args.archive).entries()
            await rag.ensure_schema(conn)
            result = await rag.ingest(conn, entries, embed=embed, model=args.model)
        else:
            found = await rag.Retriever(conn, embed=embed, model=args.model).retrieve(
                args.query
            )
            result = {"context": found.context, "ms": found.timings}
    print(json.dumps(result, ensure_ascii=False, indent=2))  # noqa: T201


if __name__ == "__main__":
    asyncio.run(main())
