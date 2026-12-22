"""
Search the memory archive by meaning, in PostgreSQL + pgvector (off by default).

Embeddings come from a local server the user names (BGE-M3 on Ollama). The
archive file stays the source of truth: the database holds a copy of the
records that may reach a model, and ``past_notes`` checks each found id against
the archive again. Nothing outside the ``hga_rag`` schema is written.

Any failure means "nothing found by meaning": the word search goes on alone.

No Home Assistant imports.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import TYPE_CHECKING, Any

from psycopg.rows import tuple_row

from .archive import make_entry
from .rag import _vector, ensure_schema, ingest

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Coroutine

    from .rag import Embed
    from .store import MemoryStore

LOGGER = logging.getLogger(__name__)

MODEL = "bge-m3"
# Cosine similarity below this is not a match. Not yet tuned on real data.
MIN_SIMILARITY = 0.5
CANDIDATES = 6
EMBED_TIMEOUT_S = 4.0
DB_TIMEOUT_S = 4.0
_USABLE = {"limit", "decay"}
_EXTRA = ("archive_reason", "archived_at", "score")

_NEAREST = """
SELECT v.record_id FROM hga_rag.vector v
JOIN hga_rag.record r ON r.id = v.record_id
WHERE v.model = %(model)s AND r.state = 'archived'
  AND 1 - (v.embedding <=> %(vec)s::vector) >= %(min)s
ORDER BY v.embedding <=> %(vec)s::vector LIMIT %(limit)s
"""


class MeaningSearch:
    """Keep the database copy up to date and find records close to a question."""

    def __init__(
        self,
        pool: Any,
        embed: Embed,
        memory: MemoryStore,
        spawn: Callable[[Coroutine[Any, Any, None]], Any],
    ) -> None:
        """``spawn`` runs a coroutine in the background."""
        self._pool = pool
        self._embed = embed
        self._memory = memory
        self._spawn = spawn
        self._syncing = False
        self._ready = False
        self._last: tuple[str, list[str]] = ("", [])

    async def _connection(self) -> AsyncIterator[Any]:
        async with self._pool.connection() as conn:
            before = conn.row_factory
            conn.row_factory = tuple_row  # ``rag`` reads rows by position
            try:
                yield conn
            finally:
                conn.row_factory = before

    async def sync(self) -> dict[str, int]:
        """Copy new usable archive records to the database and embed them."""
        items = await asyncio.to_thread(self._memory.search_archive, "", limit=10**9)
        entries = [
            {
                **make_entry(
                    item["archive_reason"],
                    {k: v for k, v in item.items() if k not in _EXTRA},
                ),
                "archived_at": item["archived_at"],
            }
            for item in items
            if item["archive_reason"] in _USABLE
        ]
        connection = contextlib.asynccontextmanager(self._connection)
        async with connection() as conn:
            if not self._ready:
                await ensure_schema(conn)
                self._ready = True
            result = await ingest(conn, entries, embed=self._embed, model=MODEL)
        self._last = ("", [])
        return result

    async def _sync_quietly(self) -> None:
        try:
            result = await self.sync()
            if result["failed"]:
                LOGGER.warning(
                    "Meaning search: %d record(s) not embedded", result["failed"]
                )
        except Exception as err:  # noqa: BLE001 - a background copy must not raise
            LOGGER.warning("Meaning search: copy failed (%s)", type(err).__name__)
        finally:
            self._syncing = False

    def schedule_sync(self) -> None:
        """Start a background copy unless one is running."""
        if not self._syncing:
            self._syncing = True
            self._spawn(self._sync_quietly())

    async def search(self, question: str) -> list[str]:
        """Return ids of records close in meaning; [] on any problem."""
        if question == self._last[0]:
            return self._last[1]
        self.schedule_sync()  # this question uses what is already copied
        try:
            async with asyncio.timeout(EMBED_TIMEOUT_S):
                vec = _vector((await self._embed([question]))[0])
            connection = contextlib.asynccontextmanager(self._connection)
            async with asyncio.timeout(DB_TIMEOUT_S), connection() as conn:
                cur = await conn.execute(
                    _NEAREST,
                    {
                        "model": MODEL,
                        "vec": vec,
                        "min": MIN_SIMILARITY,
                        "limit": CANDIDATES,
                    },
                )
                ids = [row[0] for row in await cur.fetchall()]
        except Exception as err:  # noqa: BLE001 - fall back to the word search
            LOGGER.warning("Meaning search unavailable (%s)", type(err).__name__)
            return []
        self._last = (question, ids)
        return ids
