"""
Append-only archive of memories that leave the active set.

One JSON line per archived version, holding the complete original record
(text, metadata, id, timestamps). Lines are only ever appended: nothing is
rewritten or removed. The newest line of an id is its current state.

The class does blocking file I/O; call it from an executor inside Home
Assistant. It has no Home Assistant imports, so scripts can use it too.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .semantic import fold, similarity

LOGGER = logging.getLogger(__name__)

ARCHIVE_DIR = "hga_archive"
ARCHIVE_FILE = "memory-archive.jsonl"
# Why a record left the active set.
FORGOTTEN = "forgotten"  # withdrawn on purpose: hidden unless asked for
DAMAGED = "damaged"  # could not be read as a memory: kept as it was
NEAR_MIN = 0.5


def make_entry(reason: str, item: dict[str, Any]) -> dict[str, Any]:
    """Return an archive entry for a memory record."""
    return {
        "reason": reason,
        "archived_at": datetime.now(UTC).isoformat(),
        "item": item,
    }


def record_id(item: dict[str, Any]) -> str:
    """Return the record's id, or a stable one made from a damaged record."""
    return str(item.get("id") or f"damaged-{_digest(item)[:16]}")


def _digest(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8", "surrogatepass")).hexdigest()


def content_hash(entry: dict[str, Any]) -> str:
    """Return what makes two versions the same: reason and record."""
    return _digest([entry["reason"], entry["item"]])


def matches(query: str, item: dict[str, Any]) -> float:
    """Return how well a record matches the query; 0.0 means not at all."""
    want = set(fold(query).split())
    if not want:
        return 1.0
    text = str(item.get("text", ""))
    tags = [str(t) for t in item.get("tags") or []]
    overlap = len(want & set(fold(" ".join([text, *tags])).split()))
    if overlap:
        return float(overlap)
    near = similarity(query, text)
    return near if near >= NEAR_MIN else 0.0


class MemoryArchive:
    """The archive file in one directory."""

    def __init__(self, directory: str | Path) -> None:
        """Use ``directory``; it is created on the first write."""
        self.path = Path(directory) / ARCHIVE_FILE
        self.damaged_lines = 0
        self._lock = threading.RLock()
        self._index: dict[str, dict[str, Any]] | None = None

    def _load(self) -> dict[str, dict[str, Any]]:
        """Read the file once; a torn or damaged line is skipped, not removed."""
        if self._index is not None:
            return self._index
        index: dict[str, dict[str, Any]] = {}
        self.damaged_lines = 0
        if self.path.exists():
            with self.path.open("rb") as handle:
                for line in handle:
                    try:
                        entry = json.loads(line)
                        index[record_id(entry["item"])] = entry
                        entry["reason"], entry["archived_at"]
                    except (ValueError, KeyError, TypeError, AttributeError):
                        self.damaged_lines += 1
        if self.damaged_lines:
            LOGGER.warning(
                "%d unreadable line(s) in %s were skipped and left in place",
                self.damaged_lines,
                self.path,
            )
        self._index = index
        return index

    def append(self, entries: list[dict[str, Any]]) -> int:
        """
        Write entries durably; return how many lines were added.

        Returns only after the data is on disk. An entry equal to the newest
        version of its id is not written again, so repeating a write after a
        crash or an error makes no duplicates. Raises OSError on failure.
        """
        with self._lock:
            index = self._load()
            new: dict[str, dict[str, Any]] = {}
            lines: list[str] = []
            for entry in entries:
                rid = record_id(entry["item"])
                last = new.get(rid) or index.get(rid)
                if last and content_hash(last) == content_hash(entry):
                    continue
                new[rid] = entry
                lines.append(json.dumps(entry, ensure_ascii=False, default=str))
            if not lines:
                return 0
            data = ("\n".join(lines) + "\n").encode("utf-8", "backslashreplace")
            try:
                self._write(data)
            except OSError:
                self._index = None  # part may be on disk: read it again
                raise
            index.update(new)
            return len(lines)

    def _write(self, data: bytes) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        created = not self.path.exists()
        with self.path.open("a+b") as handle:
            if handle.seek(0, os.SEEK_END):
                handle.seek(-1, os.SEEK_END)
                if handle.read(1) != b"\n":
                    data = b"\n" + data  # an earlier write was cut off
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if created:
            fd = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)

    def get(self, rid: str) -> dict[str, Any] | None:
        """Return the newest entry of an id."""
        with self._lock:
            return self._load().get(rid)

    def entries(self) -> list[dict[str, Any]]:
        """Return the newest entry of every id."""
        with self._lock:
            return list(self._load().values())
