"""The memory backup writes new files and never touches an older one."""

# ruff: noqa: S101
from __future__ import annotations

import json
from pathlib import Path

from custom_components.home_generative_agent.hga_new.memory import (
    MemoryStore,
    write_backup,
)


def test_backup_writes_a_readable_copy(tmp_path: Path) -> None:
    mem = MemoryStore(None)
    mem.remember("semantic", "fakt", source="test", tags=["x"])
    got = write_backup(str(tmp_path), mem.export(), "20261210-2100")
    data = json.loads(Path(got["file"]).read_text(encoding="utf-8"))
    assert data["count"] == 1
    assert data["items"][0]["text"] == "fakt"
    assert got["backups_kept"] == 1


def test_backup_never_overwrites_an_earlier_copy(tmp_path: Path) -> None:
    first = write_backup(str(tmp_path), [{"a": 1}], "same")
    before = Path(first["file"]).read_text(encoding="utf-8")
    second = write_backup(str(tmp_path), [{"a": 2}], "same")
    assert second["file"] != first["file"]
    assert Path(first["file"]).read_text(encoding="utf-8") == before
    assert second["backups_kept"] == 2
