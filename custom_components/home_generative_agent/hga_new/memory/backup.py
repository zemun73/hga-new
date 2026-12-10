"""
A copy of the memory in a plain file, so what the brain learned can be restored.

It only writes new files into one folder (``hga_backups`` in the HA config
directory) and never removes or overwrites an older one: what to keep is the
user's decision.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

FOLDER = "hga_backups"


def write_backup(
    config_dir: str, items: list[dict[str, Any]], stamp: str
) -> dict[str, Any]:
    """Write ``memory-<stamp>.json`` (blocking: call from an executor)."""
    folder = Path(config_dir) / FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"memory-{stamp}.json"
    n = 1
    while path.exists():  # never overwrite an earlier copy
        n += 1
        path = folder / f"memory-{stamp}-{n}.json"
    path.write_text(
        json.dumps({"stamp": stamp, "count": len(items), "items": items}),
        encoding="utf-8",
    )
    files = sorted(folder.glob("memory-*.json"))
    return {
        "file": str(path),
        "items": len(items),
        "bytes": path.stat().st_size,
        "backups_kept": len(files),
    }
