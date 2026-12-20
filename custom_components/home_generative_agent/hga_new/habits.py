"""What the user set by hand, as short lines the scene designer can use."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .memory import MemoryStore

MAX_LINES = 8
_KITCHEN_TAG = "kitchen:look"
_LIGHT_TAG = "light:brightness"


def _ts(item: Any) -> float:
    try:
        return float(item.data.get("ts") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def learned_habits(memory: MemoryStore | None) -> list[str]:
    """Return the newest hand-made light settings, one line per lamp or band."""
    if memory is None:
        return []
    lines: list[tuple[float, str]] = []
    seen: set[str] = set()
    lamps = sorted(
        memory.recall_quiet(tags=["light", _LIGHT_TAG], limit=50),
        key=_ts,
        reverse=True,
    )
    for item in lamps:
        key = f"{item.data.get('entity')}|{item.data.get('band')}"
        key = key if item.data.get("entity") else item.text.split(":")[0]
        band = item.data.get("band", "")
        if f"{key}|{band}" in seen:
            continue
        seen.add(f"{key}|{band}")
        lines.append((_ts(item), item.text))
    kitchen = sorted(
        memory.recall_quiet(tags=["kitchen", _KITCHEN_TAG], limit=50),
        key=_ts,
        reverse=True,
    )
    bands: set[str] = set()
    for item in kitchen:
        band = str(item.data.get("band") or "")
        pct = item.data.get("brightness")
        if not band or band in bands or pct is None:
            continue
        bands.add(band)
        kelvin = item.data.get("kelvin")
        extra = f" / {kelvin} K" if kelvin else ""
        lines.append((_ts(item), f"kuhinja ({band}): ručno {pct}%{extra}"))
    lines.sort(key=lambda x: x[0], reverse=True)
    return [text for _, text in lines[:MAX_LINES]]
