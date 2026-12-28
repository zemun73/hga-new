"""Guard: the new brain acts on the house only through the Tool Gateway."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).parents[3] / "custom_components" / "home_generative_agent"
NEW = ROOT / "hga_new"
CALL = re.compile(r"services\.async_call\(")

# The only places in hga_new that call a service directly.
ALLOWED = {
    "gateway/gateway.py": 1,  # the single execution point
    "music/adapter.py": 2,  # music_assistant search/get_queue: read-only answers
    "news/adapter.py": 1,  # news_card get_entries: read-only headlines
    "weather_voice.py": 1,  # weather get_forecasts: read-only forecast
    "weather_talk.py": 1,  # weather get_forecasts: read-only forecast
}

# Legacy code outside hga_new (inventory; migration waits for the shadow report).
LEGACY_INVENTORY_MAX = 30


def _count(path: Path) -> int:
    return len(CALL.findall(path.read_text(encoding="utf-8")))


def test_hga_new_calls_services_only_through_the_gateway() -> None:
    found = {str(p.relative_to(NEW)): n for p in NEW.rglob("*.py") if (n := _count(p))}
    assert found == ALLOWED


def test_the_music_adapter_only_reads() -> None:
    text = (NEW / "music" / "adapter.py").read_text(encoding="utf-8")
    called = set(re.findall(r'_call\(\s*"(\w+)"', text)) | {"get_queue"}
    assert called <= {"search", "get_library", "get_queue"}


def test_legacy_direct_calls_do_not_grow() -> None:
    total = sum(_count(p) for p in ROOT.rglob("*.py") if NEW not in p.parents)
    assert total <= LEGACY_INVENTORY_MAX, (
        "new direct service calls outside the Gateway: route them through it"
    )


def test_the_news_adapter_only_reads() -> None:
    text = (NEW / "news" / "adapter.py").read_text(encoding="utf-8")
    assert re.findall(r'async_call\(\s*"(\w+)",\s*"(\w+)"', text) == [
        ("news_card", "get_entries")
    ]
