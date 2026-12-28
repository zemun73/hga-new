"""The override file for entity ids, and the guard that keeps ids behind it."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import TYPE_CHECKING

from custom_components.home_generative_agent.hga_new import devices

if TYPE_CHECKING:
    import pytest

PACKAGE = Path(devices.__file__).parent
ENTITY = re.compile(
    r"^(sensor|binary_sensor|light|climate|fan|humidifier|media_player|input_boolean"
    r"|input_datetime)\.[a-z0-9_]*[a-z0-9]$"
)
SERVICE = re.compile(
    r"\.(turn_on|turn_off|toggle|reload|volume_\w+|media_\w+|set_\w+)$"
)
# Service rules, training data and model self-tests: not this home's wiring.
EXEMPT = {
    "devices.py",
    "gateway/policy.py",
    "nano/media.py",
    "ai_selftest.py",
    "iceman/protocol.py",
    "iceman/language.py",
}


def test_override_file_replaces_ids(tmp_path: Path) -> None:
    """Good lines are read; another domain or a non-id is skipped."""
    path = tmp_path / "hga_devices.json"
    path.write_text(
        '{"light.a": "light.b", "light.c": "switch.c", "x": "light.d"}',
        encoding="utf-8",
    )
    assert devices.load_overrides(path) == {"light.a": "light.b"}


def test_missing_or_broken_file_changes_nothing(tmp_path: Path) -> None:
    """No file and bad JSON both mean the defaults."""
    assert devices.load_overrides(tmp_path / "none.json") == {}
    broken = tmp_path / "hga_devices.json"
    broken.write_text("[", encoding="utf-8")
    assert devices.load_overrides(broken) == {}
    broken.write_text("[]", encoding="utf-8")
    assert devices.load_overrides(broken) == {}
    assert devices.dev("light.anything") == "light.anything"


def test_replacements_apply_inside_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    """Whole ids are replaced once; a longer id that starts alike is not."""
    monkeypatch.setattr(
        devices, "_OVERRIDES", {"light.a": "light.b", "light.b": "light.a"}
    )
    text = "entity_id: light.a, light.b, light.a_2 {{ states.light.a.state }}"
    assert devices.replace_in(text) == (
        "entity_id: light.b, light.a, light.a_2 {{ states.light.b.state }}"
    )


def test_no_entity_id_bypasses_dev() -> None:
    """A new hardcoded id must be written as dev("...")."""
    bare: list[str] = []
    for file in PACKAGE.rglob("*.py"):
        name = file.relative_to(PACKAGE).as_posix()
        if name in EXEMPT:
            continue
        tree = ast.parse(file.read_text(encoding="utf-8"))
        wrapped = {
            id(arg)
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "dev"
            for arg in node.args
        }
        bare += [
            f"{name}:{node.lineno}:{node.value}"
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and ENTITY.match(node.value)
            and not SERVICE.search(node.value)
            and "canary" not in node.value
            and id(node) not in wrapped
        ]
    assert bare == []
