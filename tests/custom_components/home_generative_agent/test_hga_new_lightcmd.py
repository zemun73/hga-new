# ruff: noqa: S101
"""Tests for the spoken light commands (no model involved)."""

from __future__ import annotations

import pytest

from custom_components.home_generative_agent.hga_new.lightcmd import (
    is_command,
    parse_percent,
    targets,
)


@pytest.mark.parametrize(
    ("text", "percent"),
    [
        ("pojačaj svetlo u kuhinji na 60 posto", 60),
        ("svetlo u kuhinji na šezdeset posto", 60),
        ("svetlo kuhinja na pedeset pet posto", 55),
        ("ugasi radno svetlo", None),
    ],
)
def test_commands_are_ours(text: str, percent: int | None) -> None:
    """A plain light command is done by the brain."""
    assert is_command(text)
    assert parse_percent(text) == percent


@pytest.mark.parametrize(
    "text",
    [
        "da li je upaljeno svetlo u kuhinji",
        "kakvo je svetlo u kuhinji",
        "ugasi televizor",
        "otkljucaj ulazna vrata",
        "ugasi muziku i svetlo u kuhinji",
        "upali svetlo u kuhinji za film",
    ],
)
def test_other_sentences_go_on(text: str) -> None:
    """Questions, other devices and mixed sentences are not taken."""
    assert not is_command(text)


def test_targets() -> None:
    """The right lamps are named."""
    assert [g[0] for g in targets("ugasi radno svetlo u kuhinji")] == ["kitchen_work"]
    assert [g[0] for g in targets("pojačaj svetlo u kuhinji")] == ["kitchen"]
    assert [g[0] for g in targets("ugasi svetlo slika")] == ["picture"]
