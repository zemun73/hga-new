"""Tests for the AI lamp judge."""

from __future__ import annotations

from custom_components.home_generative_agent.hga_new.light_brain import parse_verdict


def test_verdict_is_checked() -> None:
    """A usable answer is clamped; an unusable one is dropped."""
    v = parse_verdict({"do": True, "brightness": 300, "why": "ok"})
    assert v is not None
    assert v.do
    assert v.brightness == 100
    assert parse_verdict({"do": "da"}) is None
