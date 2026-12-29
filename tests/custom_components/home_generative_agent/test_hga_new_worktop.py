"""The kitchen work light: vibration or a stay on, two quiet minutes off."""

from __future__ import annotations

import pytest

from custom_components.home_generative_agent.hga_new.environment.worktop import (
    WorktopContext,
    decide,
)


@pytest.mark.parametrize(
    ("ctx", "action"),
    [
        (WorktopContext("off", "on", "off", 1, 999), "on"),
        (WorktopContext("off", "on", "on", 600, 10), "none"),
        (WorktopContext("off", "off", "on", 999, 119), "none"),
        (WorktopContext("off", "off", "on", 999, 130), "on"),
        # switched off by hand while somebody stays: left off
        (WorktopContext("off", "off", "on", 999, 600), "none"),
        (WorktopContext("on", "off", "off", 130, 500), "off"),
        (WorktopContext("on", "off", "off", 500, 130), "off"),
        (WorktopContext("on", "off", "off", 60, 500), "none"),
        (WorktopContext("on", "off", "on", 500, 500), "none"),
        (WorktopContext("on", "on", "off", 5, 500), "none"),
        # switched on by hand in an empty kitchen: not switched straight off
        (WorktopContext("on", "off", "off", 3600, 3600), "none"),
        (WorktopContext("on", None, "off", 0, 130), "off"),
        (WorktopContext(None, "on", "on", 1, 130), "none"),
    ],
)
def test_decide(ctx: WorktopContext, action: str) -> None:
    assert decide(ctx).action == action
