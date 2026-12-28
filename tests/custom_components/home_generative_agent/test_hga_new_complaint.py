# ruff: noqa: S101
"""HGA NEW: a bare complaint is answered with a question, never acted on."""

from __future__ import annotations

import pytest

from custom_components.home_generative_agent.hga_new.complaint import (
    is_bare_complaint,
)


@pytest.mark.parametrize(
    "text",
    [
        "nisi",
        "Nisi.",
        "ma nisi to uradio",
        "nije to",
        "Pogrešno",
        "ništa se nije desilo",
        "nisi me razumeo",
    ],
)
def test_a_complaint_alone(text: str) -> None:
    assert is_bare_complaint(text)


@pytest.mark.parametrize(
    "text",
    ["ne", "nisi ugasio svetlo u kuhinji", "nije to, upali lampe", "ugasi svetla"],
)
def test_a_sentence_that_says_what_to_do(text: str) -> None:
    assert not is_bare_complaint(text)
