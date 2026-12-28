"""The weather is spoken only when there is a reason, and never with made-up numbers."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from custom_components.home_generative_agent.hga_new.night import is_goodnight
from custom_components.home_generative_agent.hga_new.weather_talk import (
    find_reasons,
    judged,
)

NOW = datetime.fromisoformat("2026-12-29T10:00:00+01:00")


def _row(hours: int, condition: str = "cloudy", temperature: float = 6.0) -> dict:
    return {
        "datetime": (NOW + timedelta(hours=hours)).isoformat(),
        "condition": condition,
        "temperature": temperature,
    }


def _find(rows: list[dict], **over: object) -> list[str]:
    facts = {"raining": False, "temperature": 6.0, "gusts": 10.0, "pm25": 20.0}
    return [r.key for r in find_reasons(rows, NOW, **{**facts, **over})]


def test_quiet_weather_gives_no_reason() -> None:
    assert _find([_row(1), _row(3)]) == []


def test_each_reason() -> None:
    assert _find([_row(1, "rainy")]) == ["kisa"]
    assert _find([_row(1, "rainy")], raining=True) == []
    assert _find([_row(5, "rainy")]) == []
    assert _find([_row(1, "snowy")]) == ["sneg"]
    assert _find([_row(8, temperature=-2.0)]) == ["mraz"]
    assert _find([_row(4, temperature=1.0)], temperature=9.0) == ["zahladjenje"]
    assert _find([], gusts=60.0, pm25=90.0) == ["vetar", "vazduh"]


def test_model_may_decline_but_not_invent() -> None:
    reason = find_reasons(
        [], NOW, raining=False, temperature=6.0, gusts=60.0, pm25=None
    )[0]
    assert judged("NE.", reason) is None
    assert judged("Duva 60 km/h, zatvori prozor.", reason).startswith("Duva")
    assert judged("Duva 90 km/h.", reason) == reason.plain
    assert judged("", reason) == reason.plain


@pytest.mark.parametrize(
    ("heard", "expected"),
    [
        (" Lako noči.", True),
        (" Lakunot.", True),
        ("laku noć", True),
        ("lako not", True),
        ("lako noću radim", False),
        ("pusti lako noči", False),
    ],
)
def test_goodnight_as_it_was_really_heard(heard: str, expected: bool) -> None:  # noqa: FBT001
    assert is_goodnight(heard) is expected
