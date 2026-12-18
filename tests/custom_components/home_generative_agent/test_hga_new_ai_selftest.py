"""Tests for the AI self-test cases: a sensible answer passes, a wrong one fails."""

from __future__ import annotations

import json

import pytest

from custom_components.home_generative_agent.hga_new.ai_selftest import all_cases

GOOD = {
    "klima-hladno": {"hvac_mode": "heat", "temperature": 24, "why": "x"},
    "klima-toplo": {"hvac_mode": "off", "why": "x"},
    "klima-u-redu": {"why": "x"},
    "klima-ugasena": {"hvac_mode": "heat", "temperature": 24, "why": "x"},
    "vazduh-noc": {"purifier_pct": 50, "why": "x"},
    "vazduh-cisto": {"purifier_pct": 25, "why": "x"},
    "vazduh-vlazno": {"humidifier": False, "why": "x"},
    "vazduh-prljavo": {"purifier_pct": 100, "why": "x"},
    "svetlo-mrak": {"do": True, "brightness": 70, "why": "x"},
    "svetlo-podne": {"do": False, "why": "x"},
    "svetlo-kuhinja-odlazak": {"do": True, "why": "x"},
    "muzika-fraze": {"search": ["Bijelo Dugme", "Parni Valjak"]},
    "muzika-izbor": {"pick": [1, 2, 4, 5, 9]},
}
BAD = {
    "klima-hladno": {"hvac_mode": "heat", "temperature": 20},
    "klima-toplo": {"hvac_mode": "heat", "temperature": 24},
    "klima-u-redu": {"hvac_mode": "off"},
    "klima-ugasena": {"hvac_mode": "off"},
    "vazduh-noc": {"purifier_pct": 100},
    "vazduh-cisto": {"purifier_pct": 100},
    "vazduh-vlazno": {"humidifier": True},
    "vazduh-prljavo": {"purifier_pct": 25},
    "svetlo-mrak": {"do": False},
    "svetlo-podne": {"do": True},
    "svetlo-kuhinja-odlazak": {"do": False},
    "muzika-fraze": {"search": []},
    "muzika-izbor": {"pick": [3, 6]},
}


def test_every_case_has_both_answers() -> None:
    """Each case is covered by a good and a bad answer here."""
    ids = {c.id for c in all_cases()}
    assert ids == set(GOOD) == set(BAD)


@pytest.mark.parametrize("case", all_cases(), ids=lambda c: c.id)
def test_good_passes_and_bad_fails(case) -> None:
    """A sensible answer passes the case and a wrong one does not."""
    assert case.check(json.dumps(GOOD[case.id]))[0]
    assert not case.check(json.dumps(BAD[case.id]))[0]
    assert not case.check("nije JSON")[0]
