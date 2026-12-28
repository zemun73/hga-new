"""Mis-heard commands are put right, never for locks, and the pairs are learned."""

from __future__ import annotations

import pytest

from custom_components.home_generative_agent.hga_new.heard import (
    LEARN_AFTER,
    HeardFixer,
)


@pytest.mark.parametrize(
    ("heard", "meant"),
    [
        ("Ustiti televizor.", "pusti televizor"),
        ("ugazi svetlo u kuhinji", "ugasi svetlo u kuhinji"),
        ("upalli lampu", "upali lampu"),
        ("pojasaj televizor", "pojacaj televizor"),
        ("smanjii klimu", "smanji klimu"),
        ("Usteknaj televizor.", "utisaj televizor"),
        ("Ustani Netflix", "pusti netflix"),
    ],
)
def test_slips_are_repaired(heard: str, meant: str) -> None:
    """A slipped verb next to a known device becomes the verb meant."""
    fixed, repairs = HeardFixer().correct(heard)
    assert fixed == meant
    assert repairs


@pytest.mark.parametrize(
    "text",
    [
        "pusti televizor",
        "ustiti",  # no device named: not guessed
        "kako je vreme",
        "ustiti bravu",  # a lock is never guessed at
        "otkljucaj vrata",
        "iskljuci alarm",
        "ustiti kameru",
    ],
)
def test_nothing_else_is_touched(text: str) -> None:
    """Right words, sentences without a device and protected devices stay as heard."""
    fixed, repairs = HeardFixer().correct(text)
    assert fixed == text
    assert not repairs


def test_a_pair_is_learned_after_enough_successes() -> None:
    """Only a repair that ended well counts, and a failed one never does."""
    saved = []
    fixer = HeardFixer(on_change=lambda: saved.append(1))
    # "ustitt" is two letters from nothing in the seed: use a made-up slip
    word = "pustii"
    for _ in range(LEARN_AFTER - 1):
        fixer.note_attempt([(word, "pusti")])
        fixer.note_result(ok=True)
    assert word not in fixer.learned
    fixer.note_attempt([(word, "pusti")])
    fixer.note_result(ok=False)
    assert word not in fixer.learned
    fixer.note_attempt([(word, "pusti")])
    fixer.note_result(ok=True)
    assert fixer.learned[word] == "pusti"
    again = HeardFixer()
    again.load(fixer.dump())
    assert again.learned[word] == "pusti"
    assert saved


def test_a_transcript_that_is_the_prompt_is_not_speech() -> None:
    """A silent clip comes back as the STT prompt; it must never be a command."""
    from custom_components.home_generative_agent.stt import _echoes_prompt  # noqa: PLC0415

    prompt = (
        "Korisnik pametne kuće govori srpskim jezikom i izdaje kratke komande. "
        "Primeri: laku noć, dobro jutro, upali svetlo, ugasi svetlo, lampa."
    )
    assert _echoes_prompt(prompt, prompt)
    assert _echoes_prompt(
        "Корисник паметне куће говори српским језиком и издаје кратке команде.",
        prompt,
    )
    assert _echoes_prompt("Korisnik pametne kuće govori srpskim jezikom", prompt)
    assert not _echoes_prompt("Pusti televizor.", prompt)
    assert not _echoes_prompt("Laku noć.", prompt)
    assert not _echoes_prompt("Korisnik pametne kuće govori srpskim jezikom", None)
