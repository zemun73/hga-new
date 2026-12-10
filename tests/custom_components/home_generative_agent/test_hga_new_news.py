"""The news agent writes Latin letters, joins the same story and puts it first."""

# ruff: noqa: S101, RUF001, D101
from __future__ import annotations

from typing import Any

from custom_components.home_generative_agent.hga_new.news import (
    NewsAgent,
    NewsError,
    is_news_question,
    rank,
    to_latin,
)


def entry(title: str, when: str, link: str = "") -> dict[str, Any]:
    return {"title": title, "published": when, "link": link}


def test_cyrillic_becomes_latin_and_keeps_capitals() -> None:
    assert to_latin("Ајзенкот изабран за премијера") == "Ajzenkot izabran za premijera"
    assert to_latin("Џон, Њујорк, љубав") == "Džon, Njujork, ljubav"


def test_a_story_both_portals_report_comes_first_even_if_older() -> None:
    got = {
        "RTS": [
            entry(
                "Нови пожар у Нишу код Палилулске рампе", "2026-12-10T21:00:00+00:00"
            ),
            entry(
                "Ајзенкот изабран за новог премијера Израела",
                "2026-12-10T19:00:00+00:00",
            ),
        ],
        "N1": [
            entry(
                "Izrael dobio novog premijera Ajzenkota", "2026-12-10T18:00:00+00:00"
            ),
            entry("Film Džordža Klunija stiže na ekrane", "2026-12-10T22:00:00+00:00"),
        ],
    }
    stories = rank(got)
    assert stories[0].sources == ["RTS", "N1"]
    assert "premijera" in stories[0].title.lower()
    assert len(stories) == 3  # the two Israel headlines are one story


def test_questions_about_the_news_are_understood() -> None:
    for text in ("pročitaj vesti", "Šta ima novo u vestima?", "daj mi novosti", "news"):
        assert is_news_question(text), text
    assert not is_news_question("upali svetlo u hodniku")
    assert not is_news_question("vestibul")


class FakeAdapter:
    def __init__(self, data: dict[str, Any], missing: tuple[str, ...] = ()) -> None:
        self.data = data
        self.missing = missing

    def exists(self, entity_id: str) -> bool:
        return entity_id not in self.missing

    async def entries(self, entity_id: str, limit: int) -> list[dict[str, Any]]:
        got = self.data[entity_id]
        if isinstance(got, Exception):
            raise got
        return got[:limit]


async def test_the_agent_answers_with_numbered_headlines() -> None:
    adapter = FakeAdapter(
        {
            "a": [entry("Први наслов вести", "2026-12-10T10:00:00+00:00")],
            "b": [entry("Drugi naslov", "2026-12-10T11:00:00+00:00")],
        }
    )
    agent = NewsAgent(adapter, {"RTS": "a", "N1": "b"})  # type: ignore[arg-type]
    reply = await agent.headlines()
    assert reply.ok
    assert reply.text.startswith("Vesti: 1. ")
    assert "Prvi naslov vesti (RTS)" in reply.text
    assert reply.data["stories"][0]["sources"]


async def test_a_portal_that_fails_is_named_and_the_other_still_answers() -> None:
    adapter = FakeAdapter(
        {"a": NewsError("down"), "b": [entry("Naslov", "2026-12-10T11:00:00+00:00")]}
    )
    agent = NewsAgent(adapter, {"RTS": "a", "N1": "b"})  # type: ignore[arg-type]
    reply = await agent.headlines()
    assert reply.ok
    assert "nije odgovorio: RTS" in reply.text


async def test_no_feeds_or_all_failing_is_said_plainly() -> None:
    agent = NewsAgent(FakeAdapter({}, missing=("a",)), {"RTS": "a"})  # type: ignore[arg-type]
    assert (await agent.headlines()).ok is False
    failing = NewsAgent(FakeAdapter({"a": NewsError("x")}), {"RTS": "a"})  # type: ignore[arg-type]
    reply = await failing.headlines()
    assert reply.ok is False
    assert "RTS" in reply.text
