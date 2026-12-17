# ruff: noqa: S101, ANN202
"""HGA NEW spoken "pusti Netflix": starts the app over the set's local door."""

from __future__ import annotations

from types import SimpleNamespace

from custom_components.home_generative_agent.hga_new import tvapp
from custom_components.home_generative_agent.hga_new.tvapp import TvAppAgent

TV = "media_player.samsung_tv"


def _hass(hass, tv_state="on"):
    hass.states.async_set(TV, tv_state, {"device_class": "tv"})
    return hass


def test_wants_only_a_known_app_with_a_verb(hass) -> None:
    agent = TvAppAgent(hass)
    for text in (
        "Pusti Netflix",
        "pusti neflix na televizoru",
        "otvori jutjub",
        "Пусти Нетфликс.",
    ):
        assert agent.wants(text)
    for text in (
        "pusti muziku",
        "Netflix je skup",
        "ugasi televizor",
        "pusti pesmu sa youtube",
    ):
        assert not agent.wants(text)


async def test_it_starts_the_app_on_the_sets_address(hass, monkeypatch) -> None:
    _hass(hass)
    calls = []

    async def fake(_session, host, app_id):
        calls.append((host, app_id))
        return {"status": 200}

    monkeypatch.setattr(tvapp, "launch", fake)
    monkeypatch.setattr(tvapp, "tv_host", lambda _h: "192.168.1.50")
    reply = await TvAppAgent(hass).run("pusti Netflix")
    assert reply.text == "Pokrećem Netflix na televizoru."
    assert calls == [("192.168.1.50", "3201907018807")]


async def test_a_switched_off_set_is_not_asked(hass, monkeypatch) -> None:
    _hass(hass, "off")
    monkeypatch.setattr(
        tvapp, "launch", lambda *_a: (_ for _ in ()).throw(AssertionError)
    )
    reply = await TvAppAgent(hass).run("pusti Netflix")
    assert not reply.ok
    assert "ugašen" in reply.text


async def test_a_refusal_by_the_set_is_said_plainly(hass, monkeypatch) -> None:
    _hass(hass)

    async def fake(*_a: object):
        return SimpleNamespace(get=lambda _k: None)

    monkeypatch.setattr(tvapp, "launch", fake)
    monkeypatch.setattr(tvapp, "tv_host", lambda _h: "192.168.1.50")
    reply = await TvAppAgent(hass).run("pusti Netflix")
    assert not reply.ok
    assert "nije prihvatio" in reply.text
