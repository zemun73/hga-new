# ruff: noqa: ANN202, PLC0415
"""HGA NEW television: state, a Da/Ne proposal to switch it off, nothing else."""

from __future__ import annotations

from types import SimpleNamespace

from custom_components.home_generative_agent.hga_new.confirm import Confirmations
from custom_components.home_generative_agent.hga_new.tv import (
    TV_ON_SCRIPT,
    TvAgent,
    find_tv,
    tv_line,
)

TV = "media_player.samsung_tv"


def _states(hass, tv_state="on") -> None:
    hass.states.async_set(
        TV,
        tv_state,
        {"device_class": "tv", "friendly_name": "Samsung TV", "source": "HDMI"},
    )
    hass.states.async_set(
        "media_player.samsung_tv_2",
        "unavailable",
        {"device_class": "tv", "friendly_name": "Samsung TV"},
    )
    hass.states.async_set("media_player.echo", "playing", {"device_class": "speaker"})


async def test_it_finds_the_working_tv_and_ignores_speakers(hass) -> None:
    _states(hass)
    assert find_tv(hass).entity_id == TV
    assert tv_line(hass) == "Televizor je uključen."
    hass.states.async_set(TV, "off", {"device_class": "tv"})
    assert tv_line(hass) is None


async def test_wants_only_television_sentences(hass) -> None:
    a = TvAgent(hass)
    assert a.wants("Da li je televizor upaljen?")
    assert a.wants("ugasi tv")
    assert a.wants("upali televizor")
    assert not a.wants("pusti muziku")
    assert not a.wants("televizija")  # a word that only looks similar


async def test_state_answers_never_act(hass) -> None:
    _states(hass)
    reply = await TvAgent(hass).run("da li je televizor upaljen")
    assert "uključen, izvor HDMI" in reply.text
    assert "proposal" not in reply.data
    hass.states.async_set(
        TV, "off", {"device_class": "tv", "friendly_name": "Samsung TV"}
    )
    assert "ugašen" in (await TvAgent(hass).run("kako je televizor")).text


async def test_switching_off_is_a_proposal_for_the_tv_only(hass) -> None:
    _states(hass)
    reply = await TvAgent(hass).run("ugasi televizor")
    p = reply.data["proposal"]
    assert (p["domain"], p["service"], p["entity_ids"]) == (
        "media_player",
        "turn_off",
        [TV],
    )
    assert reply.asked
    hass.states.async_set(TV, "off", {"device_class": "tv"})
    again = await TvAgent(hass).run("ugasi televizor")
    assert "već ugašen" in again.text
    assert "proposal" not in again.data


async def test_switching_on_runs_only_the_wake_script(hass) -> None:
    hass.states.async_set(TV, "off", {"device_class": "tv"})
    hass.states.async_set(TV_ON_SCRIPT, "off")
    for said in ("upali televizor", "Uključi TV, molim te", "Kupane televizor."):
        gw = _Gw()
        agent = TvAgent(hass, gw)
        assert agent.wants(said)
        reply = await agent.run(said)
        assert reply.ok
        assert [(c.tool_id, c.entity_ids) for c in gw.calls] == [
            ("script.turn_on", [TV_ON_SCRIPT])
        ]


async def test_switching_on_when_it_is_on_or_has_no_script(hass) -> None:
    gw = _Gw()
    hass.states.async_set(TV, "off", {"device_class": "tv"})
    assert not (await TvAgent(hass, gw).run("upali televizor")).ok
    _states(hass)
    assert "već uključen" in (await TvAgent(hass, gw).run("upali televizor")).text
    assert not TvAgent(hass, gw).wants("Kupane televizor")  # already on: no guess
    assert gw.calls == []


async def test_other_sentences_do_not_switch_it_on(hass) -> None:
    hass.states.async_set(TV, "off", {"device_class": "tv"})
    a = TvAgent(hass, _Gw())
    for said in (
        "upali lampu ispod televizora",
        "upali televizor u 8",
        "upali svetlo kad gledam tv",
        "stari televizor",
        "veliki televizor",
        "ugazi televizor",
    ):
        assert not a.wants(said), said


class _Gw:
    def __init__(self) -> None:
        self.calls = []

    async def async_execute(self, _ident, call):
        self.calls.append(call)
        return SimpleNamespace(
            ok=True, outcome=SimpleNamespace(value="verified"), detail=""
        )


def _rt():
    return SimpleNamespace(
        gateway=_Gw(),
        audit=SimpleNamespace(record=lambda *_a, **_k: None),
        memory=None,
    )


def _prop(entity):
    return {
        "agent": "tv",
        "domain": "media_player",
        "service": "turn_off",
        "entity_ids": [entity],
        "data": {},
        "summary": "Ugasiti televizor",
    }


async def test_a_yes_switches_the_tv_off_through_the_gateway(hass) -> None:
    _states(hass)
    rt = _rt()
    c = Confirmations(rt, hass=hass)
    c.add(_prop(TV))
    assert "Gotovo" in await c.decide("yes")
    assert rt.gateway.calls[0].entity_ids == [TV]


async def test_a_yes_will_not_touch_a_speaker_or_other_services(hass) -> None:
    _states(hass)
    rt = _rt()
    c = Confirmations(rt, hass=hass)
    c.add(_prop("media_player.echo"))
    assert "ne smem" in await c.decide("yes")
    other = _prop(TV)
    other["service"] = "volume_set"
    c.add(other)
    assert "ne smem" in await c.decide("yes")
    blind = Confirmations(rt)  # no hass: cannot verify, so it refuses
    blind.add(_prop(TV))
    assert "ne smem" in await blind.decide("yes")
    assert rt.gateway.calls == []


async def test_the_house_summary_mentions_a_tv_that_is_on(hass) -> None:
    from custom_components.home_generative_agent.hga_new.overview import OverviewAgent

    _states(hass)
    agent = OverviewAgent(
        hass,
        lambda: None,
        lambda: None,
        lambda: {"tv": tv_line(hass)},
    )
    assert "Televizor je uključen." in (await agent.run("kako je kuca")).text


async def test_the_only_view_of_the_set_is_the_set(hass) -> None:
    smart = "media_player.samsung_tv_smart"
    hass.states.async_set(smart, "on", {"device_class": "tv"})
    assert find_tv(hass).entity_id == smart
    hass.states.async_set(TV, "unavailable", {"device_class": "tv"})
    assert find_tv(hass).entity_id == smart
    hass.states.async_set(TV, "off", {"device_class": "tv"})
    assert find_tv(hass).entity_id == TV
