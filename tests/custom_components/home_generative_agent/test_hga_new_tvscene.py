# ruff: noqa: S101, ANN202
"""HGA NEW "gledam televizor": music off, lamps low, said from the real results."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from custom_components.home_generative_agent.hga_new.tvscene import (
    TvSceneAgent,
    asks_for_tv_scene,
)


class _Gateway:
    def __init__(self, *, ok: bool = True) -> None:
        self.calls: list[tuple[str, list[str], dict]] = []
        self._ok = ok

    async def async_execute(self, _agent, call):
        self.calls.append((call.service, list(call.entity_ids), dict(call.data)))
        return SimpleNamespace(
            ok=self._ok,
            detail="",
            outcome=SimpleNamespace(value="executed" if self._ok else "failed"),
        )


def _lights(hass) -> None:
    for eid in (
        "light.lampa1",
        "light.lampa2",
        "light.lampa_3",
        "light.svetlo_slika",
        "light.wiz_rgbw_tunable_fa41fc",
    ):
        hass.states.async_set(eid, "on")


def test_wants_only_watching_sentences() -> None:
    for text in (
        "gledam televizor",
        "Гледам телевизор.",
        "gledamo film",
        "gledam televiziju.",
    ):
        assert asks_for_tv_scene(text)
    for text in (
        "da li gledam televizor",
        "gledam Netflix",
        "pusti Netflix",
        "ugasi televizor",
    ):
        assert not asks_for_tv_scene(text)


async def test_it_stops_music_and_dims_the_lamps(hass) -> None:
    _lights(hass)
    gateway = _Gateway()

    async def stop():
        return True, "Zaustavljeno."

    class Engine:
        def __init__(self) -> None:
            self.marked = 0
            self.tv: bool | None = None

        def mark_command(self) -> None:
            self.marked += 1

        def set_tv_mode(self, *, on: bool) -> None:
            self.tv = on

    engine = Engine()
    reply = await TvSceneAgent(hass, gateway, stop, lambda: engine).run(
        "gledam televizor"
    )
    assert reply.ok
    assert reply.text == "Prijatno gledanje."
    assert engine.marked == 1
    assert engine.tv is True  # the kitchen engine keeps the low look
    assert gateway.calls[0] == (
        "turn_on",
        ["light.lampa1", "light.lampa2", "light.lampa_3"],
        {"brightness_pct": 15},
    )
    assert gateway.calls[1] == (
        "turn_on",
        ["light.wiz_rgbw_tunable_fa41fc"],
        {"brightness_pct": 10},  # brightness only, so the colour stays
    )
    assert gateway.calls[2][0:2] == ("turn_off", ["light.svetlo_slika"])


async def test_a_failure_is_said_not_hidden(hass) -> None:
    _lights(hass)

    async def stop():
        return None

    reply = await TvSceneAgent(hass, _Gateway(ok=False), stop).run("gledam televizor")
    assert not reply.ok
    assert reply.text.startswith("Nije prošlo")


async def test_pause_gives_back_the_lights_as_they_were(hass) -> None:
    _lights(hass)
    hass.states.async_set("light.lampa1", "on", {"brightness": 200})
    hass.states.async_set(
        "light.lampa_3",
        "on",
        {"brightness": 120, "color_mode": "color_temp", "color_temp_kelvin": 2700},
    )
    gateway = _Gateway()

    async def stop():
        return None

    class Engine:
        def __init__(self) -> None:
            self.tv: bool | None = None

        def mark_command(self) -> None:
            return None

        def set_tv_mode(self, *, on: bool) -> None:
            self.tv = on

    hass.states.async_set("media_player.tv", "on", {"device_class": "tv"})
    engine = Engine()
    agent = TvSceneAgent(hass, gateway, stop, lambda: engine)
    assert agent.wants("pauziraj film")  # also after a restart
    assert agent.wants("pusti film")  # the set is on: play, in the cinema look
    await agent.run("gledam televizor")
    hass.states.async_set("light.svetlo_slika", "off")  # the scene put it out
    hass.states.async_set("light.lampa1", "on", {"brightness": 38})
    assert agent.wants("pauza")
    assert not agent.wants("pauza muzike")
    gateway.calls.clear()
    reply = await agent.run("Пауза")
    assert reply.text == "Pauza."
    assert ("turn_on", ["light.lampa1"], {"brightness": 200}) in gateway.calls
    assert (
        "turn_on",
        ["light.lampa_3"],
        {"brightness": 120, "color_temp_kelvin": 2700},
    ) in gateway.calls
    assert ("turn_on", ["light.svetlo_slika"], {}) in gateway.calls
    assert ("turn_on", ["light.wiz_rgbw_tunable_fa41fc"], {}) in gateway.calls
    tv = ["media_player.tv"]
    assert ("media_pause", tv, {}) in gateway.calls  # the film stops too
    assert engine.tv is False
    assert agent.wants("pusti film")
    assert agent.wants("nastavi film")
    assert not agent.wants("pusti muziku")
    gateway.calls.clear()
    reply = await agent.run("pusti film")
    assert reply.text == "Prijatno gledanje."
    assert engine.tv is True
    assert ("media_play", tv, {}) in gateway.calls
    assert (
        "turn_on",
        ["light.lampa1", "light.lampa2", "light.lampa_3"],
        {"brightness_pct": 15},
    ) in gateway.calls


async def test_music_keeps_its_own_controls(hass) -> None:
    _lights(hass)
    hass.states.async_set("media_player.tv", "on", {"device_class": "tv"})
    states: set[str] = set()

    async def stop():
        return None

    agent = TvSceneAgent(hass, _Gateway(), stop, None, lambda: states)
    await agent.run("gledam televizor")
    assert agent.wants("pauza")  # nothing plays: the film's pause
    assert agent.wants("play")
    states.add("playing")
    assert not agent.wants("pauza")  # music plays (the set is muted): its pause
    assert not agent.wants("play")
    assert agent.wants("pusti film")  # a film word is never the music
    states.clear()
    states.add("paused")
    assert not agent.wants("play")  # a paused song waits for its "play"
    assert agent.wants("nastavi film")
    assert agent.wants("pauza")


async def test_pause_without_a_memory_uses_the_usual_evening(hass) -> None:
    _lights(hass)
    hass.states.async_set("light.svetlo_slika", "off")
    hass.states.async_set("media_player.tv", "on", {"device_class": "tv"})
    gateway = _Gateway()

    async def stop():
        return None

    agent = TvSceneAgent(hass, gateway, stop)  # as after a restart
    reply = await agent.run("pauziraj film")
    assert reply.text == "Pauza."
    assert (
        "turn_on",
        ["light.lampa1", "light.lampa2", "light.lampa_3"],
        {"brightness_pct": 100},
    ) in gateway.calls
    assert ("turn_on", ["light.svetlo_slika"], {}) in gateway.calls
    assert (
        "turn_on",
        ["light.wiz_rgbw_tunable_fa41fc"],
        {"brightness_pct": 30, "color_temp_kelvin": 3200},
    ) in gateway.calls


async def test_pusti_televizor_over_music_moves_the_sound_only(hass) -> None:
    """While music plays, "pusti televizor" is the music agent's (pause), no scene."""
    _lights(hass)
    hass.states.async_set("media_player.tv", "on", {"device_class": "tv"})
    state = {"music": {"playing"}}

    async def stop():
        return None

    agent = TvSceneAgent(hass, _Gateway(), stop, music_states=lambda: state["music"])
    assert not agent.wants("pusti televizor")
    assert not agent.wants("pusti ton na tv")
    assert agent.wants("pusti film")  # a film word still starts the scene
    state["music"] = set()
    assert agent.wants("pusti televizor")  # no music: the film goes on


async def test_the_scene_gives_the_television_its_sound(hass: Any) -> None:
    """A set muted before the film is unmuted by the scene, and says so."""
    calls: list[int] = []

    async def stop() -> tuple[bool, str] | None:
        return None

    async def sound() -> float | None:
        calls.append(1)
        return 0.15

    reply = await TvSceneAgent(hass, _Gateway(), stop, tv_sound=sound).run(
        "gledam televizor"
    )
    assert calls == [1]
    assert "ton na televizoru (15 posto)" in reply.data["said"]


async def test_the_scene_admits_a_television_that_stays_silent(
    hass: Any,
) -> None:
    """No sound back means the answer says so, not 'prijatno gledanje' alone."""

    async def stop() -> tuple[bool, str] | None:
        return None

    async def sound() -> float | None:
        return None

    reply = await TvSceneAgent(hass, _Gateway(), stop, tv_sound=sound).run(
        "gledam televizor"
    )
    assert "televizor nije dobio ton" in reply.data["failed"]


async def test_ending_the_scene_gives_the_lights_back(hass: Any) -> None:
    _lights(hass)
    hass.states.async_set("light.lampa1", "on", {"brightness": 128})
    gateway = _Gateway()

    async def stop():
        return None

    agent = TvSceneAgent(hass, gateway, stop)
    assert not agent.wants("iskljuci scenu")  # no TV scene on: not ours
    await agent.run("gledam televizor")
    hass.states.async_set("light.lampa1", "on", {"brightness": 38})
    for text in ("iskljuci sceny", "Iskjordi scenu.", "vrati scenu"):
        assert agent.wants(text), text
    gateway.calls.clear()
    reply = await agent.run("iskljuci scenu")
    assert reply.text == "Vratio sam svetla."
    assert ("turn_on", ["light.lampa1"], {"brightness": 128}) in gateway.calls
