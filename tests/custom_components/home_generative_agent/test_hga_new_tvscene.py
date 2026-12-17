# ruff: noqa: S101, ANN202
"""HGA NEW "gledam televizor": music off, lamps low, said from the real results."""

from __future__ import annotations

from types import SimpleNamespace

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
            ok=self._ok, detail="", outcome=SimpleNamespace(value="failed")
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
