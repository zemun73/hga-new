"""A proposal waits for da/ne; only da runs it, through the Gateway."""

# ruff: noqa: S101, PLC0415
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from custom_components.home_generative_agent.hga_new.confirm import (
    TTL_S,
    Confirmations,
)
from custom_components.home_generative_agent.hga_new.situation import (
    HUMIDIFIER,
    PURIFIER,
    SituationAgent,
)


class Clock:
    """A clock the test moves."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def runtime(*, ok: bool = True) -> Any:
    calls: list[Any] = []
    records: list[str] = []

    async def execute(identity: Any, call: Any) -> Any:
        calls.append((identity, call))
        return SimpleNamespace(
            ok=ok,
            outcome=SimpleNamespace(value="done" if ok else "refused"),
            detail="x",
        )

    return SimpleNamespace(
        gateway=SimpleNamespace(async_execute=execute),
        audit=SimpleNamespace(record=lambda kind, **_kw: records.append(kind)),
        calls=calls,
        records=records,
    )


PROPOSAL = {
    "agent": "situation",
    "domain": "light",
    "service": "turn_off",
    "entity_ids": ["light.a"],
    "data": {},
    "summary": "lampa je ugašena",
}


async def test_yes_runs_the_step_through_the_gateway_once() -> None:
    rt = runtime()
    conf = Confirmations(rt, Clock())
    conf.add(dict(PROPOSAL))
    assert conf.answer_of("Da") == "yes"
    assert "Gotovo" in await conf.decide("yes")
    assert len(rt.calls) == 1
    assert rt.calls[0][0].agent_id == "situation"
    assert conf.answer_of("da") is None  # used once
    assert rt.records == ["confirm_proposed", "confirm_yes"]


async def test_no_drops_it_and_runs_nothing() -> None:
    rt = runtime()
    conf = Confirmations(rt, Clock())
    conf.add(dict(PROPOSAL))
    assert conf.answer_of("ne") == "no"
    assert "ne diram" in await conf.decide("no")
    assert rt.calls == []


async def test_a_yes_with_nothing_waiting_is_not_an_answer() -> None:
    conf = Confirmations(runtime(), Clock())
    assert conf.answer_of("da") is None


async def test_a_stale_proposal_expires() -> None:
    clock = Clock()
    rt = runtime()
    conf = Confirmations(rt, clock)
    conf.add(dict(PROPOSAL))
    clock.now = TTL_S + 1
    assert conf.answer_of("da") is None
    assert conf.decided["expired"] == 1
    assert rt.calls == []


async def test_a_refusal_by_the_gateway_is_reported() -> None:
    conf = Confirmations(runtime(ok=False), Clock())
    conf.add(dict(PROPOSAL))
    assert "Nije uspelo" in await conf.decide("yes")


async def test_other_sentences_do_not_answer() -> None:
    conf = Confirmations(runtime(), Clock())
    conf.add(dict(PROPOSAL))
    assert conf.answer_of("kolika je temperatura") is None
    assert conf.waiting()


def agent(env: Any, lights: Any = None, on: tuple[str, ...] = ()) -> SituationAgent:
    states = [SimpleNamespace(state="on", attributes={}, entity_id=n) for n in on]
    hass = SimpleNamespace(
        states=SimpleNamespace(
            async_all=lambda _d: states,
            get=lambda e: (
                SimpleNamespace(state="off") if e in {PURIFIER, HUMIDIFIER} else None
            ),
        )
    )
    return SituationAgent(hass, lambda: env, lambda: lights)  # type: ignore[arg-type]


def room(**kw: Any) -> SimpleNamespace:
    base = {"temperature": 21.0, "humidity": 45.0, "pm25": 10.0, "away": False}
    base.update(kw)
    return SimpleNamespace(**base)


async def test_bad_air_proposes_the_purifier() -> None:
    reply = await agent(room(pm25=60.0)).run("smrdi")
    p = reply.data["proposal"]
    assert (p["domain"], p["entity_ids"]) == ("fan", [PURIFIER])


async def test_away_gives_no_proposal() -> None:
    reply = await agent(room(pm25=60.0, away=True)).run("smrdi")
    assert "proposal" not in reply.data


async def test_dry_air_proposes_the_humidifier() -> None:
    reply = await agent(room(humidity=30.0)).run("suvo mi je")
    assert reply.data["proposal"]["entity_ids"] == [HUMIDIFIER]


async def test_dark_proposes_the_first_lamp_and_bright_all_lit() -> None:
    d = SimpleNamespace(
        lux=2.0,
        lamps=[
            {"entity": "light.a", "state": "off"},
            {"entity": "light.b", "state": "off"},
        ],
    )
    dark = await agent(room(), d).run("mrak je")
    assert dark.data["proposal"]["entity_ids"] == ["light.a"]
    b = SimpleNamespace(lux=90.0, lamps=[{"entity": "light.a", "state": "on"}])
    bright = await agent(room(), b).run("blešti mi")
    assert bright.data["proposal"]["service"] == "turn_off"


async def test_left_on_proposes_turning_them_off_and_cold_proposes_nothing() -> None:
    left = await agent(room(), on=("light.x",)).run("jesam li ostavio nešto upaljeno")
    assert left.data["proposal"]["entity_ids"] == ["light.x"]
    cold = await agent(room(temperature=20.0)).run("hladno mi je")
    assert "proposal" not in cold.data


async def test_a_changed_proposal_is_not_executed() -> None:
    from custom_components.home_generative_agent.hga_new.confirm import digest_of

    rt = SimpleNamespace(
        audit=SimpleNamespace(record=lambda *_a, **_k: None),
        memory=None,
    )
    c = Confirmations(rt)
    prop = {
        "agent": "x",
        "domain": "light",
        "service": "turn_on",
        "entity_ids": ["light.a"],
        "data": {},
        "summary": "s",
    }
    c.add(prop)
    assert c._pending["digest"] == digest_of(prop)
    c._pending["entity_ids"] = ["light.b"]
    assert "promenio" in await c.decide("yes")
