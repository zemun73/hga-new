"""
The agents a spoken or written sentence can reach, and the order they are asked.

Each is registered with the orchestrator under a name, a permission level and a
priority. Whatever one of them does to the house goes through the Tool Gateway.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from .arrival import ArrivalAgent
from .catalog import CatalogCommandAgent, EntityCatalog
from .grounding import Grounding
from .ha_adapter import HomeAssistantAdapter
from .habits import learned_habits
from .intent import IntentGuess
from .lightcmd import LightCommandAgent
from .mcp_manager import McpManager
from .moods import MoodAgent
from .news import NewsAdapter, NewsAgent, is_news_question
from .night import is_goodnight, too_early
from .orchestrator import (
    AgentOrchestrator,
    AgentSpec,
    BrainReply,
    is_air_question,
    is_light_question,
)
from .overview import OverviewAgent
from .situation import SituationAgent
from .smalltalk import SmallTalkAgent
from .speech_sr import air_sentence, asks_why_air, why_air_sentence
from .spots import SpotsAgent
from .tv import TV_ON_SCRIPT, TvAgent, tv_line
from .tvapp import TvAppAgent
from .tvscene import TvSceneAgent
from .types import PermissionLevel
from .warmth import Warmth, is_cold
from .weather_voice import WeatherVoice
from .why import WhyAgent

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from .runtime import HgaNewRuntime


def _overview_extras(runtime: HgaNewRuntime, hass: HomeAssistant) -> dict[str, Any]:
    """Return the readings the house summary adds to the engines' answers."""
    ins, watch = runtime.insight, runtime.watch
    return {
        "distance_km": ins.distance_km if ins else None,
        "faults": sorted(watch.status().get("reported_down", {}).values())
        if watch
        else [],
        "energy": ins.energy_lines() if ins else [],
        "tv": tv_line(hass),
    }


def _register_night_rule(orch: AgentOrchestrator, runtime: HgaNewRuntime) -> None:
    """Register the agent that turns a spoken "keep it on" sentence into a rule."""

    async def run(text: str) -> BrainReply:
        if runtime.night is None:
            return BrainReply(handled=True, text="Noćni režim nije pokrenut.", ok=False)
        ok, say = runtime.night.handle_rule(text)
        return BrainReply(handled=True, text=say, ok=ok)

    def wants(text: str) -> bool:
        return runtime.night is not None and runtime.night.wants_rule(text)

    orch.register(
        AgentSpec(
            "night-rule",
            PermissionLevel.CONTROLLED_EXECUTION,
            "Spoken rule: 'ne gasi lampu 1 kad kažem laku noć' (kept in memory).",
            wants,
            run,
            priority=4,
        )
    )


def _music_and_night(
    hass: HomeAssistant, runtime: HgaNewRuntime, orch: AgentOrchestrator
) -> None:
    """Music, warmth and goodnight."""
    music = runtime.music
    if music is not None:

        async def run_music(text: str) -> BrainReply:
            reply = await music.handle(text)
            runtime.notify()
            return BrainReply(
                handled=True,
                text=reply.text,
                ok=reply.ok,
                asked=reply.asked,
                data={"action": reply.action, **reply.data},
            )

        orch.register(
            AgentSpec(
                "music",
                PermissionLevel.CONTROLLED_EXECUTION,
                "Music Assistant: search, play, queue, players, taste.",
                music.wants,
                run_music,
                priority=10,
            )
        )

    async def run_night(_: str) -> BrainReply:
        if runtime.night is None:
            return BrainReply(handled=True, text="Noćni režim nije pokrenut.", ok=False)
        if too_early(dt_util.now()):
            runtime.audit.record("night_ignored", heard=runtime.night.said)
            return BrainReply(
                handled=True,
                text="Još je rano za laku noć, to važi tek posle 22 časa.",
                ok=False,
            )
        ok, text, res = await runtime.night.start()
        return BrainReply(handled=True, text=text, ok=ok, data=res.as_dict())

    _register_night_rule(orch, runtime)
    orch.register(
        AgentSpec(
            "warmth",
            PermissionLevel.CONTROLLED_EXECUTION,
            "'Hladno mi je', 'zima je': the AC starts heating at once.",
            is_cold,
            Warmth(hass, runtime.gateway).run,
            priority=6,
        )
    )

    def wants_goodnight(text: str) -> bool:
        if runtime.night is not None:
            runtime.night.hear(text)
        return is_goodnight(text)

    orch.register(
        AgentSpec(
            "night",
            PermissionLevel.CONTROLLED_EXECUTION,
            "Laku noć: lights off, bedside lamp on, kitchen night mode until 07:00.",
            wants_goodnight,
            run_night,
            priority=5,
        )
    )


def _air_and_news(
    hass: HomeAssistant, runtime: HgaNewRuntime, orch: AgentOrchestrator
) -> None:
    """Register the air, the weather and the news."""

    async def run_air(text: str) -> BrainReply:
        env = runtime.environment
        last = env.last if env else None
        if last is None:
            return BrainReply(
                handled=True, text="Još nemam očitavanje vazduha.", ok=False
            )
        return BrainReply(
            handled=True, text=air_sentence(last, text), data=last.as_dict()
        )

    orch.register(
        AgentSpec(
            "environment",
            PermissionLevel.READ_ONLY,
            "Air, temperature, humidity: answers from the environment engine.",
            lambda t: runtime.environment is not None and is_air_question(t),
            run_air,
            priority=20,
        )
    )

    async def run_why_air(_: str) -> BrainReply:
        env, model = runtime.environment, runtime.house_model
        last = env.last if env else None
        if env is None or last is None:
            return BrainReply(handled=False)
        ago = env.smoke_minutes_ago()
        spikes = model.spikes if model else None
        return BrainReply(handled=True, text=why_air_sentence(last, ago, spikes))

    orch.register(
        AgentSpec(
            "air_why",
            PermissionLevel.READ_ONLY,
            "Why the air is bad: readings now and what the history showed.",
            lambda t: runtime.environment is not None and asks_why_air(t),
            run_why_air,
            priority=18,
        )
    )

    weather = WeatherVoice(hass)
    orch.register(
        AgentSpec(
            "weather",
            PermissionLevel.READ_ONLY,
            "The forecast from Home Assistant, said at once.",
            weather.wants,
            weather.run,
            priority=19,
        )
    )

    news = NewsAgent(NewsAdapter(hass))
    runtime.news = news

    async def run_news(_: str) -> BrainReply:
        reply = await news.headlines()
        return BrainReply(handled=True, text=reply.text, ok=reply.ok, data=reply.data)

    orch.register(
        AgentSpec(
            "news",
            PermissionLevel.READ_ONLY,
            "News: the newest headlines of the portals, stories both report first.",
            lambda t: bool(news.available()) and is_news_question(t),
            run_news,
            priority=40,
        )
    )


def _lights(
    hass: HomeAssistant, runtime: HgaNewRuntime, orch: AgentOrchestrator
) -> None:
    """Lamps, named lights, spoken commands and moods."""

    async def run_lights(_: str) -> BrainReply:
        d = runtime.lights.last if runtime.lights else None
        if d is None:
            return BrainReply(
                handled=True, text="Još nemam očitavanje svetla.", ok=False
            )
        names = {"on": "upaljena", "off": "ugašena"}
        lamps = ", ".join(
            f"{x['entity'].split('.', 1)[-1]} {names.get(x['state'], x['state'])}"
            for x in d.lamps
        )
        lux = f"{d.lux:g} lx" if d.lux is not None else "osvetljenost nepoznata"
        why = f" Razlog: {d.reasons[0]}." if d.reasons else ""
        text = f"{d.area}: {lux}. Lampe: {lamps or 'nema podataka'}.{why}"
        return BrainReply(handled=True, text=text, data=d.as_dict())

    orch.register(
        AgentSpec(
            "lights",
            PermissionLevel.READ_ONLY,
            "Lights: what the lamps do and why (answers only, never commands).",
            lambda t: runtime.lights is not None and is_light_question(t),
            run_lights,
            priority=30,
        )
    )

    def _spot(name: str) -> Any:
        engine = {
            "picture": runtime.picture_light,
            "hallway": runtime.hallway,
            "kitchen": runtime.kitchen,
        }.get(name)
        return engine.last if engine else None

    light_cmd = LightCommandAgent(hass, runtime.gateway)
    orch.register(
        AgentSpec(
            "light_command",
            PermissionLevel.CONTROLLED_EXECUTION,
            "Spoken light commands (kitchen, work light, lamps, picture light) done "
            "at once through the Tool Gateway, without a model.",
            light_cmd.wants,
            light_cmd.run,
            priority=22,
        )
    )

    ha = runtime.ha
    assert ha is not None  # noqa: S101 - set at the start of start_orchestrator
    runtime.catalog = EntityCatalog(hass, ha.areas)
    catalog_cmd = CatalogCommandAgent(hass, runtime.gateway, runtime.catalog)
    orch.register(
        AgentSpec(
            "catalog_command",
            PermissionLevel.CONTROLLED_EXECUTION,
            "Spoken commands for any light, switch, fan, climate, humidifier or "
            "player by room and name, read from Home Assistant, through the gateway.",
            catalog_cmd.wants,
            catalog_cmd.run,
            priority=23,
        )
    )

    async def mood_music(text: str) -> tuple[bool, str] | None:
        agent_ = runtime.music
        if agent_ is None:
            return None
        reply = await agent_.handle(text)
        runtime.notify()
        return bool(reply.ok), reply.text

    moods = MoodAgent(
        hass,
        runtime.gateway,
        runtime.catalog,
        mood_music,
        lambda: runtime.kitchen,
        router=runtime.router,
        habits=lambda: learned_habits(runtime.memory),
    )
    orch.register(
        AgentSpec(
            "moods",
            PermissionLevel.CONTROLLED_EXECUTION,
            "Moods (božićna atmosfera, romantika, žurka, opuštanje): dresses the house "
            "by itself from the catalog (colours, soft white, music), gives it back "
            "on 'kraj'.",
            moods.wants,
            moods.run,
            priority=7,
        )
    )

    spots = SpotsAgent(_spot)
    orch.register(
        AgentSpec(
            "spots",
            PermissionLevel.READ_ONLY,
            "Named lights: picture light, hallway, kitchen (answers only).",
            spots.wants,
            spots.run,
            priority=28,
        )
    )


def _talk(hass: HomeAssistant, runtime: HgaNewRuntime, orch: AgentOrchestrator) -> None:
    """Register the house summary, "why" and small talk."""
    overview = OverviewAgent(
        hass,
        lambda: runtime.environment.last if runtime.environment else None,
        lambda: runtime.lights.last if runtime.lights else None,
        lambda: _overview_extras(runtime, hass),
    )
    orch.register(
        AgentSpec(
            "overview",
            PermissionLevel.READ_ONLY,
            "House summary: 'kako je kuća' (air, lights, away, distance, faults).",
            overview.wants,
            overview.run,
            priority=25,
        )
    )
    why = WhyAgent(hass, runtime.audit)
    orch.register(
        AgentSpec(
            "why",
            PermissionLevel.READ_ONLY,
            "Who switched a device and why, from the audit log (answers only).",
            why.wants,
            why.run,
            priority=4,  # a question about a command must never become the command
        )
    )
    small_talk = SmallTalkAgent()
    orch.register(
        AgentSpec(
            "smalltalk",
            PermissionLevel.READ_ONLY,
            "Greetings and the time of day, from the clock, without a model.",
            small_talk.wants,
            small_talk.run,
            priority=3,
        )
    )


def _television(
    hass: HomeAssistant, runtime: HgaNewRuntime, orch: AgentOrchestrator
) -> None:
    """Register the television and its evening scene."""
    tv_agent = TvAgent(hass, runtime.gateway)
    runtime.gateway.allow_step("tv", "script.turn_on", TV_ON_SCRIPT)
    orch.register(
        AgentSpec(
            "tv",
            PermissionLevel.CONTROLLED_EXECUTION,
            "Television: state; switches it on; proposes switching it off (Da/Ne).",
            tv_agent.wants,
            tv_agent.run,
            priority=24,
        )
    )
    tv_app = TvAppAgent(hass)
    orch.register(
        AgentSpec(
            "tv_app",
            PermissionLevel.CONTROLLED_EXECUTION,
            "Starts an app on the television (Netflix, YouTube) over the set's "
            "own local door; the set is only asked to open the app.",
            tv_app.wants,
            tv_app.run,
            priority=9,  # before music (10), which also answers to "pusti"
        )
    )

    async def stop_music_for_tv() -> tuple[bool, str] | None:
        adapter_ = runtime.music_adapter
        agent_ = runtime.music
        if adapter_ is None or agent_ is None:
            return None
        if not any(p.playing for p in adapter_.players()):
            return None
        reply = await agent_.handle("zaustavi muziku")
        runtime.notify()
        return bool(reply.ok), reply.text

    def music_states() -> set[str]:
        adapter_ = runtime.music_adapter
        return set() if adapter_ is None else {p.state for p in adapter_.players()}

    async def tv_sound() -> float | None:
        muter_ = getattr(runtime.music, "tv_muter", None)
        return None if muter_ is None else await muter_.async_tv_sound()

    tv_scene = TvSceneAgent(
        hass,
        runtime.gateway,
        stop_music_for_tv,
        lambda: runtime.kitchen,
        music_states,
        tv_sound,
    )
    orch.register(
        AgentSpec(
            "tv_scene",
            PermissionLevel.CONTROLLED_EXECUTION,
            "'Gledam televizor': stops the music, living-room lamps low, picture "
            "and main light off, through the Tool Gateway, without a model.",
            tv_scene.wants,
            tv_scene.run,
            priority=8,
        )
    )


def _guesses(
    hass: HomeAssistant, runtime: HgaNewRuntime, orch: AgentOrchestrator
) -> None:
    """Arrival, the sentence guesser and situations."""
    situation = SituationAgent(
        hass,
        lambda: runtime.environment.last if runtime.environment else None,
        lambda: runtime.lights.last if runtime.lights else None,
        Grounding(runtime.memory),
    )
    arrival = ArrivalAgent(lambda: runtime.insight)
    orch.register(
        AgentSpec(
            "arrival",
            PermissionLevel.READ_ONLY,
            "Arms 'away off when I come within 10 km' for today only.",
            arrival.wants,
            arrival.run,
            priority=22,
        )
    )
    guess = IntentGuess()
    orch.register(
        AgentSpec(
            "intent",
            PermissionLevel.READ_ONLY,
            "Guesses a close sentence and asks da/ne before answering it.",
            guess.wants,
            guess.run,
            priority=90,
        )
    )
    orch.register(
        AgentSpec(
            "situation",
            PermissionLevel.READ_ONLY,
            "Situations: 'hladno mi je', 'mrak je' become a checked conclusion "
            "and a proposed step (answers only, never acts).",
            situation.wants,
            situation.run,
            priority=35,
        )
    )


def start_orchestrator(hass: HomeAssistant, runtime: HgaNewRuntime) -> None:
    """Register the agents with the orchestrator and build the adapters."""
    runtime.ha = HomeAssistantAdapter(hass)
    runtime.mcp = McpManager(hass, runtime.gateway, runtime.audit)
    orch = AgentOrchestrator(runtime.audit, runtime.working)
    runtime.orchestrator = orch
    heard_store: Store = Store(hass, 1, "home_generative_agent.hga_new_heard")
    orch.heard._on_change = lambda: heard_store.async_delay_save(  # noqa: SLF001
        orch.heard.dump, 1
    )

    async def _load_heard() -> None:
        orch.heard.load(await heard_store.async_load())

    hass.async_create_task(_load_heard())
    _music_and_night(hass, runtime, orch)
    _air_and_news(hass, runtime, orch)
    _lights(hass, runtime, orch)
    _talk(hass, runtime, orch)
    _television(hass, runtime, orch)
    _guesses(hass, runtime, orch)
