"""
Wire HGA NEW into the integration.

Build it from the subentry, register its services, keep its state across
restarts.

Setup is contained: if the subentry is missing nothing is built, and a failure
here is logged and leaves the rest of Home Generative Agent running.

Safe defaults after every start: observe mode unless execute mode was saved,
and a kill switch that was on stays on.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import timedelta
from functools import partial
from typing import TYPE_CHECKING, Any

from homeassistant.const import (
    EVENT_HOMEASSISTANT_STARTED,
    EVENT_HOMEASSISTANT_STOP,
    EVENT_STATE_CHANGED,
)
from homeassistant.core import CoreState, Event, EventStateChangedData, callback
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.event import (
    async_call_later,
    async_track_state_change_event,
    async_track_time_change,
    async_track_time_interval,
)
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from ..core.lifecycle import listen_once_safe  # noqa: TID252
from . import quality
from . import shadow as shadow_mod
from .air_brain import AirBrain
from .arrival import ArrivalAgent
from .away import AWAY_SWITCH, AwayLights
from .catalog import CatalogCommandAgent, EntityCatalog
from .climate_brain import ClimateBrain
from .config import (
    CONF_FALLBACK_MODEL,
    CONF_MAX_ACTIONS_PER_HOUR,
    CONF_MEMORY_ARCHIVE,
    CONF_MEMORY_ARCHIVE_CHAT,
    CONF_NANO_WATCH,
    CONF_OPENCODE_PASSWORD,
    CONF_OPENCODE_URL,
    CONF_PRIMARY_MODEL,
    DEFAULT_FALLBACK_MODEL,
    DEFAULT_MAX_ACTIONS_PER_HOUR,
    DEFAULT_PRIMARY_MODEL,
    ENV_FIELDS,
    STATE_STORAGE_KEY,
    STATE_STORAGE_VERSION,
    SUBENTRY_TYPE_HGA_NEW,
    freellmapi_settings,
    reserve_keys,
)
from .devices import dev
from .environment import EnvEntities, EnvironmentEngine
from .environment.hallway import HallwayLightEngine
from .environment.kitchen import DEFAULT_BULBS as KITCHEN_BULBS
from .environment.kitchen import KitchenLightEngine
from .environment.lights import (
    BUDGET_POOL as LIGHT_BUDGET_POOL,
)
from .environment.lights import (
    BUDGET_POOL_LIMIT as LIGHT_BUDGET_POOL_LIMIT,
)
from .environment.lights import (
    DEFAULT_AREA as LIGHT_AREA,
)
from .environment.lights import LightEngine
from .environment.picture_light import PictureLightEngine
from .environment.policy import RULES_SOURCE, AirPolicy
from .environment.worktop import WorktopLightEngine
from .gateway import AgentRegistry, AuditLog, ToolGateway, ToolPolicy
from .grounding import Grounding
from .ha_adapter import HomeAssistantAdapter
from .habit_dim import EveningDim
from .habits import learned_habits
from .health import HealthSupervisor, Readiness
from .health.components import build_checks
from .house_model.model import HouseModel
from .iceman import IcemanAgent, IcemanTask, OpenCodeClient
from .insight import Insight
from .intent import IntentGuess
from .light_brain import LightBrain
from .lightcmd import BUDGET_POOL as VOICE_LIGHT_POOL
from .lightcmd import BUDGET_POOL_LIMIT as VOICE_LIGHT_POOL_LIMIT
from .lightcmd import LightCommandAgent
from .logfilter import install_log_redaction
from .logic import LogicEngine
from .logic.climate import CLIMATE, INDOOR, ClimateShadow, seed_climate_knowledge
from .logic.watch import HUMIDITY as WATCH_HUMIDITY
from .logic.watch import sensor_watch_rules
from .mcp_manager import McpManager
from .memory import (
    ARCHIVE_DIR,
    ExecutionLedger,
    FeedbackWatcher,
    HouseKnowledge,
    MemoryArchive,
    MemoryStore,
    SuggestionTracker,
    WorkingMemory,
    mine_routines,
    write_backup,
)
from .model_router import (
    AiohttpTransport,
    ModelRouter,
    OpenAICompatibleAdapter,
    QuotaTracker,
)
from .model_router.defaults import build_specs, freellmapi_specs
from .model_router.discovery import discover_reserve_models
from .model_router.router import ModelSpec, TaskProfile
from .moods import MoodAgent
from .music.adapter import MusicAssistantAdapter
from .music.agent import MusicAgent
from .music.ducking import (
    BUDGET_POOL,
    BUDGET_POOL_LIMIT,
    PHONE_SENSOR,
    CallDucker,
)
from .music.keeper import QueueKeeper
from .music.monitor import MusicMonitor
from .music.playback import PlaybackOrchestrator
from .music.recommend import Recommender
from .music.rescue import BUDGET_POOL as RESCUE_POOL
from .music.rescue import BUDGET_POOL_LIMIT as RESCUE_POOL_LIMIT
from .music.rescue import StreamRescue
from .music.session import MusicSession
from .music.taste import MusicMemory
from .music.tvmute import BUDGET_POOL as TV_MUTE_POOL
from .music.tvmute import BUDGET_POOL_LIMIT as TV_MUTE_POOL_LIMIT
from .music.tvmute import TvMuter
from .nano.corrections import NanoCorrections
from .nano.media import NanoMedia
from .nano.shadow import NanoShadow
from .nano.watch import INTERVAL_S as NANO_INTERVAL_S
from .nano.watch import TIMEOUT_S as NANO_TIMEOUT_S
from .nano.watch import NanoBrain, NanoWatch, ask_line, http_ask
from .news import NewsAdapter, NewsAgent, is_news_question
from .night import END_AT, NightMode, is_goodnight, too_early
from .orchestrator import (
    AgentOrchestrator,
    AgentSpec,
    BrainReply,
    is_air_question,
    is_light_question,
)
from .overview import OverviewAgent
from .planning import Planner, TrendTracker
from .report import (
    REPORT_BUDGET_POOL,
    REPORT_HOUR,
    REPORT_POOL_LIMIT,
    RETRY_S,
    DailyReporter,
)
from .scenes import SceneManager
from .services import (
    GRACE_MODES,
    _register_services,
    remember_rules,
)
from .situation import SituationAgent
from .smalltalk import SmallTalkAgent
from .speech_sr import air_sentence, asks_why_air, why_air_sentence
from .spots import SpotsAgent
from .tasks import Incident, IncidentManager, Task, TaskEngine
from .telegram import EVENTS as TELEGRAM_EVENTS
from .telegram import TelegramChat
from .travel import Travel
from .tv import TvAgent, tv_line
from .tvapp import TvAppAgent
from .tvscene import TvSceneAgent
from .types import AgentIdentity, PermissionLevel, ToolCall, new_task_id, utcnow
from .warmth import Warmth, is_cold
from .watch import INTERVAL_S, START_GRACE_S, FaultWatch
from .water import AGENT as ENV_AGENT
from .water import SATELLITES, WaterWatch
from .weather_talk import WeatherTalk
from .weather_voice import WeatherVoice

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from homeassistant.config_entries import ConfigEntry, ConfigSubentry
    from homeassistant.core import HomeAssistant

    from .gateway.gateway import GatewayResult
    from .music.models import MusicItem
    from .music.playback import PlayResult

LOGGER = logging.getLogger(__name__)
_TEXT_PROFILES = frozenset(TaskProfile) - {TaskProfile.TOOL_CALLING}


@dataclass(slots=True)
class HgaNewRuntime:
    """Everything HGA NEW needs while the entry is loaded."""

    client: OpenCodeClient
    router: ModelRouter
    gateway: ToolGateway
    audit: AuditLog
    agent: IcemanAgent
    store: Store
    opencode_url: str
    memory: MemoryStore
    environment: EnvironmentEngine | None = None
    scenes: SceneManager | None = None
    lights: LightEngine | None = None
    kitchen: KitchenLightEngine | None = None
    picture_light: PictureLightEngine | None = None
    hallway: HallwayLightEngine | None = None
    news: NewsAgent | None = None
    reporter: DailyReporter | None = None
    watch: FaultWatch | None = None
    insight: Insight | None = None
    house_model: HouseModel | None = None
    catalog: EntityCatalog | None = None
    night: NightMode | None = None
    away: AwayLights | None = None
    travel: Travel | None = None
    telegram: TelegramChat | None = None
    logic: LogicEngine | None = None
    climate_logic: ClimateShadow | None = None
    planner: Planner | None = None
    climate_cycle: dict[str, Any] = field(default_factory=dict)  # saved state
    working: WorkingMemory = field(default_factory=WorkingMemory)
    suggestions: SuggestionTracker = field(default_factory=SuggestionTracker)
    ledger: ExecutionLedger | None = None
    knowledge: HouseKnowledge | None = None
    feedback: FeedbackWatcher | None = None
    routines_day: str | None = None
    backup_day: str | None = None
    archive_in_chat: bool = False  # archive notes for the chat model
    voice_chat: Any = None  # ChatAgent for spoken history questions
    backup: Callable[[], Awaitable[dict[str, Any]]] | None = None
    music: MusicAgent | None = None
    music_monitor: MusicMonitor | None = None
    music_adapter: MusicAssistantAdapter | None = None
    music_keeper: QueueKeeper | None = None
    selftest: dict[str, Any] | None = None
    selftest_task: Any = None
    selftest_runs: list[float] = field(default_factory=list)
    call_ducker: CallDucker | None = None
    water_watch: WaterWatch | None = None
    tasks: TaskEngine | None = None
    health: HealthSupervisor | None = None
    grace_mode: str = "shadow"
    shadow: shadow_mod.Shadow | None = None
    nano: NanoWatch | None = None
    nano_lights: NanoShadow | None = None
    orchestrator: AgentOrchestrator | None = None
    mcp: McpManager | None = None
    canary: dict[str, Any] = field(default_factory=dict)
    ha: HomeAssistantAdapter | None = None
    last_task: dict[str, Any] | None = None
    rules: dict[str, Any] = field(default_factory=dict)  # user overrides
    listeners: list[Callable[[], None]] = field(default_factory=list)

    def notify(self) -> None:
        """Tell entities (the status sensor) that something changed."""
        for listener in list(self.listeners):
            listener()

    async def async_save_state(self) -> None:
        """Persist mode and kill switch."""
        await self.store.async_save(
            {
                "execute": self.gateway.execute_enabled,
                "killed": self.gateway.killed,
                "rules": self.rules,
                "grace_mode": self.grace_mode,
                "shadow_modes": self.shadow.modes if self.shadow else {},
                "climate_cycle": (
                    self.climate_logic.state.as_dict()
                    if self.climate_logic
                    else self.climate_cycle
                ),
            }
        )

    def status(self) -> dict[str, Any]:
        """Return a JSON-safe status (no secrets)."""
        return {
            "mode": "execute" if self.gateway.execute_enabled else "observe",
            "kill_switch": self.gateway.killed,
            "identities": {
                "registered": [
                    c.agent_id
                    for c in (
                        self.gateway.registry.all() if self.gateway.registry else []
                    )
                ],
                "strict": self.gateway.strict_identities,
            },
            "shadow": self.shadow.summary() if self.shadow else None,
            "air_brain": (
                self.environment.air_brain.last
                if self.environment is not None and self.environment.air_brain
                else None
            ),
            "light_brain": (
                self.lights.brain.last
                if self.lights is not None and self.lights.brain
                else None
            ),
            "light_brain_rooms": {
                name: engine.brain.last
                for name in ("kitchen", "picture_light", "hallway")
                if (engine := getattr(self, name, None)) is not None
                and engine.brain is not None
            },
            "climate_brain": (
                self.environment.brain.last
                if self.environment is not None and self.environment.brain
                else None
            ),
            "opencode_url": self.opencode_url,
            "models": [s.key for s in self.router.specs],
            "quota": self.router.quota.snapshot(),
            "model_grades": self.router.scores(),
            "ai_selftest": self.selftest,
            "pending_approvals": self.gateway.pending_approvals(),
            "last_task": self.last_task,
            "memory": self.memory.counts(),
            "short_term": len(self.working.recent(100)),
            "suggestions": self.suggestions.status(),
            "tasks": (
                {
                    "health": self.tasks.health(),
                    "queue_depth": self.tasks.metrics()["queue_depth"],
                }
                if self.tasks
                else None
            ),
            "health": (
                {
                    "status": self.health.overall().value,
                    "components": {
                        n: c.level.value for n, c in self.health.checks.items()
                    },
                }
                if self.health
                else None
            ),
            "logic": self.logic.status() if self.logic else None,
            "climate_logic": (
                self.climate_logic.status() if self.climate_logic else None
            ),
            "lights": (
                self.lights.last.as_dict() if self.lights and self.lights.last else None
            ),
            "kitchen": (
                self.kitchen.last.as_dict()
                if self.kitchen and self.kitchen.last
                else None
            ),
            "daily_report": self.reporter.status() if self.reporter else None,
            "fault_watch": self.watch.status() if self.watch else None,
            "insight": self.insight.status() if self.insight else None,
            "catalog": self.catalog.status() if self.catalog else None,
            "night": self.night.status() if self.night else None,
            "away_lights": self.away.status() if self.away else None,
            "travel": self.travel.status() if self.travel else None,
            "telegram": self.telegram.status() if self.telegram else None,
            "hallway": (
                self.hallway.last.as_dict()
                if self.hallway and self.hallway.last
                else None
            ),
            "picture_light": (
                self.picture_light.last.as_dict()
                if self.picture_light and self.picture_light.last
                else None
            ),
            "orchestrator": (self.orchestrator.status() if self.orchestrator else None),
            "planning": self.planner.status() if self.planner else None,
            "music": (
                {
                    "session": self.music.session.as_dict(),
                    "counters": dict(self.music_monitor.counters),
                    "call_ducking": (
                        self.call_ducker.status() if self.call_ducker else None
                    ),
                    "queue_keeper": (
                        dict(self.music_keeper.status) if self.music_keeper else None
                    ),
                }
                if self.music and self.music_monitor
                else None
            ),
            "environment": (
                self.environment.last.as_dict()
                if self.environment and self.environment.last
                else None
            ),
        }


UPKEEP_INTERVAL_S = 3600
HOUSE_MODEL_DELAY_S = 300
HOUSE_MODEL_EVERY_S = 6 * 3600
HOUSE_DAYS_EVERY_S = 1800
ENV_GRACE_S = 900
HEALTH_EVERY_S = 60.0
HEALTH_STALE_S = 300.0


def find_subentry(entry: ConfigEntry) -> ConfigSubentry | None:
    """Return the HGA NEW subentry of ``entry``, if configured."""
    for sub in entry.subentries.values():
        if sub.subentry_type == SUBENTRY_TYPE_HGA_NEW:
            return sub
    return None


def model_specs(data: dict[str, Any]) -> list[ModelSpec]:
    """Primary and fallback OpenCode models, plus the reserves that have a key."""
    primary = str(data.get(CONF_PRIMARY_MODEL) or DEFAULT_PRIMARY_MODEL).strip()
    # A missing key means the default; a key left empty means no fallback.
    fallback = str(data.get(CONF_FALLBACK_MODEL, DEFAULT_FALLBACK_MODEL) or "").strip()
    overrides: list[dict[str, Any]] = [
        {"provider": "opencode", "model": primary, "priority": 0},
    ]
    if fallback and fallback != primary:
        overrides.append({"provider": "opencode", "model": fallback, "priority": 1})
    reserves = set(reserve_keys(data))
    free_router = freellmapi_settings(data)
    # FreeLLMAPI counts as a reserve: with it set, OpenCode is the last resort.
    ahead = reserves | ({"freellmapi"} if free_router else set())
    specs = build_specs(
        {"opencode", *reserves},
        overrides,
        reserve_providers=ahead,
        reserves_first=True,
    )
    wanted = {primary, fallback} - {""}
    out = []
    if free_router:
        out.extend(freellmapi_specs(free_router[2]))
    for spec in specs:
        if spec.provider != "opencode":
            out.append(spec)  # a reserve: listed only when its key is set
            continue
        if spec.model not in wanted:
            continue
        if spec.model not in {DEFAULT_PRIMARY_MODEL, DEFAULT_FALLBACK_MODEL}:
            # A user-named model: tool-less OpenCode session, text profiles.
            spec.profiles = _TEXT_PROFILES
            spec.supports_tools = False
            spec.timeout_s = 180.0
        out.append(spec)
    return out


async def async_setup_hga_new(  # noqa: PLR0915
    hass: HomeAssistant, entry: ConfigEntry
) -> HgaNewRuntime | None:
    """
    Register HGA NEW's services and build it from the subentry.

    The services are always registered (services.yaml lists them); without a
    configured subentry they answer that HGA NEW is not set up.
    """
    holder: dict[str, HgaNewRuntime | None] = {"rt": None}
    _register_services(hass, entry, holder)
    sub = find_subentry(entry)
    if sub is None:
        return None
    data = dict(sub.data)
    url = str(data.get(CONF_OPENCODE_URL) or "").strip()
    password = str(data.get(CONF_OPENCODE_PASSWORD) or "")
    if not url or not password:
        LOGGER.warning("HGA NEW: OpenCode URL or password missing; not started")
        return None

    transport = AiohttpTransport(async_get_clientsession(hass))
    client = OpenCodeClient(url, password, transport)
    adapters: dict[str, Any] = {"opencode": client}
    for provider, key in reserve_keys(data).items():
        adapters[provider] = OpenAICompatibleAdapter(provider, key, transport)
    if free_router := freellmapi_settings(data):
        adapters["freellmapi"] = OpenAICompatibleAdapter(
            "freellmapi", free_router[1], transport, base_url=free_router[0]
        )
    router = ModelRouter(adapters, model_specs(data), QuotaTracker())
    if len(adapters) > 1:
        entry.async_create_background_task(
            hass, discover_reserve_models(router, adapters), "hga_new_reserve_models"
        )
    audit = AuditLog(hass)
    entry.async_on_unload(install_log_redaction())
    await audit.async_load()
    store: Store = Store(hass, STATE_STORAGE_VERSION, STATE_STORAGE_KEY)
    saved = await store.async_load() or {}
    gateway = ToolGateway(
        hass,
        ToolPolicy(),
        audit,
        execute=bool(saved.get("execute", False)),
        max_actions_per_hour=int(
            data.get(CONF_MAX_ACTIONS_PER_HOUR) or DEFAULT_MAX_ACTIONS_PER_HOUR
        ),
        registry=_build_registry(),
        pool_limits={
            BUDGET_POOL: BUDGET_POOL_LIMIT,
            LIGHT_BUDGET_POOL: LIGHT_BUDGET_POOL_LIMIT,
            REPORT_BUDGET_POOL: REPORT_POOL_LIMIT,
            VOICE_LIGHT_POOL: VOICE_LIGHT_POOL_LIMIT,
            TV_MUTE_POOL: TV_MUTE_POOL_LIMIT,
            RESCUE_POOL: RESCUE_POOL_LIMIT,
        },
    )
    if saved.get("killed"):
        gateway.set_kill_switch(True, by="restored")
    archive = None
    if data.get(CONF_MEMORY_ARCHIVE):
        archive = MemoryArchive(hass.config.path(ARCHIVE_DIR))
    memory = MemoryStore(hass, archive=archive)
    await memory.async_load()
    memory.decay()
    runtime = HgaNewRuntime(
        memory=memory,
        client=client,
        router=router,
        gateway=gateway,
        audit=audit,
        agent=IcemanAgent(hass, router, gateway, audit),
        store=store,
        opencode_url=url,
    )
    rules = saved.get("rules") or {}
    try:
        policy = AirPolicy().with_values(rules)
    except (TypeError, ValueError) as err:
        LOGGER.warning("HGA NEW: saved rules ignored (%s)", err)
        policy, rules = AirPolicy(), {}
    runtime.archive_in_chat = bool(data.get(CONF_MEMORY_ARCHIVE_CHAT))
    runtime.scenes = SceneManager(hass, runtime.agent, gateway)
    # The WiZ bulbs are ordinary lights since 2026-12-18 (user's decision): no
    # exemption is needed any more, every agent with a grant may use them.
    runtime.rules = dict(rules)
    remember_rules(
        memory, policy, source=RULES_SOURCE if not rules else "korisnik (hga_rules)"
    )
    env = EnvEntities(**{k.removeprefix("env_"): data.get(k) for k in ENV_FIELDS})
    if env.pm25 or env.purifier:
        runtime.environment = EnvironmentEngine(
            hass, env, gateway, audit, policy=policy, memory=memory
        )
        runtime.environment.listeners.append(runtime.notify)
        runtime.environment.brain = ClimateBrain(runtime.router)
        runtime.environment.air_brain = AirBrain(runtime.router)
        runtime.environment.async_start()
        entry.async_on_unload(runtime.environment.async_stop)
        if env.humidifier:
            runtime.water_watch = WaterWatch(
                hass, runtime, runtime.environment, env.humidifier
            )
            runtime.water_watch.async_start()
            entry.async_on_unload(runtime.water_watch.async_stop)
    _start_lights(hass, entry, runtime, data, env)
    _start_kitchen(hass, entry, runtime, data)
    _start_picture_light(hass, entry, runtime)
    _start_hallway(hass, entry, runtime)
    _start_worktop(hass, entry, runtime)
    _start_logic(hass, entry, runtime, saved.get("climate_cycle"))
    _start_planning(hass, runtime)
    _start_house_model(hass, entry, runtime)
    await _start_weather_talk(hass, entry, runtime)
    _start_feedback(hass, entry, runtime)
    _start_backup(hass, runtime)
    _start_learning(hass, runtime, env)
    _start_music(hass, entry, runtime)
    _start_orchestrator(hass, runtime)
    await _start_tasks(hass, entry, runtime)
    _start_health(hass, entry, runtime, saved.get("grace_mode"))
    _start_shadow(hass, entry, runtime, saved.get("shadow_modes"))
    await _start_report(hass, entry, runtime)
    await _start_watch(hass, entry, runtime)
    await _start_insight(hass, entry, runtime)
    await _start_night(hass, entry, runtime)
    await _start_away(hass, entry, runtime)
    if data.get(CONF_NANO_WATCH):
        await _start_nano(hass, entry, runtime, env)
    _start_telegram(hass, entry, runtime)
    holder["rt"] = runtime
    LOGGER.info(
        "HGA NEW started (%s mode, models: %s)",
        "execute" if gateway.execute_enabled else "observe",
        ", ".join(s.key for s in router.specs),
    )
    return runtime


def _start_lights(
    hass: HomeAssistant,
    entry: ConfigEntry,
    runtime: HgaNewRuntime,
    data: dict[str, Any],
    env: EnvEntities,
) -> None:
    """Start the room-lamp engine (the brain, not an automation, decides)."""
    runtime.lights = LightEngine(
        hass,
        runtime.gateway,
        runtime.audit,
        memory=runtime.memory,
        area=str(data.get("light_area") or LIGHT_AREA),
        away=env.away,
    )
    if not runtime.lights.has_area():
        runtime.lights = None  # no such room in this home: nothing to run
        return
    runtime.lights.brain = LightBrain(runtime.router)
    runtime.lights.listeners.append(runtime.notify)
    runtime.lights.async_start()
    entry.async_on_unload(runtime.lights.async_stop)
    dim = EveningDim(hass, runtime.gateway, runtime.audit, runtime.memory)
    dim.async_start()
    entry.async_on_unload(dim.async_stop)


def _start_kitchen(
    hass: HomeAssistant,
    entry: ConfigEntry,
    runtime: HgaNewRuntime,
    data: dict[str, Any],
) -> None:
    """Start the kitchen group (four WiZ bulbs as one light) if they exist."""
    bulbs = tuple(data.get("kitchen_lights") or KITCHEN_BULBS)
    engine = KitchenLightEngine(
        hass,
        runtime.gateway,
        runtime.audit,
        memory=runtime.memory,
        bulbs=bulbs,
        night_since=lambda: runtime.night.since() if runtime.night else None,
    )

    @callback
    def begin(*_: Any) -> None:
        if not engine.has_bulbs() or runtime.kitchen is not None:
            return  # no such lamps in this home (or already running)
        runtime.kitchen = engine
        engine.brain = LightBrain(runtime.router, timeout_s=10.0)
        engine.listeners.append(runtime.notify)
        engine.async_start()
        entry.async_on_unload(engine.async_stop)

    if engine.has_bulbs() or hass.state is CoreState.running:
        begin()
        return
    # Home Assistant is still starting and the bulbs' integration may not have
    # loaded yet: look again once everything is up.
    entry.async_on_unload(listen_once_safe(hass, EVENT_HOMEASSISTANT_STARTED, begin))


def _start_picture_light(
    hass: HomeAssistant,
    entry: ConfigEntry,
    runtime: HgaNewRuntime,
) -> None:
    """Start the living room picture light if it exists."""
    engine = PictureLightEngine(
        hass,
        runtime.gateway,
        runtime.audit,
        memory=runtime.memory,
        guards=(
            dev("input_boolean.sleep_mode"),
            dev("input_boolean.input_boolean_bioskop_rezim"),
        ),
    )

    @callback
    def begin(*_: Any) -> None:
        if not engine.has_light() or runtime.picture_light is not None:
            return
        runtime.picture_light = engine
        engine.brain = LightBrain(runtime.router, timeout_s=10.0)
        engine.listeners.append(runtime.notify)
        engine.async_start()
        entry.async_on_unload(engine.async_stop)

    if engine.has_light() or hass.state is CoreState.running:
        begin()
        return
    entry.async_on_unload(listen_once_safe(hass, EVENT_HOMEASSISTANT_STARTED, begin))


def _start_hallway(
    hass: HomeAssistant,
    entry: ConfigEntry,
    runtime: HgaNewRuntime,
) -> None:
    """Start the hallway light (presence on, two minutes after it off)."""
    engine = HallwayLightEngine(
        hass, runtime.gateway, runtime.audit, memory=runtime.memory
    )

    @callback
    def begin(*_: Any) -> None:
        if not engine.has_light() or runtime.hallway is not None:
            return
        runtime.hallway = engine
        engine.brain = LightBrain(runtime.router, timeout_s=10.0)
        engine.listeners.append(runtime.notify)
        engine.async_start()
        entry.async_on_unload(engine.async_stop)

    if engine.has_light() or hass.state is CoreState.running:
        begin()
        return
    entry.async_on_unload(listen_once_safe(hass, EVENT_HOMEASSISTANT_STARTED, begin))


def _start_worktop(
    hass: HomeAssistant,
    entry: ConfigEntry,
    runtime: HgaNewRuntime,
) -> None:
    """Start the kitchen work light (vibration or a stay on, quiet off)."""
    engine = WorktopLightEngine(hass, runtime.gateway, runtime.audit)

    @callback
    def begin(*_: Any) -> None:
        if not engine.has_light():
            return
        engine.async_start()
        entry.async_on_unload(engine.async_stop)

    if engine.has_light() or hass.state is CoreState.running:
        begin()
        return
    entry.async_on_unload(listen_once_safe(hass, EVENT_HOMEASSISTANT_STARTED, begin))


def _start_logic(
    hass: HomeAssistant,
    entry: ConfigEntry,
    runtime: HgaNewRuntime,
    climate_cycle: dict[str, Any] | None = None,
) -> None:
    """Start the deterministic Logic Engine: shadow only, observe-only sensor rules."""
    runtime.logic = LogicEngine(
        hass,
        runtime.gateway,
        runtime.audit,
        memory=runtime.memory,
        suggestions=runtime.suggestions,
        mode="shadow",
        allow_enforce=False,
    )
    runtime.logic.listeners.append(runtime.notify)
    runtime.logic.async_start()
    entry.async_on_unload(runtime.logic.async_stop)

    @callback
    def watch(*_: Any) -> None:
        """Register the observe-only sensor rules for the sensors that exist."""
        if runtime.logic is None or any(
            r.id.startswith("watch-") for r in runtime.logic.rules
        ):
            return
        env = runtime.environment
        wanted = {
            "pm25": env.entities.pm25 if env is not None else None,
            "temperature": INDOOR,
            "humidity": WATCH_HUMIDITY,
        }
        present = {k: v for k, v in wanted.items() if v and hass.states.get(v)}
        for rule in sensor_watch_rules(**{**dict.fromkeys(wanted), **present}):
            runtime.logic.register(rule)

    if hass.state is CoreState.running:
        watch()
    else:
        entry.async_on_unload(
            listen_once_safe(hass, EVENT_HOMEASSISTANT_STARTED, watch)
        )
    # The LG regulation: knowledge for Iceman, deterministic decisions in shadow.
    # Only in a home that has that air conditioner.
    runtime.climate_cycle = dict(climate_cycle or {})

    @callback
    def begin(*_: Any) -> None:
        if runtime.climate_logic is not None or hass.states.get(CLIMATE) is None:
            return
        seed_climate_knowledge(runtime.memory)
        shadow = ClimateShadow(
            hass,
            runtime.gateway,
            runtime.audit,
            memory=runtime.memory,
            state=runtime.climate_cycle,
            persist=lambda: hass.async_create_task(runtime.async_save_state()),
        )
        runtime.climate_logic = shadow
        shadow.listeners.append(runtime.notify)
        shadow.async_start()
        entry.async_on_unload(shadow.async_stop)

    if hass.states.get(CLIMATE) is not None or hass.state is CoreState.running:
        begin()
        return
    entry.async_on_unload(listen_once_safe(hass, EVENT_HOMEASSISTANT_STARTED, begin))


MIN_SAMPLE_GAP_S = 240.0


def _start_backup(hass: HomeAssistant, runtime: HgaNewRuntime) -> None:
    """Prepare the memory backup (the service and the daily copy use it)."""

    async def backup() -> dict[str, Any]:
        stamp = dt_util.now().strftime("%Y%m%d-%H%M")
        items = runtime.memory.export()
        return await hass.async_add_executor_job(
            write_backup, hass.config.config_dir, items, stamp
        )

    runtime.backup = backup


def _start_telegram(
    hass: HomeAssistant, entry: ConfigEntry, runtime: HgaNewRuntime
) -> None:
    """Answer the one allowed Telegram chat (two-way chat with the house)."""
    chat = TelegramChat(hass, runtime)
    runtime.telegram = chat

    async def on_event(event: Event) -> None:
        await chat.on_event(event)

    for name in TELEGRAM_EVENTS:
        entry.async_on_unload(hass.bus.async_listen(name, on_event))


async def _start_away(
    hass: HomeAssistant, entry: ConfigEntry, runtime: HgaNewRuntime
) -> None:
    """Switch the owned lamps off when the away switch goes on."""
    away = AwayLights(hass, runtime)
    await away.async_load()
    runtime.away = away

    async def on_change(event: Event[EventStateChangedData]) -> None:
        await away.on_event(event)

    entry.async_on_unload(
        async_track_state_change_event(hass, [AWAY_SWITCH], on_change)
    )
    # The user's rule: on beyond 5 km, off within 40 km of a long trip's end.
    runtime.gateway.allow_step("insight", "input_boolean.turn_on", AWAY_SWITCH)
    travel = Travel(hass, runtime)
    await travel.async_load()
    runtime.travel = travel
    travel.async_start()
    entry.async_on_unload(travel.async_stop)


async def _start_night(
    hass: HomeAssistant, entry: ConfigEntry, runtime: HgaNewRuntime
) -> None:
    """Prepare "Laku noć": the stored mode and its end at 07:00."""
    night = NightMode(hass, runtime)
    await night.async_load()
    runtime.night = night
    cancel: list[Callable[[], None]] = []

    async def at_seven(*_: Any) -> None:
        ended = night.end("07:00: noćni režim je završen")
        if ended and runtime.kitchen is not None:
            await runtime.kitchen.async_evaluate()  # the normal rules again

    cancel.append(
        async_track_time_change(
            hass, at_seven, hour=END_AT.hour, minute=END_AT.minute, second=0
        )
    )

    def stop(*_: Any) -> None:
        while cancel:
            cancel.pop()()

    entry.async_on_unload(stop)
    entry.async_on_unload(listen_once_safe(hass, EVENT_HOMEASSISTANT_STOP, stop))


async def _start_report(
    hass: HomeAssistant, entry: ConfigEntry, runtime: HgaNewRuntime
) -> None:
    """Send the one daily report at 20:00 local time (Europe/Belgrade)."""
    reporter = DailyReporter(hass, runtime)
    await reporter.async_load()
    runtime.reporter = reporter
    retried: dict[str, bool] = {}
    timers: list[Callable[[], None]] = []

    def cancel_all(*_: Any) -> None:
        while timers:
            timers.pop()()

    # Unload, and the shutdown of Home Assistant itself, both stop the timers.
    entry.async_on_unload(cancel_all)
    entry.async_on_unload(listen_once_safe(hass, EVENT_HOMEASSISTANT_STOP, cancel_all))

    async def attempt(*_: Any) -> None:
        now = dt_util.now()
        if not reporter.due(now):
            return
        result = await reporter.send(now)
        runtime.notify()
        day = now.date().isoformat()
        if not result["sent"] and not retried.get(day):
            retried[day] = True  # one retry, then it waits for tomorrow
            timers.append(async_call_later(hass, RETRY_S, attempt))

    timers.append(
        async_track_time_change(hass, attempt, hour=REPORT_HOUR, minute=0, second=0)
    )

    @callback
    def after_start(*_: Any) -> None:
        # a restart between 20:00 and 21:00 still sends today's (single) report
        if reporter.due(dt_util.now()):
            timers.append(async_call_later(hass, 60, attempt))

    if hass.state is CoreState.running:
        after_start()
    else:
        entry.async_on_unload(
            listen_once_safe(hass, EVENT_HOMEASSISTANT_STARTED, after_start)
        )


async def _start_watch(
    hass: HomeAssistant, entry: ConfigEntry, runtime: HgaNewRuntime
) -> None:
    """Look for devices that stay down, every 15 minutes (read-only)."""
    watch = FaultWatch(hass, runtime)
    await watch.async_load()
    runtime.watch = watch
    cancel: list[Callable[[], None]] = []

    def stop(*_: Any) -> None:
        while cancel:
            cancel.pop()()

    entry.async_on_unload(stop)
    entry.async_on_unload(listen_once_safe(hass, EVENT_HOMEASSISTANT_STOP, stop))

    async def scan(*_: Any) -> None:
        try:
            await watch.check(dt_util.now())
        except Exception:
            LOGGER.exception("fault watch failed")
        runtime.notify()

    @callback
    def begin(*_: Any) -> None:
        # integrations are still loading right after a restart: wait first
        cancel.append(async_call_later(hass, START_GRACE_S, scan))
        cancel.append(
            async_track_time_interval(hass, scan, timedelta(seconds=INTERVAL_S))
        )

    if hass.state is CoreState.running:
        begin()
    else:
        entry.async_on_unload(
            listen_once_safe(hass, EVENT_HOMEASSISTANT_STARTED, begin)
        )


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


async def _start_insight(
    hass: HomeAssistant, entry: ConfigEntry, runtime: HgaNewRuntime
) -> None:
    """Presence suggestions, habit notes and the energy summary (read-only)."""
    insight = Insight(hass, runtime)
    await insight.async_load()
    runtime.insight = insight

    @callback
    def _changed(event: Event[EventStateChangedData]) -> None:
        old, new = event.data.get("old_state"), event.data.get("new_state")
        ctx = getattr(new, "context", None)
        insight.on_light(
            event.data.get("entity_id", ""),
            old.state if old else None,
            new.state if new else None,
            by_user=bool(ctx and ctx.user_id),
            now=dt_util.now(),
        )

    entry.async_on_unload(hass.bus.async_listen(EVENT_STATE_CHANGED, _changed))

    async def tick(*_: Any) -> None:
        try:
            now = dt_util.now()
            await insight.check_presence(now)
            await insight.check_approach(now)
            await insight.check_habits(now)
            await insight.check_filter(now)
        except Exception:
            LOGGER.exception("insight failed")
        runtime.notify()

    @callback
    def begin(*_: Any) -> None:
        cancel = async_track_time_interval(hass, tick, timedelta(minutes=5))
        entry.async_on_unload(cancel)
        entry.async_on_unload(
            listen_once_safe(hass, EVENT_HOMEASSISTANT_STOP, lambda *_: cancel())
        )

    if hass.state is CoreState.running:
        begin()
    else:
        entry.async_on_unload(
            listen_once_safe(hass, EVENT_HOMEASSISTANT_STARTED, begin)
        )


def _start_feedback(
    hass: HomeAssistant, entry: ConfigEntry, runtime: HgaNewRuntime
) -> None:
    """Note when the user changes what the brain just changed (observe only)."""
    watcher = FeedbackWatcher(runtime.memory, runtime.audit.record)
    runtime.feedback = watcher
    runtime.audit.listeners.append(watcher.on_audit)
    runtime.gateway.own_calls.append(watcher.on_own_call)

    @callback
    def _changed(event: Event[EventStateChangedData]) -> None:
        old, new = event.data.get("old_state"), event.data.get("new_state")
        if watcher.on_state(
            event.data.get("entity_id", ""),
            old.state if old else None,
            new.state if new else None,
        ):
            runtime.notify()

    entry.async_on_unload(hass.bus.async_listen(EVENT_STATE_CHANGED, _changed))


async def _start_weather_talk(
    hass: HomeAssistant, entry: ConfigEntry, runtime: HgaNewRuntime
) -> None:
    """Speak up about the weather when there is a reason to."""
    talk = WeatherTalk(hass, runtime)
    await talk.async_start()
    entry.async_on_unload(talk.async_stop)
    entry.async_on_unload(
        listen_once_safe(
            hass, EVENT_HOMEASSISTANT_STOP, callback(lambda *_: talk.async_stop())
        )
    )


def _start_house_model(
    hass: HomeAssistant, entry: ConfigEntry, runtime: HgaNewRuntime
) -> None:
    """Keep the shared picture and learn what moves the dust (reads only)."""
    env = runtime.environment
    if env is None:
        return
    model = HouseModel(hass, env.entities)
    runtime.house_model = model
    model.listeners.append(runtime.notify)

    # Not during start-up: the recorder is busy then.
    start = time.monotonic() + HOUSE_MODEL_DELAY_S
    due = {"learn": start, "days": start}

    async def study(*, learn: bool) -> None:
        try:
            await model.async_compare_days()
            if learn:
                await model.async_learn()
        except Exception:
            LOGGER.exception("house model could not read the history")

    def look() -> None:
        try:
            model.refresh()
        except Exception:
            LOGGER.exception("house picture failed")
        now = time.monotonic()
        if now >= due["days"]:
            due["days"] = now + HOUSE_DAYS_EVERY_S
            learn = now >= due["learn"]
            if learn:
                due["learn"] = now + HOUSE_MODEL_EVERY_S
            entry.async_create_background_task(
                hass, study(learn=learn), "hga_house_model"
            )

    # No timer of its own: it rides on the environment engine's rounds.
    env.listeners.append(look)


def _start_planning(hass: HomeAssistant, runtime: HgaNewRuntime) -> None:
    """Sample trends every few minutes and keep advance proposals (advice only)."""
    env = runtime.environment
    sources = {
        "indoor_temp": INDOOR,
        "pm25": env.entities.pm25 if env is not None else None,
    }
    sources = {k: v for k, v in sources.items() if v}
    trends = TrendTracker()

    def owns(flag: str) -> bool | None:
        st = hass.states.get(flag)
        return None if st is None else st.state == "on"

    planner = Planner(trends, keys=dict(sources), owns=owns)
    planner.listeners.append(
        lambda p: runtime.audit.record(
            "plan_proposed", kind=p.kind, eta_min=p.eta_min, summary=p.summary[:200]
        )
    )
    runtime.planner = planner

    last: dict[str, float | None] = {"at": None}

    def sample() -> None:
        """Take a reading of each sensor, at most every four minutes."""
        now = time.monotonic()
        prev = last["at"]
        if prev is not None and now - prev < MIN_SAMPLE_GAP_S:
            return
        last["at"] = now
        for key, eid in sources.items():
            st = hass.states.get(eid)
            if st is None:
                continue
            try:
                trends.add(key, float(st.state))
            except ValueError:
                continue  # unavailable / unknown: no reading, not a zero
        planner.evaluate()
        runtime.notify()

    # No timer of its own: it rides on the environment engine's rounds.
    if env is not None:
        env.listeners.append(sample)


def _build_registry() -> AgentRegistry:
    """List the agents the brain issues identities to (reported, not yet enforced)."""
    reg = AgentRegistry()
    control = PermissionLevel.CONTROLLED_EXECUTION
    reg.register("iceman", control, description="LLM operational agent")
    reg.register("environment", control, description="air, humidity, climate")
    reg.register(
        "logic",
        control,
        description="deterministic rules over entity states (shadow, no model)",
    )
    reg.register(
        "insight",
        control,
        domains={"notify", "input_boolean"},
        description="messages; the away mode by the distance from home",
    )
    reg.register(
        "situation",
        control,
        domains={"light", "fan", "humidifier", "media_player"},
        description="one proposed step, run only after your yes in Telegram",
    )
    reg.register(
        "lights",
        control,
        domains={"light"},
        description="room lamps from light level, presence and learned habits",
    )
    reg.register(
        "music",
        control,
        domains={"media_player", "music_assistant"},
        description="music assistant",
    )
    reg.register(
        "watchdog",
        control,
        domains={"persistent_notification"},
        description="incident announcements",
    )
    reg.register(
        "night",
        control,
        domains={"switch"},
        description="goodnight: the bedside lamp (the lights go through 'lights')",
    )
    reg.register("mcp-reader", PermissionLevel.READ_ONLY, description="MCP listing")
    return reg


async def _start_nano_media(
    hass: HomeAssistant, entry: ConfigEntry, runtime: HgaNewRuntime
) -> None:
    """Give Nano the TV and the music, and keep what is changed after it."""
    corrections = NanoCorrections(hass)
    await corrections.async_load()
    entry.async_on_unload(corrections.async_listen())
    runtime.gateway.own_calls.append(corrections.on_own_call)
    for part in (runtime.lights, runtime.environment):
        if part is not None:
            part.nano_log.watch = corrections.note
    media = NanoMedia(hass, runtime, runtime.memory)
    media.watch = corrections.note
    entry.async_on_unload(media.async_listen())

    async def look(_: Any) -> None:
        try:
            # "nobody home" here only means the Away switch, which it reads itself
            await media.tick(gone=False)
        except Exception:
            LOGGER.exception("nano media failed")

    entry.async_on_unload(async_track_time_interval(hass, look, timedelta(seconds=30)))


async def _start_nano(
    hass: HomeAssistant,
    entry: ConfigEntry,
    runtime: HgaNewRuntime,
    env: EnvEntities,
) -> None:
    """Let Nano watch the house and keep its journal (observe only)."""
    brain = NanoBrain(http_ask(hass), timeout_s=NANO_TIMEOUT_S)
    watch = NanoWatch(
        hass,
        brain,
        {"pm25": env.pm25, "temperature": env.temperature, "humidity": env.humidity},
    )
    await watch.async_load()
    watch.listeners.append(runtime.notify)
    runtime.nano = watch

    async def scan(*_: Any) -> None:
        try:
            await watch.check(dt_util.now())
        except Exception:
            LOGGER.exception("nano watch failed")

    lamps = NanoShadow(
        hass,
        partial(ask_line, hass),
        lambda: [e for e in (runtime.lights, runtime.picture_light) if e],
    )
    await lamps.async_load()
    runtime.nano_lights = lamps
    if runtime.lights is not None:
        runtime.lights.nano = partial(ask_line, hass)
    if runtime.environment is not None:
        runtime.environment.nano = partial(ask_line, hass)

    async def compare(now: Any) -> None:
        try:
            await lamps.check(now)
        except Exception:
            LOGGER.exception("nano light comparison failed")

    entry.async_on_unload(
        async_track_time_interval(hass, compare, timedelta(seconds=60))
    )

    await _start_nano_media(hass, entry, runtime)
    entry.async_on_unload(watch.async_listen())
    entry.async_on_unload(
        async_track_time_interval(hass, scan, timedelta(seconds=NANO_INTERVAL_S))
    )


def _start_shadow(
    hass: HomeAssistant,
    entry: ConfigEntry,
    runtime: HgaNewRuntime,
    saved_modes: Any,
) -> None:
    """Let the old execution paths ask the gateway what it would do (no blocking)."""
    sh = shadow_mod.Shadow(runtime.gateway)
    if isinstance(saved_modes, dict):
        for origin, mode in saved_modes.items():
            try:
                sh.set_mode(origin, mode)
            except ValueError:
                continue
    runtime.shadow = sh
    shadow_mod.install(hass, sh)
    entry.async_on_unload(lambda: shadow_mod.install(hass, None))


async def _say_music_failed(hass: HomeAssistant, runtime: HgaNewRuntime) -> None:
    """Announce on the satellites that the music did not start."""
    for sat in SATELLITES:
        st = hass.states.get(sat)
        if st is None or st.state in ("unknown", "unavailable"):
            continue
        await runtime.gateway.async_execute(
            ENV_AGENT,
            ToolCall(
                "assist_satellite",
                "announce",
                [sat],
                {"message": "Muzika nije krenula, strimer se ne javlja."},
                task_id=new_task_id(),
                reason="muzika nije krenula",
            ),
        )


def _start_music(
    hass: HomeAssistant, entry: ConfigEntry, runtime: HgaNewRuntime
) -> None:
    """Build the music assistant on top of the gateway and the shared memory."""
    adapter = MusicAssistantAdapter(hass)
    taste = MusicMemory(runtime.memory)
    session = MusicSession()
    monitor = MusicMonitor(taste, session, adapter)
    playback = PlaybackOrchestrator(hass, runtime.gateway, adapter)
    runtime.music = MusicAgent(
        adapter, playback, taste, Recommender(adapter, taste), session, monitor
    )
    runtime.music_monitor = monitor

    async def _suggest(intent: Any, sess: Any) -> list[str]:
        from .music_ai import suggest_terms  # noqa: PLC0415

        return await suggest_terms(runtime.router, intent, sess)

    runtime.music.suggest = _suggest
    playback.on_command = lambda eids: [monitor.command_sent(e) for e in eids]
    runtime.music_adapter = adapter

    def not_started(item: MusicItem, result: PlayResult) -> None:
        """Say it when music that was announced did not start after all."""
        LOGGER.warning("music did not start: %s (%s)", item.label(), result.message)
        entry.async_create_background_task(
            hass, _say_music_failed(hass, runtime), "hga_music_failed"
        )

    playback.on_late_failure = not_started

    keeper = QueueKeeper(
        hass,
        adapter,
        playback,
        session,
        runtime.music._search,  # noqa: SLF001
        runtime.router,
    )
    keeper.async_start()
    entry.async_on_unload(keeper.async_stop)
    runtime.music_keeper = keeper
    runtime.music.queue_filler = keeper.fill_now
    runtime.music.album_filler = keeper.fill_album

    @callback
    def changed(event: Event) -> None:
        eid = event.data.get("entity_id", "")
        if eid.startswith("media_player."):
            monitor.observe(
                eid, event.data.get("old_state"), event.data.get("new_state")
            )

    entry.async_on_unload(hass.bus.async_listen("state_changed", changed))

    # Music goes to half while the phone rings or is in a call, then comes back.
    @callback
    def start_ducking(*_: Any) -> None:
        if runtime.call_ducker is not None or hass.states.get(PHONE_SENSOR) is None:
            return
        ducker = CallDucker(hass, runtime.gateway, adapter)
        runtime.call_ducker = ducker
        ducker.listeners.append(runtime.notify)
        ducker.async_start()
        entry.async_on_unload(ducker.async_stop)

    # The television is muted while the music plays and gets its sound back after.
    tv_muter = TvMuter(hass, runtime.gateway, adapter)
    tv_muter.async_start()
    entry.async_on_unload(tv_muter.async_stop)
    if runtime.music is not None:
        runtime.music.tv_muter = tv_muter  # "pojačaj televizor" by voice

    rescue = StreamRescue(hass, runtime.gateway, runtime.audit)
    rescue.async_start()
    entry.async_on_unload(rescue.async_stop)

    if hass.states.get(PHONE_SENSOR) is not None or hass.state is CoreState.running:
        start_ducking()
    else:
        entry.async_on_unload(
            listen_once_safe(hass, EVENT_HOMEASSISTANT_STARTED, start_ducking)
        )


def _start_learning(
    hass: HomeAssistant, runtime: HgaNewRuntime, env: EnvEntities
) -> None:
    """Record results, learn the house, and tidy memory every hour."""
    ledger = ExecutionLedger(runtime.memory)
    knowledge = HouseKnowledge(runtime.memory)
    runtime.ledger = ledger
    runtime.knowledge = knowledge
    knowledge.learn_relations({k: getattr(env, k) for k in env.__dataclass_fields__})
    knowledge.learn_rooms(HomeAssistantAdapter(hass))

    last_upkeep = [time.monotonic()]

    def upkeep(ident: AgentIdentity, call: ToolCall, result: GatewayResult) -> None:
        """Tidy memory at most once an hour, after the call that finds it due."""
        ledger.record(ident, call, result)
        if time.monotonic() - last_upkeep[0] >= UPKEEP_INTERVAL_S:
            last_upkeep[0] = time.monotonic()
            runtime.memory.decay()
            ledger.consolidate()
            runtime.working.promote(runtime.memory)

    runtime.gateway.add_observer(upkeep)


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


def _start_orchestrator(  # noqa: PLR0915
    hass: HomeAssistant, runtime: HgaNewRuntime
) -> None:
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

    runtime.catalog = EntityCatalog(hass, runtime.ha.areas)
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

    situation = SituationAgent(
        hass,
        lambda: runtime.environment.last if runtime.environment else None,
        lambda: runtime.lights.last if runtime.lights else None,
        Grounding(runtime.memory),
    )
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
    tv_agent = TvAgent(hass)
    orch.register(
        AgentSpec(
            "tv",
            PermissionLevel.READ_ONLY,
            "Television: state; proposes switching it off (Da/Ne). Never on.",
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


async def _start_tasks(
    hass: HomeAssistant, entry: ConfigEntry, runtime: HgaNewRuntime
) -> None:
    """Build the task engine: handlers for the agents, probes, recovery."""

    async def announce(inc: Incident) -> None:
        await runtime.gateway.async_execute(
            AgentIdentity("watchdog", PermissionLevel.CONTROLLED_EXECUTION),
            ToolCall(
                "persistent_notification",
                "create",
                [],
                {
                    "notification_id": f"hga_new_incident_{inc.key}"[:60],
                    "title": f"HGA NEW - {inc.title}",
                    "message": inc.detail or inc.title,
                },
                task_id=new_task_id(),
                reason=f"incident {inc.key}",
            ),
        )

    incidents = IncidentManager(runtime.audit, notify=announce)
    engine = TaskEngine(hass, runtime.audit, incidents)
    runtime.tasks = engine

    async def brain(task: Task) -> dict[str, Any]:
        if runtime.orchestrator is None:
            msg = "orchestrator is not running"
            raise RuntimeError(msg)
        reply = await runtime.orchestrator.handle_request(
            str(task.payload.get("text", "")), source="task"
        )
        return {"handled": reply.handled, "agent": reply.agent, "reply": reply.text}

    async def environment(_: Task) -> dict[str, Any]:
        if runtime.environment is None:
            msg = "environment engine is not configured"
            raise RuntimeError(msg)
        return (await runtime.environment.async_evaluate(act=True)).as_dict()

    async def iceman(task: Task) -> dict[str, Any]:
        goal = str(task.payload.get("goal", "")).strip()
        entities = [str(e) for e in task.payload.get("entity_ids") or []]
        if not goal or not entities:
            msg = "iceman tasks need a goal and entity_ids"
            raise ValueError(msg)
        res = await runtime.agent.async_run(IcemanTask(goal, entities, task_id=task.id))
        return {"status": res.status.value, "summary": res.summary, "error": res.error}

    engine.handlers.update(
        {"brain": brain, "environment": environment, "iceman": iceman}
    )

    def environment_probe() -> str | None:
        env = runtime.environment
        if env is None or time.time() - engine._started_at < ENV_GRACE_S:  # noqa: SLF001
            return None
        return None if env.last is not None else "the environment engine has no reading"

    engine.probes["environment"] = environment_probe
    await engine.async_load()
    engine.start()
    entry.async_on_unload(engine.stop)


def _start_health(
    hass: HomeAssistant,
    entry: ConfigEntry,
    runtime: HgaNewRuntime,
    grace_mode: str | None = None,
) -> None:
    """Build the Health Supervisor and run it every minute through the engine."""
    engine = runtime.tasks
    if engine is None:
        return
    supervisor = HealthSupervisor(runtime.audit, engine.incidents)
    ready = Readiness(hass)
    entry.async_on_unload(ready.close)
    supervisor.readiness = ready
    if grace_mode in GRACE_MODES:
        supervisor.grace_mode = grace_mode
    runtime.grace_mode = supervisor.grace_mode
    for check in build_checks(hass, runtime, ready):
        supervisor.register(check)
    ready.watch(_sensor_ids(runtime))
    runtime.health = supervisor
    # The loops that run all the time tell the supervisor they are alive.
    engine.on_beat = lambda: supervisor.beat("task_engine")
    if runtime.environment is not None:
        runtime.environment.listeners.append(lambda: supervisor.beat("environment"))

    async def health(_: Task) -> dict[str, Any]:
        await _self_tests(runtime)
        report = await supervisor.run_once()
        return {"status": report["status"], "score": report["score"]}

    engine.handlers["health"] = health
    engine.probes["health_supervisor"] = lambda: supervisor.stale(HEALTH_STALE_S)
    engine.schedule("health", HEALTH_EVERY_S, "health")


SELF_TEST_EVERY_S = 600.0
CANARY_ENTITY = "light.hga_canary_never_exists"


async def _self_tests(runtime: HgaNewRuntime) -> None:
    """
    Every ten minutes: ask the Gateway for a call it must refuse, list MCP.

    The canary only *asks* (``async_authorize`` changes nothing): a read-only
    identity that wants to switch a light on has to be refused. If it is not,
    the safety layer is broken and that is reported at once.
    """
    now = time.time()
    if now - runtime.canary.get("at", 0.0) < SELF_TEST_EVERY_S:
        return
    runtime.canary = {"at": now, "ok": False, "detail": "no answer"}
    try:
        verdict = await runtime.gateway.async_authorize(
            AgentIdentity("health-canary", PermissionLevel.READ_ONLY),
            ToolCall("light", "turn_on", [CANARY_ENTITY], reason="health canary"),
        )
        ok = not verdict.allowed
        runtime.canary.update(
            ok=ok, detail="" if ok else "a read-only identity was allowed"
        )
    except Exception as err:  # noqa: BLE001 - a broken gateway is the finding
        runtime.canary.update(ok=False, detail=f"gateway raised {err!r}"[:200])
    _daily_scorecard(runtime)
    _daily_routines(runtime)
    await _daily_backup(runtime)
    if runtime.mcp is not None:
        try:
            await runtime.mcp.servers()
        except Exception:
            LOGGER.exception("MCP listing failed")


async def _daily_backup(runtime: HgaNewRuntime) -> None:
    """Once a day, write a copy of the memory (a new file, nothing is removed)."""
    backup = getattr(runtime, "backup", None)
    if backup is None:
        return
    day = utcnow().date().isoformat()
    if runtime.backup_day == day:
        return
    runtime.backup_day = day
    try:
        result = await backup()
    except OSError:
        LOGGER.exception("Memory backup failed")
        runtime.audit.record("memory_backup_failed")
        return
    runtime.audit.record("memory_backup", items=result["items"], file=result["file"])


def _daily_routines(runtime: HgaNewRuntime) -> None:
    """Once a day, read the habits out of what was observed (knowledge only)."""
    if getattr(runtime, "memory", None) is None:
        return
    day = utcnow().date().isoformat()
    if runtime.routines_day == day:
        return
    runtime.routines_day = day
    found = mine_routines(runtime.memory)
    if found:
        runtime.audit.record("routines_mined", routines=found)


def _daily_scorecard(runtime: HgaNewRuntime) -> None:
    """Keep one short scorecard per day, so the trend can be read later."""
    if getattr(runtime, "memory", None) is None:
        return
    day = utcnow().date().isoformat()
    key = quality.daily_key(day)
    if any(f"key:{key}" in i.tags for i in runtime.memory.peek(["quality"])):
        return
    rep = quality.build_report(runtime, 24.0)
    summary = {
        "success_rate": rep["1_decisions"]["success_rate"],
        "learned_facts": rep["2_learning"]["learned_facts"],
        "memory_hit_rate": rep["3_memory"]["hit_rate"],
        "understood_share": rep["4_context"]["understood_share"],
        "proposals": rep["5_prediction"].get("proposed"),
        "incidents": rep["6_problem_solving"]["incidents_opened"],
        "model_requests": rep["7_efficiency"]["model_requests_since_restart"],
        "repeats_suppressed": rep["7_efficiency"]["repeated_decisions_suppressed"],
    }
    runtime.memory.remember(
        "semantic",
        f"Ocena kvaliteta mozga za {day}",
        source="quality",
        tags=["quality"],
        data={"day": day, "summary": summary},
        confidence=1.0,
        key=key,
    )


def _sensor_ids(runtime: HgaNewRuntime) -> list[str]:
    env = runtime.environment
    if env is None:
        return []
    e = env.entities
    return [x for x in (e.pm25, e.temperature, e.humidity, e.purifier) if x]
