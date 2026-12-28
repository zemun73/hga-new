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

import voluptuous as vol
from homeassistant.const import (
    EVENT_HOMEASSISTANT_STARTED,
    EVENT_HOMEASSISTANT_STOP,
    EVENT_STATE_CHANGED,
)
from homeassistant.core import CoreState, Event, SupportsResponse, callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import config_validation as cv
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
from . import quality, tvapp
from . import refs as broken_refs
from . import shadow as shadow_mod
from .ai_selftest import default_models, run_selftest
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
    SERVICE_AI_SELFTEST,
    SERVICE_APPROVE,
    SERVICE_BRAIN,
    SERVICE_ENVIRONMENT,
    SERVICE_HEALTH,
    SERVICE_ICEMAN_RUN,
    SERVICE_KILL_SWITCH,
    SERVICE_LOGIC,
    SERVICE_MCP,
    SERVICE_MEMORY,
    SERVICE_MEMORY_BACKUP,
    SERVICE_MUSIC,
    SERVICE_MUSIC_SEARCH,
    SERVICE_MUSIC_STATUS,
    SERVICE_NEWS,
    SERVICE_NIGHT,
    SERVICE_OPENCODE_MODELS,
    SERVICE_OPENCODE_PROBE,
    SERVICE_PLAN,
    SERVICE_QUALITY,
    SERVICE_REFS,
    SERVICE_REJECT,
    SERVICE_REPORT_PREVIEW,
    SERVICE_RULES,
    SERVICE_SCENE,
    SERVICE_SET_MODE,
    SERVICE_SHADOW,
    SERVICE_STATUS,
    SERVICE_TASKS,
    SERVICE_TV_APP,
    STATE_STORAGE_KEY,
    STATE_STORAGE_VERSION,
    SUBENTRY_TYPE_HGA_NEW,
    freellmapi_settings,
    reserve_keys,
)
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
from .gateway import AgentRegistry, AuditLog, ToolGateway, ToolPolicy
from .grounding import Grounding
from .ha_adapter import HomeAssistantAdapter
from .habit_dim import EveningDim
from .habits import learned_habits
from .health import HealthSupervisor, Readiness
from .health.components import build_checks
from .iceman import IcemanAgent, IcemanResult, IcemanTask, OpenCodeClient
from .iceman.probe import PROBE_MAX_MODELS, probe_models
from .insight import Insight
from .intent import IntentGuess
from .light_brain import LightBrain
from .lightcmd import BUDGET_POOL as VOICE_LIGHT_POOL
from .lightcmd import BUDGET_POOL_LIMIT as VOICE_LIGHT_POOL_LIMIT
from .lightcmd import LightCommandAgent
from .logfilter import install_log_redaction
from .logic import LogicEngine, automations_for
from .logic.climate import CLIMATE, INDOOR, ClimateShadow, seed_climate_knowledge
from .logic.watch import HUMIDITY as WATCH_HUMIDITY
from .logic.watch import sensor_watch_rules
from .mcp_manager import McpError, McpManager
from .memory import (
    ARCHIVE_DIR,
    KINDS,
    ExecutionLedger,
    FeedbackWatcher,
    HouseKnowledge,
    MemoryArchive,
    MemoryStore,
    SuggestionTracker,
    WorkingMemory,
    learned_notes,
    mine_routines,
    suggestion_key,
    write_backup,
)
from .model_router import (
    AiohttpTransport,
    ModelRouter,
    OpenAICompatibleAdapter,
    ProviderError,
    QuotaTracker,
)
from .model_router.defaults import build_specs, freellmapi_specs
from .model_router.discovery import discover_reserve_models
from .model_router.router import ModelSpec, TaskProfile
from .moods import MoodAgent
from .music.adapter import MusicAssistantAdapter, MusicAssistantError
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
from .music.session import MusicSession
from .music.taste import MusicMemory
from .music.tvmute import BUDGET_POOL as TV_MUTE_POOL
from .music.tvmute import BUDGET_POOL_LIMIT as TV_MUTE_POOL_LIMIT
from .music.tvmute import TvMuter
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
from .scenes import DEFAULT_SCENE_LAMPS, SceneManager, lamp_candidates
from .situation import SituationAgent
from .smalltalk import SmallTalkAgent
from .speech_sr import air_sentence
from .spots import SpotsAgent
from .tasks import Incident, IncidentManager, Task, TaskEngine
from .telegram import EVENTS as TELEGRAM_EVENTS
from .telegram import TelegramChat
from .tv import TvAgent, tv_line
from .tvapp import TvAppAgent
from .tvscene import TvSceneAgent
from .types import AgentIdentity, PermissionLevel, ToolCall, new_task_id, utcnow
from .watch import INTERVAL_S, START_GRACE_S, FaultWatch
from .water import WaterWatch

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from homeassistant.config_entries import ConfigEntry, ConfigSubentry
    from homeassistant.core import HomeAssistant, ServiceCall, ServiceResponse

    from .gateway.gateway import GatewayResult

LOGGER = logging.getLogger(__name__)
DOMAIN = "home_generative_agent"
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
    catalog: EntityCatalog | None = None
    night: NightMode | None = None
    away: AwayLights | None = None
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
SELFTEST_MAX_RUNS = 2  # per rolling day: the free limits are for the house
SELFTEST_WINDOW_S = 86400
ENV_GRACE_S = 900
HEALTH_EVERY_S = 60.0
GRACE_MODES = ("off", "shadow", "enforce")
HEALTH_STALE_S = 300.0
_RULE_GROUPS = {
    "purifier": ("bands", "off_below", "probe_interval_s", "hysteresis"),
    "humidifier": ("humidity_off_at", "humidity_levels"),
    "climate": (
        "heat_thresholds",
        "heat_threshold_coldest",
        "heat_off_at",
        "heat_setpoint",
        "away_temperature",
    ),
    "alert": ("pm_alert_above", "pm_alert_rearm_below"),
}


def remember_rules(memory: MemoryStore, policy: AirPolicy, *, source: str) -> None:
    """Keep the house rules as semantic memory (one replaceable entry each)."""
    values = policy.to_dict()
    for group, keys in _RULE_GROUPS.items():
        data = {k: values[k] for k in keys}
        memory.remember(
            "semantic",
            f"Pravila kuće ({group}): "
            + ", ".join(f"{k}={v}" for k, v in data.items()),
            source=source,
            tags=["rules", group],
            data=data,
            confidence=1.0,
            key=f"rules-{group}",
            skip_same=True,
        )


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


def result_to_dict(res: IcemanResult) -> dict[str, Any]:
    """Return a service response for an ICEMAN run."""
    return {
        "task_id": res.task_id,
        "status": res.status.value,
        "summary": res.summary,
        "model": res.model_key,
        "error": res.error,
        "actions": [
            {
                "call_id": call.call_id,
                "tool": call.tool_id,
                "entities": call.entity_ids,
                "data": call.data,
                "outcome": result.outcome.value,
                "detail": result.detail,
                "states": result.states,
            }
            for call, result in res.results
        ],
        "facts": res.plan.facts if res.plan else [],
        "assumptions": res.plan.assumptions if res.plan else [],
        "rejected": res.plan.rejected if res.plan else [],
        "attempts": res.attempts,
    }


async def _archive_action(
    hass: HomeAssistant, memory: MemoryStore, call: ServiceCall
) -> dict[str, Any]:
    """Search the memory archive, or bring one record back (admin only)."""
    if memory.archive is None:
        msg = "The memory archive is switched off."
        raise HomeAssistantError(msg)
    forgotten = call.data.get("include_forgotten", False)
    if call.data["action"] == "search_archive":
        items = await hass.async_add_executor_job(
            partial(
                memory.search_archive,
                call.data.get("query", ""),
                kind=call.data.get("kind"),
                limit=call.data["limit"],
                include_forgotten=forgotten,
            )
        )
        return {"items": items}
    try:
        item = await memory.async_reactivate(
            call.data.get("id", ""), include_forgotten=forgotten
        )
    except ValueError as err:
        raise HomeAssistantError(str(err)) from err
    return {"item": item.as_dict()}


async def _require_admin(hass: HomeAssistant, call: ServiceCall, what: str) -> str:
    user_id = call.context.user_id
    if not user_id:
        msg = f"{what} requires an authenticated admin user."
        raise HomeAssistantError(msg)
    user = await hass.auth.async_get_user(user_id)
    if user is None or not user.is_admin:
        msg = f"{what} is restricted to admin users."
        raise HomeAssistantError(msg)
    return user.name or user.id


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
    _start_logic(hass, entry, runtime, saved.get("climate_cycle"))
    _start_planning(hass, runtime)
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
            "input_boolean.sleep_mode",
            "input_boolean.input_boolean_bioskop_rezim",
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

    async def on_change(event: Event) -> None:
        await away.on_event(event)

    entry.async_on_unload(
        async_track_state_change_event(hass, [AWAY_SWITCH], on_change)
    )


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
    def _changed(event: Event) -> None:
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

    @callback
    def _changed(event: Event) -> None:
        old, new = event.data.get("old_state"), event.data.get("new_state")
        if watcher.on_state(
            event.data.get("entity_id", ""),
            old.state if old else None,
            new.state if new else None,
        ):
            runtime.notify()

    entry.async_on_unload(hass.bus.async_listen(EVENT_STATE_CHANGED, _changed))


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
        description="messages; away mode off on arrival, only on a day you armed",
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


def _remember_decision(
    rt: HgaNewRuntime, call_id: str, *, approved: bool, by: str
) -> None:
    """Remember the user's answer to a pending call (before it is consumed)."""
    if rt.ledger is None:
        return
    for p in rt.gateway.pending_approvals():
        if p.get("call_id") == call_id:
            tool = str(p.get("tool", ""))
            entities = list(p.get("entities") or [])
            rt.ledger.record_decision(call_id, tool, entities, approved=approved, by=by)
            for eid in entities:
                key = suggestion_key(tool, eid)
                if approved:
                    rt.suggestions.accepted(key)
                else:
                    rt.suggestions.rejected(key)
            return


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
    if getattr(runtime, "backup", None) is None:
        return
    day = utcnow().date().isoformat()
    if runtime.backup_day == day:
        return
    runtime.backup_day = day
    try:
        result = await runtime.backup()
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


def _register_services(  # noqa: PLR0915, C901 - one handler per service
    hass: HomeAssistant, entry: ConfigEntry, holder: dict[str, HgaNewRuntime | None]
) -> None:
    def runtime() -> HgaNewRuntime:
        rt = holder["rt"]
        if rt is None:
            msg = (
                "HGA NEW is not set up: add the 'HGA NEW (ICEMAN)' entry under "
                "Home Generative Agent in Settings > Devices & services."
            )
            raise HomeAssistantError(msg)
        return rt

    def reg(
        name: str,
        handler: Callable[[ServiceCall], Any],
        schema: vol.Schema,
        response: SupportsResponse = SupportsResponse.NONE,
    ) -> None:
        hass.services.async_register(
            DOMAIN, name, handler, schema=schema, supports_response=response
        )
        entry.async_on_unload(lambda: hass.services.async_remove(DOMAIN, name))

    async def iceman_run(call: ServiceCall) -> ServiceResponse:
        rt = runtime()
        entity_ids = list(call.data["entity_id"])
        # The user's own notes first, then what the brain has learned.
        notes = [
            *call.data.get("notes", []),
            *learned_notes(rt.memory, rt.knowledge, rt.suggestions, entity_ids),
        ]
        task = IcemanTask(
            goal=call.data["goal"],
            entity_ids=entity_ids,
            granted=PermissionLevel.CONTROLLED_EXECUTION,
            notes=notes[:20],
            language=call.data.get("language"),
        )
        res = await rt.agent.async_run(task)
        out = result_to_dict(res)
        rt.last_task = {
            k: out[k] for k in ("task_id", "status", "summary", "model", "error")
        }
        rt.notify()
        return out

    async def scene(call: ServiceCall) -> ServiceResponse:
        rt = runtime()
        mgr = rt.scenes
        if mgr is None:
            msg = "HGA NEW scenes are not ready."
            raise HomeAssistantError(msg)
        if call.data["action"] == "restore":
            out = await mgr.async_restore()
        else:
            ids = list(call.data.get("entity_id") or [])
            if not ids:
                ids = list(DEFAULT_SCENE_LAMPS)
            out = await mgr.async_apply(
                call.data["request"], lamp_candidates(ids), call.data.get("language")
            )
        rt.notify()
        return out

    async def approve(call: ServiceCall) -> ServiceResponse:
        rt = runtime()
        user = await _require_admin(hass, call, SERVICE_APPROVE)
        _remember_decision(rt, call.data["call_id"], approved=True, by=user)
        res = await rt.gateway.async_approve(call.data["call_id"], user)
        rt.notify()
        return {
            "outcome": res.outcome.value,
            "detail": res.detail,
            "states": res.states,
        }

    async def reject(call: ServiceCall) -> None:
        rt = runtime()
        user = await _require_admin(hass, call, SERVICE_REJECT)
        _remember_decision(rt, call.data["call_id"], approved=False, by=user)
        if not rt.gateway.reject(call.data["call_id"], user):
            msg = "No pending call with that id."
            raise HomeAssistantError(msg)
        rt.notify()

    async def kill_switch(call: ServiceCall) -> None:
        rt = runtime()
        on = bool(call.data["on"])
        # Anyone may stop the agents; only an admin may let them run again.
        who = "service"
        if not on:
            who = await _require_admin(hass, call, f"{SERVICE_KILL_SWITCH} off")
        rt.gateway.set_kill_switch(on, by=who)
        await rt.async_save_state()
        rt.notify()

    async def set_mode(call: ServiceCall) -> None:
        rt = runtime()
        execute = call.data["mode"] == "execute"
        if execute:
            await _require_admin(hass, call, f"{SERVICE_SET_MODE} execute")
        rt.gateway.set_execute(execute)
        await rt.async_save_state()
        rt.notify()

    async def status(_: ServiceCall) -> ServiceResponse:
        return runtime().status()

    async def environment(call: ServiceCall) -> ServiceResponse:
        rt = runtime()
        if rt.environment is None:
            msg = "No air-quality entities are set in HGA NEW."
            raise HomeAssistantError(msg)
        decision = await rt.environment.async_evaluate(act=call.data["act"])
        return decision.as_dict()

    async def rules(call: ServiceCall) -> ServiceResponse:
        rt = runtime()
        changes = call.data.get("set") or {}
        reset = bool(call.data.get("reset"))
        if changes or reset:
            who = await _require_admin(hass, call, SERVICE_RULES)
            merged = {} if reset else dict(rt.rules)
            merged.update(changes)
            try:
                policy = AirPolicy().with_values(merged)
            except (TypeError, ValueError) as err:
                msg = f"Rules not changed: {err}"
                raise HomeAssistantError(msg) from err
            rt.rules = merged
            if rt.environment is not None:
                rt.environment.policy = policy
            await rt.async_save_state()
            rt.audit.record(
                "rules_changed", agent="user", by=who, reset=reset, set=changes
            )
            remember_rules(
                rt.memory,
                policy,
                source=RULES_SOURCE if reset else f"korisnik {who} (hga_rules)",
            )
            if changes:
                rt.memory.remember(
                    "preference",
                    "Korisnik je promenio pravila: "
                    + ", ".join(f"{k}={v}" for k, v in changes.items()),
                    source=f"korisnik {who}",
                    tags=["rules", "correction"],
                    data={"set": changes},
                    confidence=1.0,
                )
            rt.notify()
        policy = rt.environment.policy if rt.environment else AirPolicy()
        return {
            "rules": policy.to_dict(),
            "changed_by_user": sorted(rt.rules),
            "source": RULES_SOURCE,
        }

    async def memory_service(call: ServiceCall) -> ServiceResponse:  # noqa: PLR0911, PLR0912
        rt = runtime()
        action = call.data["action"]
        if action == "recall":
            items = rt.memory.recall(
                call.data.get("query", ""),
                kind=call.data.get("kind"),
                tags=call.data.get("tags"),
                limit=call.data["limit"],
            )
            return {"items": [i.as_dict() for i in items], "counts": rt.memory.counts()}
        if action == "similar":
            found = rt.memory.similar(
                call.data.get("query", ""),
                kind=call.data.get("kind"),
                limit=call.data["limit"],
            )
            return {"items": [{"score": s, **i.as_dict()} for s, i in found]}
        if action == "house":
            if rt.knowledge is None:
                msg = "House knowledge is not running."
                raise HomeAssistantError(msg)
            q = call.data.get("query", "")
            if q.startswith(
                (
                    "light.",
                    "sensor.",
                    "fan.",
                    "climate.",
                    "humidifier.",
                    "switch.",
                    "media_player.",
                    "binary_sensor.",
                    "input_",
                )
            ):
                return {
                    "entity": q,
                    "room": rt.knowledge.room_of(q),
                    "relations": rt.knowledge.related(q),
                }
            return {"room": q, "entities": rt.knowledge.entities_in(q)}
        who = await _require_admin(hass, call, f"{SERVICE_MEMORY} {action}")
        if action in ("search_archive", "reactivate"):
            return await _archive_action(hass, rt.memory, call)
        if action == "consolidate":
            n = rt.ledger.consolidate() if rt.ledger else 0
            moved = rt.working.promote(rt.memory)
            return {"learned_facts": n, "promoted": moved, "counts": rt.memory.counts()}
        if action == "feedback":
            text = call.data.get("text")
            if not text or rt.ledger is None:
                msg = "feedback needs text"
                raise HomeAssistantError(msg)
            rt.ledger.record_feedback(text, by=who)
            return {"counts": rt.memory.counts()}
        if action == "remember":
            text = call.data.get("text")
            if not text:
                msg = "remember needs text"
                raise HomeAssistantError(msg)
            try:
                item = rt.memory.remember(
                    call.data.get("kind", "semantic"),
                    text,
                    source=f"korisnik {who}",
                    tags=call.data.get("tags"),
                    confidence=1.0,
                )
            except ValueError as err:
                raise HomeAssistantError(str(err)) from err
            return {"item": item.as_dict()}
        if action == "forget":
            mid = call.data.get("id", "")
            if not (rt.memory.forget(mid) or await rt.memory.async_withdraw(mid)):
                msg = "No memory with that id."
                raise HomeAssistantError(msg)
            return {"forgotten": call.data["id"]}
        return {"counts": rt.memory.counts()}

    async def music(call: ServiceCall) -> ServiceResponse:
        rt = runtime()
        if rt.music is None:
            msg = "The music assistant is not running."
            raise HomeAssistantError(msg)
        reply = await rt.music.handle(call.data["text"])
        rt.notify()
        return {
            "reply": reply.text,
            "ok": reply.ok,
            "action": reply.action,
            "asked": reply.asked,
            "data": reply.data,
        }

    async def music_status(_: ServiceCall) -> ServiceResponse:
        rt = runtime()
        if rt.music_monitor is None:
            msg = "The music assistant is not running."
            raise HomeAssistantError(msg)
        return rt.music_monitor.status()

    async def music_search(call: ServiceCall) -> ServiceResponse:
        rt = runtime()
        if rt.music_adapter is None:
            msg = "The music assistant is not running."
            raise HomeAssistantError(msg)
        try:
            items = await rt.music_adapter.search(
                call.data["query"],
                call.data.get("types")
                or ["artist", "album", "track", "playlist", "radio"],
                library_only=call.data["library_only"],
                limit=call.data["limit"],
            )
        except MusicAssistantError as err:
            raise HomeAssistantError(str(err)) from err
        return {
            "items": [i.as_dict() for i in items],
            "providers": sorted({i.provider for i in items}),
        }

    async def brain(call: ServiceCall) -> ServiceResponse:
        rt = runtime()
        if rt.orchestrator is None:
            msg = "The orchestrator is not running."
            raise HomeAssistantError(msg)
        reply = await rt.orchestrator.handle_request(call.data["text"])
        return {
            "handled": reply.handled,
            "agent": reply.agent,
            "reply": reply.text,
            "ok": reply.ok,
            "asked": reply.asked,
            "data": reply.data,
            "agents": rt.orchestrator.status()["agents"],
        }

    async def plan_service(_: ServiceCall) -> ServiceResponse:
        rt = runtime()
        if rt.planner is None:
            msg = "Planning is not running."
            raise HomeAssistantError(msg)
        rt.planner.evaluate()
        return {**rt.planner.status(), "advisory_only": True}

    async def quality_service(call: ServiceCall) -> ServiceResponse:
        rt = runtime()
        hours = float(call.data.get("hours", 24))
        report = quality.build_report(rt, hours)
        if call.data.get("history"):
            report["history"] = [
                {"day": i.data.get("day"), **i.data.get("summary", {})}
                for i in sorted(
                    rt.memory.peek(["quality"]), key=lambda x: str(x.data.get("day"))
                )
            ]
        return report

    async def backup_service(call: ServiceCall) -> ServiceResponse:
        rt = runtime()
        who = await _require_admin(hass, call, SERVICE_MEMORY_BACKUP)
        if rt.backup is None:
            msg = "The memory backup is not running."
            raise HomeAssistantError(msg)
        try:
            result = await rt.backup()
        except OSError as err:
            msg = f"The backup could not be written: {err}"
            raise HomeAssistantError(msg) from err
        rt.audit.record(
            "memory_backup", by=who, items=result["items"], file=result["file"]
        )
        return result

    async def news_service(_: ServiceCall) -> ServiceResponse:
        rt = runtime()
        if rt.news is None:
            msg = "The news agent is not running."
            raise HomeAssistantError(msg)
        reply = await rt.news.headlines()
        return {"ok": reply.ok, "text": reply.text, **reply.data}

    async def report_preview_service(_: ServiceCall) -> ServiceResponse:
        rt = runtime()
        if rt.reporter is None:
            msg = "The daily report is not running."
            raise HomeAssistantError(msg)
        return {
            "text": rt.reporter.preview(dt_util.now()),
            **rt.reporter.status(),
            "sends_nothing": True,
        }

    async def refs_service(_: ServiceCall) -> ServiceResponse:
        found = broken_refs.scan(hass)
        return {"broken": len(found), "items": found, "reads_only": True}

    async def night_service(call: ServiceCall) -> ServiceResponse:
        rt = runtime()
        if rt.night is None:
            msg = "The night mode is not running."
            raise HomeAssistantError(msg)
        action = call.data.get("action", "status")
        if action == "start":
            await _require_admin(hass, call, SERVICE_NIGHT)
            ok, text, res = await rt.night.start()
            return {"ok": ok, "text": text, **res.as_dict()}
        if action == "end":
            who = await _require_admin(hass, call, SERVICE_NIGHT)
            return {"ended": rt.night.end(f"ended by {who}"), **rt.night.status()}
        return rt.night.status()

    async def tv_app_service(call: ServiceCall) -> ServiceResponse:
        await _require_admin(hass, call, SERVICE_TV_APP)
        session = async_get_clientsession(hass)
        host = call.data["host"]
        if call.data["action"] == "info":
            return {"answers": [await tvapp.info(session, host)]}
        answers = [
            await tvapp.launch(session, host, app_id)
            for app_id in call.data.get("app_ids", [])
        ]
        return {"answers": answers}

    async def mcp_service(call: ServiceCall) -> ServiceResponse:
        rt = runtime()
        if rt.mcp is None:
            msg = "The MCP manager is not running."
            raise HomeAssistantError(msg)
        action = call.data["action"]
        if action in {"allow", "disallow"}:
            who = await _require_admin(hass, call, f"{SERVICE_MCP} {action}")
            server, tool = call.data.get("server", ""), call.data.get("tool", "")
            if not server or not tool:
                msg = "server and tool are required."
                raise HomeAssistantError(msg)
            rt.mcp.set_allowed(server, tool, allowed=action == "allow")
            rt.audit.record("mcp_allow_by", by=who)
        try:
            servers = [s.as_dict() for s in await rt.mcp.servers()]
        except McpError as err:
            raise HomeAssistantError(str(err)) from err
        return {"servers": servers, **rt.mcp.status()}

    async def tasks_service(call: ServiceCall) -> ServiceResponse:  # noqa: PLR0911, PLR0912
        rt = runtime()
        eng = rt.tasks
        if eng is None:
            msg = "The task engine is not running."
            raise HomeAssistantError(msg)
        action = call.data["action"]
        if action == "list":
            rows = eng.queue.all()
            return {"tasks": [t.as_dict() for t in rows][-call.data["limit"] :]}
        if action == "get":
            task = eng.queue.get(call.data.get("id", ""))
            if task is None:
                msg = "No task with that id."
                raise HomeAssistantError(msg)
            return {"task": task.as_dict()}
        if action == "health":
            return eng.health()
        if action == "metrics":
            return eng.metrics()
        if action == "incidents":
            return eng.incidents.status()
        if action == "status":
            return eng.status()
        who = await _require_admin(hass, call, f"{SERVICE_TASKS} {action}")
        try:
            if action == "add":
                task = eng.add(
                    call.data.get("kind", ""),
                    call.data.get("payload") or {},
                    priority=call.data["priority"],
                    depends_on=list(call.data.get("depends_on") or []),
                    source=f"user:{who}",
                )
                return {"task": task.as_dict()}
            if action == "schedule":
                s = eng.schedule(
                    call.data.get("name", ""),
                    call.data.get("every_s", 0),
                    call.data.get("kind", ""),
                    call.data.get("payload") or {},
                )
                return {
                    "schedule": {"name": s.name, "every_s": s.every_s, "kind": s.kind}
                }
        except ValueError as err:
            raise HomeAssistantError(str(err)) from err
        if action == "selftest":
            try:
                report = await eng.selftest(call.data.get("name") or "w0")
            except ValueError as err:
                raise HomeAssistantError(str(err)) from err
            rt.audit.record("tasks_selftest", by=who, **report)
            return report
        if action == "cancel":
            return {"cancelled": eng.queue.cancel(call.data.get("id", ""))}
        if action == "unschedule":
            return {"removed": eng.unschedule(call.data.get("name", ""))}
        return {"resolved": eng.incidents.resolve(call.data.get("key", ""))}

    async def health_service(call: ServiceCall) -> ServiceResponse:
        rt = runtime()
        sup = rt.health
        if sup is None:
            msg = "The health supervisor is not running."
            raise HomeAssistantError(msg)
        action = call.data["action"]
        if action == "status":
            return sup.report()
        if action == "history":
            return {"history": sup.recent(call.data["limit"])}
        if action == "check":
            return await sup.run_once()
        who = await _require_admin(hass, call, f"{SERVICE_HEALTH} {action}")
        if action == "grace":
            mode = call.data.get("mode")
            if mode not in GRACE_MODES:
                msg = "mode must be off, shadow or enforce."
                raise HomeAssistantError(msg)
            sup.grace_mode = mode
            rt.grace_mode = mode
            await rt.async_save_state()
            rt.audit.record("health_grace_mode", mode=mode, by=who)
            return {"grace_mode": mode}
        try:
            return await sup.recover(call.data.get("component", ""))
        except KeyError as err:
            raise HomeAssistantError(str(err.args[0])) from err

    async def shadow_service(call: ServiceCall) -> ServiceResponse:
        rt = runtime()
        sh = rt.shadow
        if sh is None:
            msg = "The shadow checks are not running."
            raise HomeAssistantError(msg)
        action = call.data["action"]
        if action == "status":
            return sh.summary()
        who = await _require_admin(hass, call, f"{SERVICE_SHADOW} {action}")
        try:
            sh.set_mode(call.data.get("origin", "*"), call.data.get("mode", ""))
        except ValueError as err:
            raise HomeAssistantError(str(err)) from err
        await rt.async_save_state()
        rt.audit.record(
            "shadow_mode",
            origin=call.data.get("origin", "*"),
            mode=call.data.get("mode"),
            by=who,
        )
        return sh.summary()

    async def logic_service(call: ServiceCall) -> ServiceResponse:
        rt = runtime()
        eng = rt.logic
        if eng is None:
            msg = "The logic engine is not running."
            raise HomeAssistantError(msg)
        action = call.data["action"]
        if action == "status":
            return eng.status()
        if action == "explain":
            rule = call.data.get("rule", "")
            return {"rule": rule, "decision": eng.explain(rule)}
        if action == "context":
            eid = call.data.get("entity_id", "")
            infos = automations_for(hass, eid, now=time.time())
            return {
                "entity_id": eid,
                "automations": [i.as_dict() for i in infos],
                "enabled": [i.entity_id for i in infos if i.enabled],
            }
        if action == "proposals":
            return {"proposals": eng.proposals()}
        if action == "climate":
            if rt.climate_logic is None:
                msg = "The climate logic is not running."
                raise HomeAssistantError(msg)
            return rt.climate_logic.status()
        who = await _require_admin(hass, call, f"{SERVICE_LOGIC} {action}")
        try:
            eng.set_mode(call.data.get("mode", ""))
        except ValueError as err:
            raise HomeAssistantError(str(err)) from err
        rt.audit.record("logic_mode", mode=eng.mode, by=who)
        return eng.status()

    async def opencode_models(_: ServiceCall) -> ServiceResponse:
        rt = runtime()
        try:
            models = await rt.client.list_models()
        except ProviderError as err:
            msg = f"OpenCode did not list its models: {err}"
            raise HomeAssistantError(msg) from err
        return {"models": models}

    reg(
        SERVICE_ICEMAN_RUN,
        iceman_run,
        vol.Schema(
            {
                vol.Required("goal"): vol.All(cv.string, vol.Length(min=1, max=2000)),
                vol.Required("entity_id"): vol.All(
                    cv.entity_ids, vol.Length(min=1, max=20)
                ),
                vol.Optional("language"): vol.In(["sr", "en"]),
                vol.Optional("notes", default=[]): vol.All(
                    cv.ensure_list, [vol.All(cv.string, vol.Length(max=500))]
                ),
            }
        ),
        SupportsResponse.OPTIONAL,
    )
    reg(
        SERVICE_SCENE,
        scene,
        vol.Schema(
            {
                vol.Optional("action", default="apply"): vol.In(["apply", "restore"]),
                vol.Optional("request", default=""): vol.All(
                    cv.string, vol.Length(max=500)
                ),
                vol.Optional("entity_id"): vol.All(
                    cv.entity_ids, vol.Length(min=1, max=20)
                ),
                vol.Optional("language"): vol.In(["sr", "en"]),
            }
        ),
        SupportsResponse.OPTIONAL,
    )
    reg(
        SERVICE_APPROVE,
        approve,
        vol.Schema({vol.Required("call_id"): cv.string}),
        SupportsResponse.OPTIONAL,
    )
    reg(SERVICE_REJECT, reject, vol.Schema({vol.Required("call_id"): cv.string}))
    reg(SERVICE_KILL_SWITCH, kill_switch, vol.Schema({vol.Required("on"): cv.boolean}))
    reg(
        SERVICE_SET_MODE,
        set_mode,
        vol.Schema({vol.Required("mode"): vol.In(["observe", "execute"])}),
    )
    reg(SERVICE_STATUS, status, vol.Schema({}), SupportsResponse.ONLY)
    reg(
        SERVICE_ENVIRONMENT,
        environment,
        vol.Schema({vol.Optional("act", default=False): cv.boolean}),
        SupportsResponse.ONLY,
    )
    reg(
        SERVICE_RULES,
        rules,
        vol.Schema(
            {
                vol.Optional("set"): vol.Schema({cv.string: object}),
                vol.Optional("reset", default=False): cv.boolean,
            }
        ),
        SupportsResponse.OPTIONAL,
    )
    reg(
        SERVICE_MEMORY,
        memory_service,
        vol.Schema(
            {
                vol.Required("action"): vol.In(
                    [
                        "recall",
                        "remember",
                        "forget",
                        "counts",
                        "similar",
                        "house",
                        "consolidate",
                        "feedback",
                        "search_archive",
                        "reactivate",
                    ]
                ),
                vol.Optional("include_forgotten", default=False): cv.boolean,
                vol.Optional("query", default=""): cv.string,
                vol.Optional("kind"): vol.In(list(KINDS)),
                vol.Optional("tags"): vol.All(cv.ensure_list, [cv.string]),
                vol.Optional("text"): vol.All(cv.string, vol.Length(max=500)),
                vol.Optional("id"): cv.string,
                vol.Optional("limit", default=10): vol.All(
                    vol.Coerce(int), vol.Range(min=1, max=50)
                ),
            }
        ),
        SupportsResponse.OPTIONAL,
    )
    reg(
        SERVICE_MUSIC,
        music,
        vol.Schema({vol.Required("text"): vol.All(cv.string, vol.Length(max=300))}),
        SupportsResponse.ONLY,
    )
    reg(SERVICE_MUSIC_STATUS, music_status, vol.Schema({}), SupportsResponse.ONLY)
    reg(
        SERVICE_MUSIC_SEARCH,
        music_search,
        vol.Schema(
            {
                vol.Required("query"): vol.All(cv.string, vol.Length(min=1, max=100)),
                vol.Optional("types"): vol.All(
                    cv.ensure_list,
                    [vol.In(["artist", "album", "track", "playlist", "radio"])],
                ),
                vol.Optional("library_only", default=False): cv.boolean,
                vol.Optional("limit", default=5): vol.All(
                    vol.Coerce(int), vol.Range(min=1, max=25)
                ),
            }
        ),
        SupportsResponse.ONLY,
    )
    reg(
        SERVICE_BRAIN,
        brain,
        vol.Schema({vol.Required("text"): vol.All(cv.string, vol.Length(max=300))}),
        SupportsResponse.ONLY,
    )
    reg(
        SERVICE_MCP,
        mcp_service,
        vol.Schema(
            {
                vol.Required("action"): vol.In(["list", "allow", "disallow"]),
                vol.Optional("server"): cv.string,
                vol.Optional("tool"): cv.string,
            }
        ),
        SupportsResponse.ONLY,
    )
    reg(
        SERVICE_TASKS,
        tasks_service,
        vol.Schema(
            {
                vol.Required("action"): vol.In(
                    [
                        "add",
                        "list",
                        "get",
                        "cancel",
                        "schedule",
                        "unschedule",
                        "health",
                        "metrics",
                        "incidents",
                        "status",
                        "resolve",
                        "selftest",
                    ]
                ),
                vol.Optional("kind"): cv.string,
                vol.Optional("payload"): dict,
                vol.Optional("depends_on"): vol.All(cv.ensure_list, [cv.string]),
                vol.Optional("priority", default=5): vol.All(
                    vol.Coerce(int), vol.Range(min=1, max=9)
                ),
                vol.Optional("id"): cv.string,
                vol.Optional("name"): cv.string,
                vol.Optional("every_s"): vol.All(vol.Coerce(float), vol.Range(min=10)),
                vol.Optional("key"): cv.string,
                vol.Optional("limit", default=20): vol.All(
                    vol.Coerce(int), vol.Range(min=1, max=200)
                ),
            }
        ),
        SupportsResponse.ONLY,
    )
    reg(
        SERVICE_LOGIC,
        logic_service,
        vol.Schema(
            {
                vol.Required("action"): vol.In(
                    ["status", "explain", "context", "proposals", "climate", "mode"]
                ),
                vol.Optional("rule"): cv.string,
                vol.Optional("entity_id"): cv.entity_id,
                vol.Optional("mode"): vol.In(["off", "shadow"]),
            }
        ),
        SupportsResponse.ONLY,
    )
    reg(
        SERVICE_SHADOW,
        shadow_service,
        vol.Schema(
            {
                vol.Required("action"): vol.In(["status", "mode"]),
                vol.Optional("origin"): vol.In(["*", *shadow_mod.ORIGINS]),
                vol.Optional("mode"): vol.In(list(shadow_mod.MODES)),
            }
        ),
        SupportsResponse.ONLY,
    )
    reg(SERVICE_PLAN, plan_service, vol.Schema({}), SupportsResponse.ONLY)
    reg(SERVICE_MEMORY_BACKUP, backup_service, vol.Schema({}), SupportsResponse.ONLY)
    reg(SERVICE_NEWS, news_service, vol.Schema({}), SupportsResponse.ONLY)
    reg(SERVICE_REFS, refs_service, vol.Schema({}), SupportsResponse.ONLY)
    reg(
        SERVICE_NIGHT,
        night_service,
        vol.Schema(
            {
                vol.Optional("action", default="status"): vol.In(
                    ["status", "start", "end"]
                )
            }
        ),
        SupportsResponse.ONLY,
    )
    reg(
        SERVICE_TV_APP,
        tv_app_service,
        vol.Schema(
            {
                vol.Required("host"): str,
                vol.Optional("action", default="info"): vol.In(["info", "launch"]),
                vol.Optional("app_ids", default=[]): [str],
            }
        ),
        SupportsResponse.ONLY,
    )
    reg(
        SERVICE_REPORT_PREVIEW,
        report_preview_service,
        vol.Schema({}),
        SupportsResponse.ONLY,
    )
    reg(
        SERVICE_QUALITY,
        quality_service,
        vol.Schema(
            {
                vol.Optional("hours", default=24): vol.All(
                    vol.Coerce(float), vol.Range(min=1, max=168)
                ),
                vol.Optional("history", default=False): bool,
            }
        ),
        SupportsResponse.ONLY,
    )
    reg(
        SERVICE_HEALTH,
        health_service,
        vol.Schema(
            {
                vol.Required("action"): vol.In(
                    ["status", "check", "history", "recover", "grace"]
                ),
                vol.Optional("component"): cv.string,
                vol.Optional("mode"): vol.In(["off", "shadow", "enforce"]),
                vol.Optional("limit", default=20): vol.All(
                    vol.Coerce(int), vol.Range(min=1, max=100)
                ),
            }
        ),
        SupportsResponse.ONLY,
    )

    async def opencode_probe(call: ServiceCall) -> ServiceResponse:
        rt = runtime()
        models = list(call.data.get("models") or [])
        if not models:
            try:
                listed = await rt.client.list_models()
            except ProviderError as err:
                msg = f"OpenCode did not list its models: {err}"
                raise HomeAssistantError(msg) from err
            models = [
                m["model"]
                for m in listed
                if m.get("free") and m.get("enabled") and "/" in str(m.get("model"))
            ]
        return {"results": await probe_models(rt.client, models[:PROBE_MAX_MODELS])}

    reg(
        SERVICE_OPENCODE_MODELS,
        opencode_models,
        vol.Schema({}),
        SupportsResponse.ONLY,
    )
    reg(
        SERVICE_OPENCODE_PROBE,
        opencode_probe,
        vol.Schema(
            {
                vol.Optional("models", default=[]): vol.All(
                    cv.ensure_list, [cv.string], vol.Length(max=PROBE_MAX_MODELS)
                ),
            }
        ),
        SupportsResponse.ONLY,
    )

    async def ai_selftest(call: ServiceCall) -> ServiceResponse:
        rt = runtime()
        if rt.selftest_task is not None and not rt.selftest_task.done():
            return {"running": True}
        models = list(call.data.get("models") or []) or default_models(rt.router)
        only = list(call.data.get("cases") or []) or None
        # Free-tier guard: a run asks every model dozens of questions.
        now = time.monotonic()
        rt.selftest_runs = [t for t in rt.selftest_runs if now - t < SELFTEST_WINDOW_S]
        if len(rt.selftest_runs) >= SELFTEST_MAX_RUNS and not call.data.get("force"):
            return {
                "refused": f"{SELFTEST_MAX_RUNS} runs in the last 24 h already; "
                "free limits are for the house. Pass force: true to run anyway."
            }
        paused = [m for m in models if not rt.router.quota.can_use(m)[0]]
        models = [m for m in models if m not in paused]
        if not models:
            return {"refused": "every model is paused or in cooldown", "paused": paused}
        rt.selftest_runs.append(now)
        rt.selftest = {"running": True, "models": models, "skipped_paused": paused}

        async def _go() -> None:
            try:
                rt.selftest = await run_selftest(rt.router, models, only)
            except Exception as err:  # noqa: BLE001  the test must never break HGA
                rt.selftest = {"error": f"{type(err).__name__}: {err}"[:200]}

        rt.selftest_task = hass.async_create_background_task(_go(), "hga ai selftest")
        return {"started": True, "models": models, "skipped_paused": paused}

    reg(
        SERVICE_AI_SELFTEST,
        ai_selftest,
        vol.Schema(
            {
                vol.Optional("models", default=[]): vol.All(
                    cv.ensure_list, [cv.string], vol.Length(max=8)
                ),
                vol.Optional("cases", default=[]): vol.All(
                    cv.ensure_list, [cv.string], vol.Length(max=20)
                ),
                vol.Optional("force", default=False): cv.boolean,
            }
        ),
        SupportsResponse.ONLY,
    )
