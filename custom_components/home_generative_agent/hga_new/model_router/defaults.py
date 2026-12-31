"""
Default model table and OpenRouter free-model discovery.

Primary models are OpenCode's free ``iceman-free`` and ``big-pickle``, reached
through the OpenCode app (the only client OpenCode allows for its free tier).
Gemini, Groq and OpenRouter are optional reserves and are OFF by default (the
user's choice, 2026-12-09); they are routed only when explicitly enabled.
Model ids and limits are defaults, not promises: free periods
end and ids change, so every value can be overridden in configuration and the
provider's model list is checked at startup (``ModelRouter.apply_model_list``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .router import ModelSpec, TaskProfile

if TYPE_CHECKING:
    from .adapters import ModelInfo

ALL = frozenset(TaskProfile)
TEXT_ONLY = frozenset(TaskProfile) - {TaskProfile.TOOL_CALLING}

OPENCODE_PROVIDER = "opencode"
ZEN_PICKLE = "opencode/big-pickle"
ZEN_GROUP = "opencode-zen"
# Added to OpenCode's priorities when free-tier providers are configured, so
# they answer first and OpenCode (nearly unlimited tokens) is the last resort.
OPENCODE_LAST_SHIFT = 100

DEFAULT_SPECS: list[dict[str, Any]] = [
    # OpenCode sessions for these run without tools: the agent asks for a
    # JSON action plan instead (ICEMAN protocol), so supports_tools=False and
    # TOOL_CALLING is not listed. TOOL_CALLING requests go to the reserves.
    {
        "provider": OPENCODE_PROVIDER,
        "model": "iceman-free",
        "profiles": TEXT_ONLY,
        "priority": 0,
        "context_window": 262_144,
        "supports_tools": False,
        "timeout_s": 180.0,
    },
    {
        "provider": OPENCODE_PROVIDER,
        "model": "big-pickle",
        "profiles": TEXT_ONLY,
        "priority": 1,
        "context_window": 200_000,
        "supports_tools": False,
        "timeout_s": 180.0,
    },
]

# Optional reserves. OFF by default (the user chose OpenCode's free models
# only); they are routed only when listed in ``reserve_providers``.
RESERVE_SPECS: list[dict[str, Any]] = [
    {
        "provider": "gemini",
        "model": "gemini-3.5-flash-lite",
        "profiles": ALL,
        "priority": 10,
        "supports_tools": True,
        "rpm": 10,
    },
    {
        "provider": "groq",
        "model": "openai/gpt-oss-120b",
        "profiles": ALL,
        "priority": 11,
        "supports_tools": True,
        "rpm": 25,
    },
    {
        "provider": "groq",
        "model": "qwen/qwen3-32b",
        "profiles": frozenset(
            {TaskProfile.FAST, TaskProfile.CLASSIFY, TaskProfile.SUMMARIZE}
        ),
        "priority": 12,
        "rpm": 25,
    },
]


def build_specs(
    enabled_providers: set[str],
    overrides: list[dict[str, Any]] | None = None,
    *,
    reserve_providers: set[str] | None = None,
    reserves_first: bool = False,
) -> list[ModelSpec]:
    """
    Return specs for enabled providers; ``overrides`` replace by key.

    Reserve rows (Gemini, Groq) are added only for providers named in
    ``reserve_providers`` — none by default. With ``reserves_first`` and at
    least one reserve, OpenCode's models go after them (last resort).
    """
    reserves = reserve_providers or set()
    rows: dict[str, dict[str, Any]] = {
        f"{r['provider']}/{r['model']}": dict(r) for r in DEFAULT_SPECS
    }
    for r in RESERVE_SPECS:
        if r["provider"] in reserves:
            rows[f"{r['provider']}/{r['model']}"] = dict(r)
    for row in overrides or []:
        key = f"{row['provider']}/{row['model']}"
        rows[key] = {**rows.get(key, {}), **row}
    specs: list[ModelSpec] = []
    for row in rows.values():
        if row["provider"] not in enabled_providers:
            continue
        profiles = row.get("profiles", ALL)
        priority = int(row.get("priority", 100))
        if reserves_first and reserves and row["provider"] == OPENCODE_PROVIDER:
            priority += OPENCODE_LAST_SHIFT
        specs.append(
            ModelSpec(
                provider=row["provider"],
                model=row["model"],
                profiles=frozenset(TaskProfile(p) for p in profiles),
                priority=priority,
                context_window=row.get("context_window"),
                supports_tools=row.get("supports_tools"),
                rpm=row.get("rpm"),
                rpd=row.get("rpd"),
                max_request_tokens=row.get("max_request_tokens"),
                timeout_s=float(row.get("timeout_s", 60.0)),
            )
        )
    return specs


FREELLMAPI_PRIORITY = 5  # before the direct reserves (10 and up)
_QUICK_PROFILES = frozenset(
    {
        TaskProfile.FAST,
        TaskProfile.CLASSIFY,
        TaskProfile.SUMMARIZE,
        TaskProfile.TOOL_CALLING,
    }
)
_PLANNING_PROFILES = frozenset({TaskProfile.PLAN, TaskProfile.REASONING})


def freellmapi_specs(plan_model: str, quick_model: str = "auto") -> list[ModelSpec]:
    """
    Return the FreeLLMAPI models: one for quick answers, one for planning.

    The user's own router picks the real model behind each name. Planning may
    take a long time with a strong model, so it gets a long timeout; quick
    answers must be fast, so they get a short one. With one name for both, a
    single model serves every profile.
    """
    if plan_model == quick_model:
        return [
            ModelSpec(
                provider="freellmapi",
                model=quick_model,
                profiles=ALL,
                priority=FREELLMAPI_PRIORITY,
                supports_tools=True,
                timeout_s=120.0,
            )
        ]
    return [
        ModelSpec(
            provider="freellmapi",
            model=quick_model,
            profiles=_QUICK_PROFILES,
            priority=FREELLMAPI_PRIORITY,
            supports_tools=True,
            timeout_s=30.0,
        ),
        ModelSpec(
            provider="freellmapi",
            model=plan_model,
            profiles=_PLANNING_PROFILES,
            priority=FREELLMAPI_PRIORITY,
            supports_tools=True,
            timeout_s=150.0,
        ),
    ]


# OVHcloud AI Endpoints: open access without an account, two requests a minute
# for each model, run in France, prompts not stored. Best first.
OVH_PROVIDER = "ovh"
OVH_BASE_URL = "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1"
OVH_RPM = 2
OVH_FIRST = 3
OVH_MODELS = (
    "gpt-oss-120b",
    "Qwen3.8-27B",
    "DeepSeek-V4.1-Flash-1017",
    "Qwen3.5-397B-A17B",
    "Mistral-Small-3.2-24B-Instruct-2506",
    "Meta-Llama-3_3-70B-Instruct",
)


def ovh_specs(*, base_priority: int = 0) -> list[ModelSpec]:
    """Return OVHcloud's open models; each has its own small allowance."""
    return [
        ModelSpec(
            provider=OVH_PROVIDER,
            model=model,
            # The first three answer before the other providers, the rest after.
            priority=base_priority + n + (0 if n < OVH_FIRST else 10),
            profiles=TEXT_ONLY,
            supports_tools=False,
            rpm=OVH_RPM,
            timeout_s=45.0,
        )
        for n, model in enumerate(OVH_MODELS)
    ]


def opencode_free_specs(
    listed: list[dict[str, Any]], *, base_priority: int = 120
) -> list[ModelSpec]:
    """
    Turn the OpenCode app's list into specs for its free models.

    Only OpenCode Zen's own free models (named ``-free``, and ``big-pickle``):
    other providers in the app may belong to a paid plan even when no price is
    shown. They share one free allowance, so when it is used up all rest.
    """
    ids = [
        str(m.get("model"))
        for m in listed
        if m.get("enabled") is not False
        and str(m.get("model")).startswith("opencode/")
        and (str(m.get("model")).endswith("-free") or m["model"] == ZEN_PICKLE)
    ]
    quick = ("flash", "lightning")
    ids.sort(key=lambda i: (not any(q in i for q in quick), i))
    return [
        ModelSpec(
            provider=OPENCODE_PROVIDER,
            model=model,
            profiles=TEXT_ONLY,
            priority=base_priority + n,
            supports_tools=False,
            timeout_s=60.0,
            limit_group=ZEN_GROUP,
        )
        for n, model in enumerate(ids)
    ]


def openrouter_free_specs(
    models: list[ModelInfo], *, limit: int = 5, base_priority: int = 20
) -> list[ModelSpec]:
    """
    Turn OpenRouter's list into specs for its free models.

    A model counts as free only when its id ends in ``:free`` and its pricing
    is zero. Tool-capable, then larger-context models go first.
    """
    free = [m for m in models if m.model_id.endswith(":free") and m.free is not False]
    free.sort(key=lambda m: (not m.supports_tools, -(m.context_window or 0)))
    specs: list[ModelSpec] = []
    for i, info in enumerate(free[:limit]):
        profiles = ALL if info.supports_tools else TEXT_ONLY
        specs.append(
            ModelSpec(
                provider="openrouter",
                model=info.model_id,
                profiles=profiles,
                priority=base_priority + i,
                context_window=info.context_window,
                supports_tools=info.supports_tools,
                # OpenRouter's documented free-model limit is per minute and
                # per day; keep defaults conservative, adjustable in config.
                rpm=15,
                rpd=45,
            )
        )
    return specs
