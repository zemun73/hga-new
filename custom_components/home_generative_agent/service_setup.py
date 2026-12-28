"""Integration service names, schemas and registration."""

from __future__ import annotations

import logging
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import aiofiles
import voluptuous as vol
from homeassistant.components.camera.const import DOMAIN as CAMERA_DOMAIN
from homeassistant.core import HomeAssistant, SupportsResponse
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import config_validation as cv
from homeassistant.helpers.target import (
    TargetSelection,
    async_extract_referenced_entity_ids,
)
from homeassistant.util import dt as dt_util
from ollama import ResponseError as OllamaResponseError

from custom_components.home_generative_agent.hga_new.shadow import (
    observe as shadow_observe,
)

from .agent.tools import VLMPromptOverrides, analyze_image
from .const import (
    CONF_VLM_PROMPT_EXTRA,
    CONF_VLM_RESPONSE_LANGUAGE,
    DOMAIN,
    RECOMMENDED_VLM_PROMPT_EXTRA,
    RECOMMENDED_VLM_RESPONSE_LANGUAGE,
    SENTINEL_AUTONOMY_LEVELS,
    SIGNAL_HGA_NEW_LATEST,
    SIGNAL_HGA_RECOGNIZED,
    VIDEO_ANALYZER_SNAPSHOT_ROOT,
)
from .core.fallback import (
    ProviderRefusedError,
)
from .core.utils import (
    dispatch_on_loop,
)
from .core.video_helpers import latest_target, publish_latest_atomic

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.auth.models import User
    from homeassistant.core import HomeAssistant, ServiceCall
    from homeassistant.helpers.typing import ConfigType

    from .core.runtime import HGAConfigEntry
    from .sentinel.network_inventory import NetworkInventory


LOGGER = logging.getLogger(__name__)

SERVICE_ENROLL_PERSON = "enroll_person"


SERVICE_GET_AUDIT_RECORDS = "get_audit_records"


SERVICE_GET_DISCOVERY_RECORDS = "get_discovery_records"


SERVICE_TRIGGER_SENTINEL_DISCOVERY = "trigger_sentinel_discovery"


SERVICE_PROMOTE_DISCOVERY_CANDIDATE = "promote_discovery_candidate"


SERVICE_GET_PROPOSAL_DRAFTS = "get_proposal_drafts"


SERVICE_PREVIEW_RULE_PROPOSAL = "preview_rule_proposal"


SERVICE_APPROVE_RULE_PROPOSAL = "approve_rule_proposal"


SERVICE_REJECT_RULE_PROPOSAL = "reject_rule_proposal"


SERVICE_GET_DYNAMIC_RULES = "get_dynamic_rules"


SERVICE_DEACTIVATE_DYNAMIC_RULE = "deactivate_dynamic_rule"


SERVICE_REACTIVATE_DYNAMIC_RULE = "reactivate_dynamic_rule"


SERVICE_PATCH_DYNAMIC_RULE = "patch_dynamic_rule"


SERVICE_SENTINEL_SET_AUTONOMY_LEVEL = "sentinel_set_autonomy_level"


SERVICE_SENTINEL_GET_BASELINES = "sentinel_get_baselines"


SERVICE_SENTINEL_RESET_BASELINE = "sentinel_reset_baseline"


SERVICE_SENTINEL_RESET_AUTH_INVENTORY = "sentinel_reset_auth_inventory"


SERVICE_RUN_NETWORK_AUDIT = "run_network_audit"


SERVICE_SENTINEL_GET_NETWORK_INVENTORY = "sentinel_get_network_inventory"


SERVICE_SENTINEL_TRUST_NETWORK_DEVICE = "sentinel_trust_network_device"


SERVICE_SENTINEL_UNTRUST_NETWORK_DEVICE = "sentinel_untrust_network_device"


SERVICE_SENTINEL_RESET_NETWORK_INVENTORY = "sentinel_reset_network_inventory"


SENTINEL_NETWORK_DEVICE_SCHEMA = vol.Schema(
    vol.All(
        vol.Schema(
            {
                # Registry devices (radio devices, and router clients joined
                # to one) or inventory keys (``router:<key>``) from
                # ``sentinel_get_network_inventory``; at least one of the two.
                vol.Optional("device_id"): vol.All(cv.ensure_list, [cv.string]),
                vol.Optional("device_key"): vol.All(cv.ensure_list, [cv.string]),
            }
        ),
        cv.has_at_least_one_key("device_id", "device_key"),
    )
)


ENROLL_SCHEMA = vol.Schema(
    {
        vol.Required("name"): cv.string,
        vol.Required("file_path"): cv.string,
    }
)


GET_AUDIT_SCHEMA = vol.Schema(
    {
        vol.Optional("limit", default=20): vol.Coerce(int),
    }
)


GET_DISCOVERY_SCHEMA = vol.Schema(
    {
        vol.Optional("limit", default=20): vol.Coerce(int),
    }
)


TRIGGER_DISCOVERY_SCHEMA = vol.Schema({})


PROMOTE_DISCOVERY_SCHEMA = vol.Schema(
    {
        vol.Required("candidate_id"): cv.string,
        vol.Optional("notes"): cv.string,
    }
)


GET_PROPOSAL_SCHEMA = vol.Schema(
    {
        vol.Optional("limit", default=50): vol.Coerce(int),
    }
)


PREVIEW_PROPOSAL_SCHEMA = vol.Schema(
    {
        vol.Required("candidate_id"): cv.string,
    }
)


REVIEW_PROPOSAL_SCHEMA = vol.Schema(
    {
        vol.Required("candidate_id"): cv.string,
        vol.Optional("notes"): cv.string,
    }
)


GET_DYNAMIC_RULES_SCHEMA = vol.Schema(
    {
        vol.Optional("limit", default=200): vol.Coerce(int),
    }
)


TOGGLE_DYNAMIC_RULE_SCHEMA = vol.Schema(
    {
        vol.Required("rule_id"): cv.string,
    }
)


PATCH_DYNAMIC_RULE_SCHEMA = vol.Schema(
    {
        vol.Required("rule_id"): cv.string,
        vol.Required("params"): dict,
    }
)


SET_AUTONOMY_LEVEL_SCHEMA = vol.Schema(
    {
        vol.Required("level"): vol.All(
            vol.Coerce(int), vol.In(SENTINEL_AUTONOMY_LEVELS)
        ),
        vol.Optional("pin"): cv.string,
    }
)


SENTINEL_GET_BASELINES_SCHEMA = vol.Schema({})


# An entity id, or a network counter id (``network.client.<key>.<figure>``)
# from the baseline step, which the reset must reach as well.
_ENTITY_ID_RE = r"^(?:[a-z_]+\.[a-z0-9_-]+|network\.[a-z0-9_.-]+)$"


SENTINEL_RESET_BASELINE_SCHEMA = vol.Schema(
    {
        vol.Optional("entity_id"): vol.All(
            cv.string,
            vol.Match(
                _ENTITY_ID_RE,
                msg="entity_id must match domain.object_id or a network.* counter",
            ),
        ),
    }
)


async def _async_require_admin(
    hass: HomeAssistant, call: ServiceCall, service: str
) -> User:
    """
    Return the calling admin user, or raise for anonymous and non-admin callers.

    Shared by the services that can weaken Sentinel (raising the autonomy
    level, resetting the auth inventory): both must refuse a stolen
    low-privilege session or an automation running as a non-admin user.
    """
    if not call.context.user_id:
        msg = f"{service} requires an authenticated user."
        raise HomeAssistantError(msg)
    user = await hass.auth.async_get_user(call.context.user_id)
    if user is None or not user.is_admin:
        msg = f"{service} is restricted to admin users."
        raise HomeAssistantError(msg)
    return user


def _register_network_inventory_services(
    hass: HomeAssistant, entry: HGAConfigEntry
) -> None:
    """Register the device-inventory services (read, trust, untrust, reset)."""

    def _inventory() -> NetworkInventory | None:
        return entry.runtime_data.network_inventory

    async def _handle_get(call: ServiceCall) -> dict[str, Any]:
        """Return every known radio device with its trust flag."""
        _ = call
        inventory = _inventory()
        if inventory is None:
            return {"status": "unavailable", "summary": None, "devices": []}
        return {
            "status": "ok",
            "summary": inventory.summary(),
            "devices": inventory.list_devices(),
        }

    def _make_trust_handler(
        service: str, *, trusted: bool
    ) -> Callable[[ServiceCall], Any]:
        async def _handle(call: ServiceCall) -> dict[str, Any]:
            """
            Set the trust flag on known devices.

            Admin-only: the flag records what the owner recognizes, and the
            audit report counts untrusted devices.
            """
            user = await _async_require_admin(hass, call, service)
            inventory = _inventory()
            if inventory is None:
                return {"status": "unavailable", "changed": []}
            changed = await inventory.async_set_trusted(
                [*call.data.get("device_id", []), *call.data.get("device_key", [])],
                trusted=trusted,
            )
            LOGGER.info(
                "Sentinel network inventory: user %s set trusted=%s on %d device(s).",
                user.name,
                trusted,
                len(changed),
            )
            return {"status": "ok", "changed": changed}

        return _handle

    async def _handle_reset(call: ServiceCall) -> dict[str, Any]:
        """
        Clear the device inventory; the next run bootstraps every source.

        Admin-only and logged, like the auth inventory reset: a reset makes
        every paired device known without alerting.
        """
        user = await _async_require_admin(
            hass, call, SERVICE_SENTINEL_RESET_NETWORK_INVENTORY
        )
        inventory = _inventory()
        if inventory is None:
            return {"status": "unavailable"}
        before = inventory.summary()
        LOGGER.warning(
            "Sentinel network inventory reset by user %s (%s): %d device(s) "
            "forgotten; the next run records paired devices without alerting.",
            user.name,
            user.id,
            before["device_count"],
        )
        if not await inventory.async_reset():
            msg = (
                "The device inventory was cleared in memory but its file could "
                "not be removed; it will come back after a restart."
            )
            raise HomeAssistantError(msg)
        return {"status": "ok", "cleared": before}

    _register_entry_service(
        hass,
        entry,
        SERVICE_SENTINEL_GET_NETWORK_INVENTORY,
        _handle_get,
        schema=vol.Schema({}),
        supports_response=SupportsResponse.ONLY,
    )
    for service, trusted in (
        (SERVICE_SENTINEL_TRUST_NETWORK_DEVICE, True),
        (SERVICE_SENTINEL_UNTRUST_NETWORK_DEVICE, False),
    ):
        _register_entry_service(
            hass,
            entry,
            service,
            _make_trust_handler(service, trusted=trusted),
            schema=SENTINEL_NETWORK_DEVICE_SCHEMA,
            supports_response=SupportsResponse.OPTIONAL,
        )
    _register_entry_service(
        hass,
        entry,
        SERVICE_SENTINEL_RESET_NETWORK_INVENTORY,
        _handle_reset,
        schema=vol.Schema({}),
        supports_response=SupportsResponse.ONLY,
    )


def _register_entry_service(  # noqa: PLR0913
    hass: HomeAssistant,
    entry: HGAConfigEntry,
    service: str,
    handler: Callable[[ServiceCall], Any],
    *,
    schema: vol.Schema | None = None,
    supports_response: SupportsResponse = SupportsResponse.NONE,
) -> None:
    """
    Register a domain service and remove it when this entry unloads.

    Service handlers close over this entry's ``runtime_data``, so leaving them
    registered after unload keeps a live API surface (`hga.*` service calls)
    reaching closed pools and stopped engines. Home Assistant also runs
    on-unload callbacks after a FAILED setup, so registering the removal here
    — immediately after the registration itself — covers every abort path and
    guarantees the remove always has a matching register.
    """
    hass.services.async_register(
        DOMAIN,
        service,
        handler,
        schema=schema,
        supports_response=supports_response,
    )
    entry.async_on_unload(partial(hass.services.async_remove, DOMAIN, service))


def _register_pack_services(hass: HomeAssistant, entry: HGAConfigEntry) -> None:
    """Register the weather services and the on-request pack installer."""
    from . import weather_intel  # noqa: PLC0415
    from .packs import async_install_packs  # noqa: PLC0415

    async def _refresh(_: ServiceCall) -> dict[str, Any]:
        return await weather_intel.async_refresh_warnings(hass)

    _register_entry_service(
        hass,
        entry,
        "weather_warnings_refresh",
        _refresh,
        supports_response=SupportsResponse.OPTIONAL,
    )
    _register_entry_service(
        hass,
        entry,
        "weather_warnings_simulate",
        weather_intel.async_simulate_warnings,
        schema=weather_intel.SIMULATE_SCHEMA,
        supports_response=SupportsResponse.ONLY,
    )
    _register_entry_service(
        hass,
        entry,
        "install_packs",
        partial(async_install_packs, hass),
        schema=vol.Schema({}),
        supports_response=SupportsResponse.OPTIONAL,
    )


def _register_services(hass: HomeAssistant, entry: HGAConfigEntry) -> None:  # noqa: PLR0915
    """Register integration services."""
    _register_pack_services(hass, entry)

    async def _handle_save_and_analyze_snapshot(  # noqa: PLR0915
        call: ServiceCall,
    ) -> None:
        """Capture a snapshot, analyze it, and publish 'latest' for targeted cameras."""
        # 1) Resolve Target selector (entity/device/area/label[/floor])
        # raw 'target:' from the service call (may be absent)
        raw_target: ConfigType = cast("ConfigType", call.data.get("target", {}))
        selector = TargetSelection(raw_target)
        refs = async_extract_referenced_entity_ids(hass, selector, expand_group=True)
        entity_ids = sorted(refs.referenced | refs.indirectly_referenced)

        # Back-compat: honor legacy data.entity_id if someone passed it
        legacy = call.data.get("entity_id")
        if isinstance(legacy, str):
            entity_ids.append(legacy)
        elif isinstance(legacy, list):
            entity_ids.extend(str(e) for e in legacy)

        # Keep only cameras
        entity_ids = [e for e in entity_ids if e.startswith("camera.")]
        if not entity_ids:
            msg = "Please target at least one camera entity."
            raise HomeAssistantError(msg)

        protect_minutes = int(call.data.get("protect_minutes", 30))

        # Access models from config entry runtime
        vision_model = entry.runtime_data.vision_model
        video_analyzer = entry.runtime_data.video_analyzer

        for camera_id in entity_ids:
            # 2) Compute destination and ensure directory exists
            dst = latest_target(Path(VIDEO_ANALYZER_SNAPSHOT_ROOT), camera_id)
            await hass.async_add_executor_job(
                partial(dst.parent.mkdir, parents=True, exist_ok=True)
            )

            # 3) Capture snapshot to a temp filename
            tmp_name = f"snapshot_{dt_util.utcnow().strftime('%Y%m%d_%H%M%S')}.jpg"
            tmp_path = dst.parent / tmp_name

            denied = await shadow_observe(
                hass, "camera", CAMERA_DOMAIN, "snapshot", camera_id
            )
            if denied is not None:
                msg = f"Snapshot blocked by the gateway: {denied}"
                raise HomeAssistantError(msg)
            await hass.services.async_call(
                CAMERA_DOMAIN,
                "snapshot",
                {"entity_id": camera_id, "filename": str(tmp_path)},
                blocking=True,
            )

            # 4) Read bytes for analysis
            try:
                async with aiofiles.open(tmp_path, "rb") as f:
                    img_bytes = await f.read()
            except OSError as err:
                msg = f"Failed to read snapshot {tmp_path}: {err}"
                raise HomeAssistantError(msg) from err

            # 5) Run AI analysis (summary) and face recognition if available.
            summary: str | None
            try:
                vlm_overrides = VLMPromptOverrides(
                    response_language=entry.runtime_data.options.get(
                        CONF_VLM_RESPONSE_LANGUAGE, RECOMMENDED_VLM_RESPONSE_LANGUAGE
                    ),
                    prompt_extra=entry.runtime_data.options.get(
                        CONF_VLM_PROMPT_EXTRA, RECOMMENDED_VLM_PROMPT_EXTRA
                    ),
                )
                summary = await analyze_image(
                    vision_model,
                    img_bytes,
                    None,
                    prev_text=None,
                    overrides=vlm_overrides,
                )
            except OllamaResponseError as err:
                msg = f"VLM analysis failed for {camera_id}: {err}"
                raise HomeAssistantError(msg) from err
            except ProviderRefusedError as err:
                # No provider was called (stalled, or every breaker open):
                # the snapshot is still published and announced, without a
                # summary, and the other cameras are still taken (#890).
                LOGGER.warning("VLM analysis skipped for %s: %s", camera_id, err)
                summary = None

            face_hits = await video_analyzer.recognize_faces(img_bytes, camera_id)
            people: list[str] = [hit.name for hit in face_hits]

            # 6) Publish to _latest atomically
            await publish_latest_atomic(hass, tmp_path, dst)

            # 7) Notify listeners (image entity + sensor + event)
            iso = dt_util.utcnow().isoformat()

            # Image entity (path update)
            dispatch_on_loop(hass, SIGNAL_HGA_NEW_LATEST, camera_id, str(dst))

            # Sensor + metadata (recognized + summary + timestamp + latest path)
            dispatch_on_loop(
                hass,
                SIGNAL_HGA_RECOGNIZED,
                camera_id,
                people,
                summary,
                iso,
                str(dst),
            )

            # Bus event for anything else listening, and a safety net for image entities
            hass.bus.async_fire(
                "hga_last_event_frame",
                {
                    "camera_id": camera_id,
                    "summary": summary,
                    "path": str(tmp_path),
                    "latest": str(dst),
                },
            )

            video_analyzer.protect_notify_image(dst, ttl_sec=protect_minutes * 60)

    # Register the service
    _register_entry_service(
        hass, entry, "save_and_analyze_snapshot", _handle_save_and_analyze_snapshot
    )
