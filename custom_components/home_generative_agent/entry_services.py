"""The services of a loaded entry: faces, audit records, rules and Sentinel."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote

import aiofiles
import httpx
import psycopg
import psycopg_pool
import voluptuous as vol
from homeassistant.components import media_source
from homeassistant.core import HomeAssistant, SupportsResponse
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.dispatcher import (
    async_dispatcher_send,
)
from homeassistant.helpers.httpx_client import get_async_client
from homeassistant.helpers.network import get_url
from homeassistant.util import dt as dt_util

from .const import (
    ENROLL_ADMIN_ONLY_MESSAGE,
    NO_DATABASE_ENROLL_MESSAGE,
    SIGNAL_SENTINEL_RUN_COMPLETE,
)
from .proposal_services import (
    _approve_rule_proposal,
    _preview_rule_proposal,
    _promote_discovery_candidate,
    _trigger_sentinel_discovery,
)
from .sentinel.discovery_semantic import (
    candidate_semantic_key,
    rule_key_covers_candidate_key,
    rule_semantic_key,
)
from .sentinel.network_audit import empty_report as empty_network_audit_report
from .sentinel.proposal_templates import explain_normalize_candidate
from .service_setup import (
    ENROLL_SCHEMA,
    GET_AUDIT_SCHEMA,
    GET_DISCOVERY_SCHEMA,
    GET_DYNAMIC_RULES_SCHEMA,
    GET_PROPOSAL_SCHEMA,
    PATCH_DYNAMIC_RULE_SCHEMA,
    PREVIEW_PROPOSAL_SCHEMA,
    PROMOTE_DISCOVERY_SCHEMA,
    REVIEW_PROPOSAL_SCHEMA,
    SENTINEL_GET_BASELINES_SCHEMA,
    SENTINEL_RESET_BASELINE_SCHEMA,
    SERVICE_APPROVE_RULE_PROPOSAL,
    SERVICE_DEACTIVATE_DYNAMIC_RULE,
    SERVICE_ENROLL_PERSON,
    SERVICE_GET_AUDIT_RECORDS,
    SERVICE_GET_DISCOVERY_RECORDS,
    SERVICE_GET_DYNAMIC_RULES,
    SERVICE_GET_PROPOSAL_DRAFTS,
    SERVICE_PATCH_DYNAMIC_RULE,
    SERVICE_PREVIEW_RULE_PROPOSAL,
    SERVICE_PROMOTE_DISCOVERY_CANDIDATE,
    SERVICE_REACTIVATE_DYNAMIC_RULE,
    SERVICE_REJECT_RULE_PROPOSAL,
    SERVICE_RUN_NETWORK_AUDIT,
    SERVICE_SENTINEL_GET_BASELINES,
    SERVICE_SENTINEL_RESET_AUTH_INVENTORY,
    SERVICE_SENTINEL_RESET_BASELINE,
    SERVICE_SENTINEL_SET_AUTONOMY_LEVEL,
    SERVICE_TRIGGER_SENTINEL_DISCOVERY,
    SET_AUTONOMY_LEVEL_SCHEMA,
    TOGGLE_DYNAMIC_RULE_SCHEMA,
    TRIGGER_DISCOVERY_SCHEMA,
    _async_require_admin,
    _register_entry_service,
    _register_network_inventory_services,
)

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant, ServiceCall

    from .core.person_gallery import PersonGalleryDAO
    from .core.runtime import HGAConfigEntry

from .migration import (  # noqa: F401 - part of the package's names
    async_migrate_entry,
)
from .proposal_services import (  # noqa: F401 - part of the package's names
    _covered_builtin_rule_for_candidate,
)
from .service_setup import (  # noqa: F401 - part of the package's names
    SENTINEL_NETWORK_DEVICE_SCHEMA,
)

LOGGER = logging.getLogger(__name__)

_SERVICE_RESPONSE_ONLY = SupportsResponse.ONLY


async def _read_enroll_image_bytes(hass: HomeAssistant, file_ref: str) -> bytes:
    if media_source.is_media_source_id(file_ref):
        if file_ref.startswith("media-source://media_source/local/"):
            relative = unquote(file_ref.split("/local/", 1)[1])
            local_path = Path(hass.config.path("media", relative))
            async with aiofiles.open(local_path, "rb") as f:
                return await f.read()

        media = await media_source.async_resolve_media(hass, file_ref, None)
        url = media.url
        if url.startswith("/"):
            url = f"{get_url(hass)}{url}"
        client = get_async_client(hass)
        response = await client.get(url)
        response.raise_for_status()
        return await response.aread()

    async with aiofiles.open(file_ref, "rb") as f:
        return await f.read()


def register_entry_services(  # noqa: C901, PLR0915
    hass: HomeAssistant,
    entry: HGAConfigEntry,
) -> None:
    """Register what a loaded entry offers; all of it goes away on unload."""

    async def _handle_enroll_person(call: ServiceCall) -> None:
        name: str = call.data["name"]
        file_path: str = call.data["file_path"]

        # Like the upload endpoint: an enrolled face is trusted by
        # recognition, so only an administrator may add one. Checked before
        # anything else, so a refused caller learns nothing about the setup.
        # A call with no user (an automation started by a trigger) passes, as
        # with Home Assistant's own admin services: only an admin can write one.
        if call.context.user_id:
            user = await hass.auth.async_get_user(call.context.user_id)
            if user is None or not user.is_admin:
                raise HomeAssistantError(ENROLL_ADMIN_ONLY_MESSAGE)

        # Captured before the first await: a reload landing during the media
        # read deletes ``entry.runtime_data`` (the service is deregistered on
        # unload, but an in-flight call is not cancelled). And refused before
        # any I/O: an entry with no gallery must not read a caller-chosen
        # file or fetch a media source on behalf of a call that cannot succeed.
        runtime_data = entry.runtime_data
        dao: PersonGalleryDAO | None = runtime_data.person_gallery
        if dao is None:
            raise HomeAssistantError(NO_DATABASE_ENROLL_MESSAGE)

        try:
            img_bytes = await _read_enroll_image_bytes(hass, file_path)
        except (
            OSError,
            httpx.HTTPError,
            media_source.MediaSourceError,
            ValueError,
        ) as err:
            msg = f"Could not read media: {err}"
            raise HomeAssistantError(msg) from err

        try:
            ok = await dao.enroll_from_image(runtime_data.face_api_url, name, img_bytes)
        except psycopg_pool.PoolClosed as err:
            # A reload closed the pool under this call, as the upload view
            # reports too: not a database failure.
            msg = (
                "Enrollment failed; Home Generative Agent may be reloading. Try again."
            )
            raise HomeAssistantError(msg) from err
        except psycopg.Error as err:
            # By type only: a connection error's text can name the server
            # and user.
            msg = (
                f"Could not save the face of {name} to the database "
                f"({type(err).__name__})"
            )
            raise HomeAssistantError(msg) from err
        if not ok:
            msg = f"No face found in image for {name}"
            raise HomeAssistantError(msg)

    _register_entry_service(
        hass,
        entry,
        SERVICE_ENROLL_PERSON,
        _handle_enroll_person,
        schema=ENROLL_SCHEMA,
    )

    async def _handle_get_audit(call: ServiceCall) -> dict[str, Any]:
        limit = int(call.data.get("limit", 20))
        limit = max(1, min(limit, 200))
        audit_store = entry.runtime_data.audit_store
        if audit_store is None:
            return {"records": []}
        records = await audit_store.async_get_latest(limit)
        return {"records": records}

    _register_entry_service(
        hass,
        entry,
        SERVICE_GET_AUDIT_RECORDS,
        _handle_get_audit,
        schema=GET_AUDIT_SCHEMA,
        supports_response=_SERVICE_RESPONSE_ONLY,
    )

    async def _handle_get_discovery(call: ServiceCall) -> dict[str, Any]:
        limit = int(call.data.get("limit", 20))
        limit = max(1, min(limit, 200))
        discovery_store = entry.runtime_data.discovery_store
        if discovery_store is None:
            return {"records": []}
        records = await discovery_store.async_get_latest(limit)
        return {"records": records}

    _register_entry_service(
        hass,
        entry,
        SERVICE_GET_DISCOVERY_RECORDS,
        _handle_get_discovery,
        schema=GET_DISCOVERY_SCHEMA,
        supports_response=_SERVICE_RESPONSE_ONLY,
    )

    async def _handle_trigger_discovery(_call: ServiceCall) -> dict[str, Any]:
        return await _trigger_sentinel_discovery(entry)

    _register_entry_service(
        hass,
        entry,
        SERVICE_TRIGGER_SENTINEL_DISCOVERY,
        _handle_trigger_discovery,
        schema=TRIGGER_DISCOVERY_SCHEMA,
        supports_response=_SERVICE_RESPONSE_ONLY,
    )

    def _rule_entity_ids(params: dict[str, Any]) -> list[str]:
        entity_ids: list[str] = []
        for key, value in params.items():
            if key.endswith("_entity_id") and isinstance(value, str) and value:
                entity_ids.append(value)
            elif key.endswith("_entity_ids") and isinstance(value, list):
                entity_ids.extend(
                    item for item in value if isinstance(item, str) and item
                )
        return sorted(set(entity_ids))

    def _candidate_entity_ids(candidate: dict[str, Any]) -> list[str]:
        explain = explain_normalize_candidate(candidate)
        normalized = explain.normalized
        if normalized is None:
            return []
        return _rule_entity_ids(normalized.params)

    def _covered_rule_for_candidate(
        candidate: dict[str, Any],
    ) -> tuple[str, list[str]] | None:
        rule_registry = entry.runtime_data.rule_registry
        if rule_registry is None:
            return None
        candidate_key = candidate_semantic_key(candidate)
        if not candidate_key:
            return None
        candidate_entities = _candidate_entity_ids(candidate)
        for rule in rule_registry.list_rules():
            rkey = rule_semantic_key(rule)
            if not rkey or not rule_key_covers_candidate_key(rkey, candidate_key):
                continue
            rule_id = str(rule.get("rule_id", ""))
            if rule_id:
                overlapping_entities = sorted(
                    set(candidate_entities).intersection(
                        _rule_entity_ids(rule.get("params") or {})
                    )
                )
                return rule_id, overlapping_entities
        return None

    def _covered_specific_rule_for_any_camera_normalized(
        template_id: str,
        params: dict[str, Any],
    ) -> tuple[str, list[str]] | None:
        rule_registry = entry.runtime_data.rule_registry
        if rule_registry is None:
            return None
        if params.get("camera_selector") != "any":
            return None
        if template_id not in {
            "unknown_person_camera_no_home",
            "unknown_person_camera_when_home",
        }:
            return None
        for rule in rule_registry.list_rules():
            if str(rule.get("template_id", "")) != template_id:
                continue
            rule_params = rule.get("params") or {}
            if not isinstance(rule_params, dict):
                continue
            camera_entity_id = str(rule_params.get("camera_entity_id", ""))
            if not camera_entity_id:
                continue
            rule_id = str(rule.get("rule_id", ""))
            if rule_id:
                return rule_id, [camera_entity_id]
        return None

    async def _handle_promote_discovery(
        call: ServiceCall,
    ) -> dict[str, Any]:
        candidate_id = str(call.data.get("candidate_id"))
        notes = str(call.data.get("notes", "") or "")
        return await _promote_discovery_candidate(
            hass,
            entry,
            candidate_id=candidate_id,
            notes=notes,
        )

    _register_entry_service(
        hass,
        entry,
        SERVICE_PROMOTE_DISCOVERY_CANDIDATE,
        _handle_promote_discovery,
        schema=PROMOTE_DISCOVERY_SCHEMA,
        supports_response=_SERVICE_RESPONSE_ONLY,
    )

    async def _handle_get_proposals(call: ServiceCall) -> dict[str, Any]:
        limit = int(call.data.get("limit", 50))
        limit = max(1, min(limit, 200))
        proposal_store = entry.runtime_data.proposal_store
        if proposal_store is None:
            return {"records": []}
        records = await proposal_store.async_get_latest(limit)
        return {"records": records}

    _register_entry_service(
        hass,
        entry,
        SERVICE_GET_PROPOSAL_DRAFTS,
        _handle_get_proposals,
        schema=GET_PROPOSAL_SCHEMA,
        supports_response=_SERVICE_RESPONSE_ONLY,
    )

    async def _handle_preview_proposal(
        call: ServiceCall,
    ) -> dict[str, Any]:
        candidate_id = str(call.data.get("candidate_id"))
        return await _preview_rule_proposal(
            hass,
            entry,
            candidate_id=candidate_id,
        )

    _register_entry_service(
        hass,
        entry,
        SERVICE_PREVIEW_RULE_PROPOSAL,
        _handle_preview_proposal,
        schema=PREVIEW_PROPOSAL_SCHEMA,
        supports_response=_SERVICE_RESPONSE_ONLY,
    )

    async def _handle_get_dynamic_rules(call: ServiceCall) -> dict[str, Any]:
        limit = int(call.data.get("limit", 200))
        limit = max(1, min(limit, 500))
        rule_registry = entry.runtime_data.rule_registry
        if rule_registry is None:
            return {"records": []}
        records = rule_registry.list_rules(include_disabled=True)
        return {"records": records[:limit]}

    _register_entry_service(
        hass,
        entry,
        SERVICE_GET_DYNAMIC_RULES,
        _handle_get_dynamic_rules,
        schema=GET_DYNAMIC_RULES_SCHEMA,
        supports_response=_SERVICE_RESPONSE_ONLY,
    )

    async def _handle_approve_proposal(
        call: ServiceCall,
    ) -> dict[str, Any]:
        candidate_id = str(call.data.get("candidate_id"))
        notes = str(call.data.get("notes", "") or "")
        return await _approve_rule_proposal(
            entry,
            hass=hass,
            candidate_id=candidate_id,
            notes=notes,
        )

    _register_entry_service(
        hass,
        entry,
        SERVICE_APPROVE_RULE_PROPOSAL,
        _handle_approve_proposal,
        schema=REVIEW_PROPOSAL_SCHEMA,
        supports_response=_SERVICE_RESPONSE_ONLY,
    )

    async def _handle_reject_proposal(call: ServiceCall) -> dict[str, Any]:
        candidate_id = str(call.data.get("candidate_id"))
        notes = str(call.data.get("notes", "") or "")
        proposal_store = entry.runtime_data.proposal_store
        if proposal_store is None:
            return {"status": "unavailable"}
        ok = await proposal_store.async_update_status(candidate_id, "rejected", notes)
        return {"status": "ok" if ok else "not_found", "candidate_id": candidate_id}

    _register_entry_service(
        hass,
        entry,
        SERVICE_REJECT_RULE_PROPOSAL,
        _handle_reject_proposal,
        schema=REVIEW_PROPOSAL_SCHEMA,
        supports_response=_SERVICE_RESPONSE_ONLY,
    )

    async def _handle_deactivate_dynamic_rule(call: ServiceCall) -> dict[str, Any]:
        rule_id = str(call.data.get("rule_id"))
        rule_registry = entry.runtime_data.rule_registry
        if rule_registry is None:
            return {"status": "unavailable", "rule_id": rule_id}
        ok = await rule_registry.async_set_rule_enabled(rule_id, enabled=False)
        return {"status": "ok" if ok else "not_found", "rule_id": rule_id}

    _register_entry_service(
        hass,
        entry,
        SERVICE_DEACTIVATE_DYNAMIC_RULE,
        _handle_deactivate_dynamic_rule,
        schema=TOGGLE_DYNAMIC_RULE_SCHEMA,
        supports_response=_SERVICE_RESPONSE_ONLY,
    )

    async def _handle_reactivate_dynamic_rule(call: ServiceCall) -> dict[str, Any]:
        rule_id = str(call.data.get("rule_id"))
        rule_registry = entry.runtime_data.rule_registry
        if rule_registry is None:
            return {"status": "unavailable", "rule_id": rule_id}
        ok = await rule_registry.async_set_rule_enabled(rule_id, enabled=True)
        return {"status": "ok" if ok else "not_found", "rule_id": rule_id}

    _register_entry_service(
        hass,
        entry,
        SERVICE_REACTIVATE_DYNAMIC_RULE,
        _handle_reactivate_dynamic_rule,
        schema=TOGGLE_DYNAMIC_RULE_SCHEMA,
        supports_response=_SERVICE_RESPONSE_ONLY,
    )

    async def _handle_patch_dynamic_rule(call: ServiceCall) -> dict[str, Any]:
        rule_id = str(call.data.get("rule_id"))
        params_patch = dict(call.data.get("params", {}))
        rule_registry = entry.runtime_data.rule_registry
        if rule_registry is None:
            return {"status": "unavailable", "rule_id": rule_id}
        ok = await rule_registry.async_patch_rule_params(rule_id, params_patch)
        return {"status": "ok" if ok else "not_found", "rule_id": rule_id}

    _register_entry_service(
        hass,
        entry,
        SERVICE_PATCH_DYNAMIC_RULE,
        _handle_patch_dynamic_rule,
        schema=PATCH_DYNAMIC_RULE_SCHEMA,
        supports_response=_SERVICE_RESPONSE_ONLY,
    )

    async def _handle_sentinel_set_autonomy_level(call: ServiceCall) -> dict[str, Any]:
        """Set the runtime autonomy level (admin-only)."""
        level = int(call.data["level"])
        pin: str | None = call.data.get("pin")

        await _async_require_admin(hass, call, SERVICE_SENTINEL_SET_AUTONOMY_LEVEL)

        sentinel = entry.runtime_data.sentinel
        if sentinel is None:
            return {"status": "unavailable", "entry_id": entry.entry_id}

        sentinel.set_autonomy_level(entry.entry_id, level, pin=pin)
        saved = await sentinel.async_save_stop()
        # Show the new level on the health sensor now, not after the next run:
        # a level 0 that silences Sentinel must be visible at once (#783).
        async_dispatcher_send(hass, SIGNAL_SENTINEL_RUN_COMPLETE)
        stopped = sentinel.actions_stopped()
        if not saved:
            # The level is set and the stop holds for now; the caller must
            # not take it for one that survives a restart (#789).
            msg = (
                f"Autonomy level set to {level}, but Sentinel could not save "
                f"that automatic actions are {'stopped' if stopped else 'resumed'}"
                ": a restart will forget it. Call the service again."
            )
            raise HomeAssistantError(msg)
        return {
            "status": "ok",
            "entry_id": entry.entry_id,
            "level": level,
            "automatic_actions_stopped": stopped,
        }

    _register_entry_service(
        hass,
        entry,
        SERVICE_SENTINEL_SET_AUTONOMY_LEVEL,
        _handle_sentinel_set_autonomy_level,
        schema=SET_AUTONOMY_LEVEL_SCHEMA,
        supports_response=_SERVICE_RESPONSE_ONLY,
    )

    async def _handle_sentinel_get_baselines(call: ServiceCall) -> dict[str, Any]:  # noqa: ARG001
        """Return full baseline statistics for entities above min-sample threshold."""
        baseline_updater = entry.runtime_data.baseline_updater
        if baseline_updater is None:
            return {"status": "unavailable", "baselines": {}}
        baselines = await baseline_updater.async_fetch_full_baselines()
        if baselines is None:
            return {
                "status": "error",
                "message": "DB query failed; see logs for details.",
            }
        return {"status": "ok", "baselines": baselines}

    _register_entry_service(
        hass,
        entry,
        SERVICE_SENTINEL_GET_BASELINES,
        _handle_sentinel_get_baselines,
        schema=SENTINEL_GET_BASELINES_SCHEMA,
        supports_response=_SERVICE_RESPONSE_ONLY,
    )

    async def _handle_sentinel_reset_baseline(call: ServiceCall) -> dict[str, Any]:
        """Delete baseline data for one entity or all entities."""
        entity_id: str | None = call.data.get("entity_id")
        baseline_updater = entry.runtime_data.baseline_updater
        if baseline_updater is None:
            return {"status": "unavailable"}
        deleted = await baseline_updater.async_reset_baseline(entity_id)
        if deleted < 0:
            return {
                "status": "error",
                "message": "DB reset failed; see logs for details.",
                "entity_id": entity_id,
            }
        scope = entity_id or "all entities"
        await hass.services.async_call(
            "persistent_notification",
            "create",
            {
                "title": "Sentinel Baseline Reset",
                "message": f"Baseline reset for {scope}. {deleted} record(s) removed.",
                "notification_id": f"sentinel_baseline_reset_{entry.entry_id}",
            },
            blocking=False,
        )
        return {"status": "ok", "entity_id": entity_id, "deleted": deleted}

    _register_entry_service(
        hass,
        entry,
        SERVICE_SENTINEL_RESET_BASELINE,
        _handle_sentinel_reset_baseline,
        schema=SENTINEL_RESET_BASELINE_SCHEMA,
        supports_response=_SERVICE_RESPONSE_ONLY,
    )

    async def _handle_sentinel_reset_auth_inventory(
        call: ServiceCall,
    ) -> dict[str, Any]:
        """
        Clear the auth inventory; the next Sentinel run re-bootstraps it.

        Admin-only, like ``sentinel_set_autonomy_level``: a reset makes every
        current user and token "known" without alerting, so a non-admin
        caller could blind the new-admin / new-token detector before creating
        exactly what it exists to catch. The reset is logged with the caller's
        user id so it leaves a trace in the Home Assistant log as well.
        """
        user = await _async_require_admin(
            hass, call, SERVICE_SENTINEL_RESET_AUTH_INVENTORY
        )
        inventory = entry.runtime_data.auth_inventory
        if inventory is None:
            return {"status": "unavailable"}
        before = inventory.summary()
        LOGGER.warning(
            "Sentinel auth inventory reset by user %s (%s): %d user(s), %d "
            "token(s) forgotten; the next run bootstraps without alerting.",
            user.name,
            user.id,
            before["user_count"],
            before["token_count"],
        )
        await inventory.async_reset()
        await hass.services.async_call(
            "persistent_notification",
            "create",
            {
                "title": "Sentinel auth inventory reset",
                "message": (
                    "The Home Assistant user and token inventory was cleared "
                    f"({before['user_count']} user(s), {before['token_count']} "
                    "token(s)). The next Sentinel run records the current state "
                    "as known without alerting."
                ),
                "notification_id": f"sentinel_auth_inventory_reset_{entry.entry_id}",
            },
            blocking=False,
        )
        return {"status": "ok", "cleared": before}

    _register_entry_service(
        hass,
        entry,
        SERVICE_SENTINEL_RESET_AUTH_INVENTORY,
        _handle_sentinel_reset_auth_inventory,
        schema=vol.Schema({}),
        supports_response=_SERVICE_RESPONSE_ONLY,
    )

    async def _handle_run_network_audit(call: ServiceCall) -> dict[str, Any]:
        """
        Run the network / HA-security rules now and return the report.

        Read-only and side-effect free: nothing is notified, stored, or
        cooled down, and the auth inventory is not committed. The same
        report backs the ``audit_home_security`` agent tool.
        """
        _ = call
        sentinel = entry.runtime_data.sentinel
        if sentinel is None:
            # Same shape as every other outcome so automations can rely on it.
            return dict(
                empty_network_audit_report(
                    "unavailable",
                    dt_util.utcnow(),
                    "Sentinel is not enabled for this entry.",
                )
            )
        return dict(await sentinel.async_audit_network())

    _register_entry_service(
        hass,
        entry,
        SERVICE_RUN_NETWORK_AUDIT,
        _handle_run_network_audit,
        schema=vol.Schema({}),
        supports_response=_SERVICE_RESPONSE_ONLY,
    )

    _register_network_inventory_services(hass, entry)
