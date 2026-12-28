"""Discovery candidates and rule proposals: the service logic."""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util

from .const import (
    CONF_NOTIFY_SERVICE,
    LOW_BATTERY_SENSORS_TEMPLATE,
)
from .sentinel.discovery_semantic import (
    candidate_semantic_key,
    rule_key_covers_candidate_key,
    rule_semantic_key,
    sanitize_environmental_candidate,
)
from .sentinel.dynamic_rules import evaluate_dynamic_rule
from .sentinel.evidence_paths import (
    NETWORK_POSTURE_ALERT_VALUE,
    NETWORK_POSTURE_STATIC_RULES,
    network_posture_expected,
    network_posture_keys,
)
from .sentinel.proposal_templates import explain_normalize_candidate
from .snapshot.builder import async_build_full_state_snapshot

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from .core.runtime import HGAConfigEntry


LOGGER = logging.getLogger(__name__)


def _rule_entity_ids(params: dict[str, Any]) -> list[str]:
    entity_ids: list[str] = []
    for key, value in params.items():
        if key.endswith("_entity_id") and isinstance(value, str) and value:
            entity_ids.append(value)
        elif key.endswith("_entity_ids") and isinstance(value, list):
            entity_ids.extend(item for item in value if isinstance(item, str) and item)
    return sorted(set(entity_ids))


def _rule_devices(params: dict[str, Any]) -> set[str]:
    """Return every device a rule names, the plain ``entity_id`` included."""
    devices = set(_rule_entity_ids(params))
    # The statistical and duration templates name their one device this way.
    plain_entity_id = params.get("entity_id")
    if isinstance(plain_entity_id, str) and plain_entity_id:
        devices.add(plain_entity_id)
    return devices


def _candidate_entity_ids(candidate: dict[str, Any]) -> list[str]:
    explain = explain_normalize_candidate(candidate)
    normalized = explain.normalized
    if normalized is None:
        return []
    return _rule_entity_ids(normalized.params)


def _covered_rule_for_candidate(
    entry: HGAConfigEntry,
    candidate: dict[str, Any],
) -> tuple[str, list[str]] | None:
    rule_registry = entry.runtime_data.rule_registry
    candidate_key = candidate_semantic_key(candidate)
    candidate_entities = _candidate_entity_ids(candidate)
    if rule_registry is not None and candidate_key:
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
    return _covered_builtin_rule_for_candidate(candidate)


def _camera_entity_from_paths(paths: list[str]) -> str | None:
    """
    Return the first camera.entity_id found in evidence paths.

    Handles two formats:
      camera_activity[camera_entity_id=camera.front_porch].snapshot_summary
      camera_activity[camera_entity_id=front_porch].snapshot_summary  (no domain)
    In the second case the "camera." domain prefix is prepended automatically.
    """
    _key = "camera_entity_id="
    for path in paths:
        # Format 1: full entity_id with "camera." domain prefix anywhere in path.
        idx = path.find("camera.")
        if idx >= 0:
            end = path.find("]", idx)
            return path[idx:end] if end >= 0 else path[idx:]
        # Format 2: camera_entity_id=<object_id> without domain prefix.
        kidx = path.find(_key)
        if kidx >= 0:
            start = kidx + len(_key)
            end = path.find("]", start)
            object_id = path[start:end] if end >= 0 else path[start:]
            if object_id:
                return object_id if "." in object_id else f"camera.{object_id}"
    return None


def _covered_builtin_rule_for_candidate(
    candidate: dict[str, Any],
) -> tuple[str, list[str]] | None:
    text = " ".join(
        [
            str(candidate.get("title", "")),
            str(candidate.get("summary", "")),
            str(candidate.get("pattern", "")),
            str(candidate.get("suggested_type", "")),
        ]
    ).lower()
    evidence_paths = [
        item for item in candidate.get("evidence_paths", []) if isinstance(item, str)
    ]
    camera_entity = _camera_entity_from_paths(evidence_paths)
    for posture_key in network_posture_keys(evidence_paths):
        expected = network_posture_expected(posture_key, text)
        if expected is None:
            expected = NETWORK_POSTURE_ALERT_VALUE[posture_key]
        covered = NETWORK_POSTURE_STATIC_RULES.get((posture_key, expected))
        if covered is not None:
            return covered, []
    if (
        camera_entity is not None
        and "vehicle" in text
        and any(term in text for term in ("home", "resident", "occupant"))
    ):
        return "vehicle_detected_near_camera_home", [camera_entity]
    if (
        camera_entity is not None
        and all(term in text for term in ("snapshot", "night"))
        and any(term in text for term in ("missing", "no "))
        and any(term in text for term in ("home", "present", "occupant", "resident"))
    ):
        return "camera_missing_snapshot_night_home", [camera_entity]
    _phone_keywords = {
        "phone",
        "iphone",
        "android",
        "pixel",
        "galaxy",
        "mobile",
        "smartphone",
        "handset",
    }
    if (
        "battery" in text
        and "night" in text
        and any(kw in text for kw in _phone_keywords)
    ):
        entity_id = next(
            (
                path
                for path in evidence_paths
                if "battery" in path and any(kw in path for kw in _phone_keywords)
            ),
            None,
        )
        return "phone_battery_low_at_night_home", ([entity_id] if entity_id else [])
    return None


def _covered_specific_rule_for_any_camera_normalized(
    entry: HGAConfigEntry,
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


async def _trigger_sentinel_discovery(entry: HGAConfigEntry) -> dict[str, Any]:
    discovery_engine = entry.runtime_data.discovery_engine
    if discovery_engine is None:
        return {"status": "unavailable"}
    started = await discovery_engine.async_run_now()
    if started:
        return {"status": "ok"}
    # A stopped engine (a reload or shutdown in progress) is not busy (#986).
    return {"status": "unavailable" if discovery_engine.stopped else "busy"}


async def _promote_discovery_candidate(  # noqa: PLR0911, PLR0912
    hass: HomeAssistant,
    entry: HGAConfigEntry,
    *,
    candidate_id: str,
    notes: str = "",
) -> dict[str, Any]:
    discovery_store = entry.runtime_data.discovery_store
    proposal_store = entry.runtime_data.proposal_store
    rule_registry = entry.runtime_data.rule_registry
    if discovery_store is None or proposal_store is None:
        return {"status": "unavailable"}

    candidate = discovery_store.find_candidate(candidate_id)
    if candidate is None:
        return {"status": "not_found"}

    # Environmental candidates stored before the ingestion sanitizer shipped
    # (or promoted straight from discovery history) still carry occupancy
    # decoration — sanitize at promote time too, so a pre-fix stored
    # candidate can never mint a new decorated draft (red-team review).
    sanitized = sanitize_environmental_candidate(candidate)
    if sanitized is not None:
        candidate = sanitized

    covered = _covered_rule_for_candidate(entry, candidate)
    if covered is not None:
        covered_rule_id, overlapping_entities = covered
        return {
            "status": "already_active",
            "candidate_id": candidate_id,
            "rule_id": covered_rule_id,
            "overlapping_entity_ids": overlapping_entities,
        }

    normalization = explain_normalize_candidate(candidate)
    normalized = normalization.normalized
    if normalized is not None:
        covered_specific = _covered_specific_rule_for_any_camera_normalized(
            entry,
            normalized.template_id,
            normalized.params,
        )
        if covered_specific is not None:
            covered_specific_rule_id, overlapping_entities = covered_specific
            return {
                "status": "already_active",
                "candidate_id": candidate_id,
                "rule_id": covered_specific_rule_id,
                "overlapping_entity_ids": overlapping_entities,
            }
        existing_draft = proposal_store.find_by_rule_id(normalized.rule_id)
        if existing_draft is not None:
            return {
                "status": "exists",
                "candidate_id": candidate_id,
                "rule_id": normalized.rule_id,
            }
        if rule_registry is not None and rule_registry.find_rule(normalized.rule_id):
            overlapping_entities = _rule_entity_ids(normalized.params)
            return {
                "status": "already_active",
                "candidate_id": candidate_id,
                "rule_id": normalized.rule_id,
                "overlapping_entity_ids": overlapping_entities,
            }

    draft = {
        "candidate_id": candidate_id,
        "candidate": candidate,
        "notes": notes,
        "status": "draft",
        "created_at": dt_util.utcnow().isoformat(),
    }
    if normalized is not None:
        draft["rule_id"] = normalized.rule_id
        draft["template_id"] = normalized.template_id
        draft["severity"] = normalized.severity
        draft["confidence"] = normalized.confidence
    await proposal_store.async_append(draft)
    notify_service = entry.runtime_data.options.get(CONF_NOTIFY_SERVICE)
    if notify_service and isinstance(notify_service, str):
        domain, _, service = notify_service.partition(".")
        if not service:
            service = notify_service
            domain = "notify"
        if normalized is None:
            message = f"New proposal draft created for candidate {candidate_id}."
            data: dict[str, Any] = {"tag": f"hga_proposal_{candidate_id[:16]}"}
        else:
            confidence_pct = round(normalized.confidence * 100)
            message = (
                f"New {normalized.severity.upper()}-severity proposal: "
                f"{normalized.template_id} ({confidence_pct}% confident) - "
                "call approve_rule_proposal to activate."
            )
            data = {
                "tag": f"hga_proposal_{candidate_id[:16]}",
                "candidate_id": candidate_id,
                "template_id": normalized.template_id,
                "severity": normalized.severity,
                "confidence": normalized.confidence,
                "service_hint": "approve_rule_proposal",
            }
        await hass.services.async_call(
            domain,
            service,
            {
                "title": "HGA proposal draft",
                "message": message,
                "data": data,
            },
            blocking=False,
        )
    return {"status": "ok", "candidate_id": candidate_id}


def _is_battery_like_state(entity_id: str, state: Any) -> bool:
    """
    Return True when a live state plausibly is a battery-percent reading.

    The issue #522 locale fallback promotes sensor IDs its English-only
    kind-token filter cannot classify, so approval must gate on the live
    state (red-team review): a battery device_class or a percent unit
    (excluding percent sensors of another declared class, e.g. humidity),
    or a legacy English "battery" ID token. The state must also be numeric
    or transiently unavailable — the low_battery_sensors evaluator skips
    a state it cannot read as a number, so a sensor with a text state
    would be listed in the rule and never checked.
    """
    attributes = getattr(state, "attributes", {}) or {}
    device_class = attributes.get("device_class")
    unit = attributes.get("unit_of_measurement")
    if device_class == "battery":
        plausible = True
    elif device_class is None:
        # The battery ID token only grandfathers sensors whose metadata does
        # not contradict it: sensor.front_door_battery_voltage (unit V,
        # state 3.1) must not pass and then permanently satisfy the percent
        # evaluator (issue #522 Codex verification round).
        plausible = unit == "%" or (unit is None and "battery" in entity_id.lower())
    else:
        plausible = False
    if not plausible:
        return False
    value = getattr(state, "state", None)
    if value in ("unavailable", "unknown"):
        return True
    try:
        float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return True


async def _validate_low_battery_params(
    *,
    hass: HomeAssistant | None,
    proposal_store: Any,
    candidate_id: str,
    notes: str,
    normalized: Any,
) -> tuple[Any, dict[str, Any] | None]:
    """
    Live-validate low_battery_sensors params at approval (issue #522).

    Battery sensor IDs can come from the locale fallback, which promotes an
    unnamed sensor.* evidence ID on text signals alone — evidence paths are
    LLM output, so a hallucinated or paraphrased ID would register a
    low_battery_sensors rule that never fires (the evaluator needs a state
    for every listed sensor) while its semantic key suppresses re-proposals (same
    permanent-monitoring-gap class as the #518 motion validation). Resolves
    against live states, drops unknown IDs, and returns an error response
    (second element) when no usable battery sensor remains.
    """
    battery_sensor_ids = (
        normalized.params.get("sensor_entity_ids")
        if normalized.template_id == LOW_BATTERY_SENSORS_TEMPLATE
        else None
    )
    if (
        hass is None
        or not isinstance(battery_sensor_ids, list)
        or not battery_sensor_ids
    ):
        return normalized, None
    resolved_battery_ids: list[str] = []
    implausible_battery_ids: list[str] = []
    unresolved_battery_ids: list[str] = []
    for entity_id in battery_sensor_ids:
        state = hass.states.get(entity_id) if isinstance(entity_id, str) else None
        if state is None and isinstance(entity_id, str) and "." not in entity_id:
            # Legacy drafts store domainless object IDs; the evaluator's
            # _resolve_sensor_entity_id tries the sensor/binary_sensor
            # domains, so approval must use the same resolution or it
            # newly refuses previously-supported candidates (issue #522
            # Codex verification round).
            for qualified_id in (
                f"sensor.{entity_id}",
                f"binary_sensor.{entity_id}",
            ):
                state = hass.states.get(qualified_id)
                if state is not None:
                    break
        if state is None:
            unresolved_battery_ids.append(entity_id)
        elif _is_battery_like_state(entity_id, state):
            resolved_battery_ids.append(entity_id)
        else:
            # Exists but is not a battery-percent reading (issue #522
            # red-team review): the English-only kind-token filter in
            # the locale fallback cannot recognize e.g. a Czech
            # voltage/temperature sensor, and registering one would
            # false-fire the percent-threshold evaluator every cycle
            # (3.1 V <= 40), or sit in it unread with a non-numeric state.
            # This live-state gate is the authoritative filter.
            implausible_battery_ids.append(entity_id)
    if not resolved_battery_ids:
        rejected_ids = unresolved_battery_ids + implausible_battery_ids
        reason_code = (
            "not_battery_sensor" if implausible_battery_ids else "entities_unresolved"
        )
        LOGGER.info(
            "Proposal approval rejected for candidate %s: no usable "
            "battery sensor entity (%s: %s)",
            candidate_id,
            reason_code,
            rejected_ids,
        )
        await proposal_store.async_update_status(
            candidate_id,
            "unsupported",
            notes,
            extra={
                "normalization_reason": reason_code,
                "unresolved_entity_ids": rejected_ids,
            },
        )
        return normalized, {
            "status": "unsupported",
            "candidate_id": candidate_id,
            "reason_code": reason_code,
            "details": {"unresolved_entity_ids": rejected_ids},
        }
    if unresolved_battery_ids or implausible_battery_ids:
        normalized = replace(
            normalized,
            params={
                **normalized.params,
                "sensor_entity_ids": resolved_battery_ids,
            },
        )
    return normalized, None


async def _forget_snooze(entry: HGAConfigEntry, rule_id: str) -> None:
    """
    Drop a snooze held under *rule_id*, for a rule that was just replaced.

    A snooze is kept by finding type, which for an approved rule is its id.
    The user silenced the old rule; the one they just approved in its place
    is another rule, and inheriting the snooze would keep it silent for good.
    """
    suppression = getattr(entry.runtime_data, "suppression", None)
    if suppression is None:
        return
    if suppression.state.snoozed_until.pop(rule_id, None) is not None:
        await suppression.async_save()
        LOGGER.info("Snooze of replaced rule %s cleared.", rule_id)


async def _approve_rule_proposal(  # noqa: PLR0911, PLR0912, PLR0915
    entry: HGAConfigEntry,
    *,
    hass: HomeAssistant | None = None,
    candidate_id: str,
    notes: str = "",
) -> dict[str, Any]:
    proposal_store = entry.runtime_data.proposal_store
    rule_registry = entry.runtime_data.rule_registry
    if proposal_store is None or rule_registry is None:
        return {"status": "unavailable"}
    record = proposal_store.find_by_candidate_id(candidate_id)
    candidate = record.get("candidate") if record else None
    if not candidate:
        return {"status": "not_found", "candidate_id": candidate_id}

    # Drafts persisted before the environmental sanitizer shipped still
    # carry occupancy decoration; sanitize at this boundary too so an old
    # card cannot activate (or preview) a rule whose ID and prose advertise
    # conditioning the rule never has (Codex structured review P1).
    sanitized_candidate = sanitize_environmental_candidate(candidate)
    if sanitized_candidate is not None:
        candidate = sanitized_candidate

    normalization = explain_normalize_candidate(candidate)
    normalized = normalization.normalized

    covered = _covered_rule_for_candidate(entry, candidate)
    if covered is not None:
        covered_rule_id, overlapping_entities = covered
        # Key-based DYNAMIC-rule coverage is coarser than template
        # semantics: an unknown-person camera candidate that also cites a
        # motion sensor must not be swallowed as "already active" by a
        # plain motion rule — the sensitive camera semantics would be
        # silently lost — and an unsupported candidate (e.g. a stale-sensor
        # request keying like an active motion rule) gets the honest
        # "unsupported" response instead of a false cover (issue #518
        # verification reviews). Built-in rule covers (not present in the
        # dynamic registry) are matched by their own targeted semantics in
        # _covered_builtin_rule_for_candidate and always stand.
        covered_rule = rule_registry.find_rule(covered_rule_id)
        covered_template = str((covered_rule or {}).get("template_id") or "")
        if covered_rule is None or (
            normalized is not None
            and covered_template
            and covered_template == normalized.template_id
        ):
            await proposal_store.async_update_status(
                candidate_id,
                "covered_by_existing_rule",
                notes,
                extra={
                    "covered_rule_id": covered_rule_id,
                    "overlapping_entity_ids": overlapping_entities,
                },
            )
            return {
                "status": "covered_by_existing_rule",
                "candidate_id": candidate_id,
                "rule_id": covered_rule_id,
                "overlapping_entity_ids": overlapping_entities,
            }

    if normalized is None:
        LOGGER.info(
            "Proposal approval unsupported for candidate %s: reason=%s details=%s",
            candidate_id,
            normalization.reason_code,
            normalization.details or {},
        )
        await proposal_store.async_update_status(
            candidate_id,
            "unsupported",
            notes,
            extra={
                "normalization_reason": normalization.reason_code,
                "normalization_details": normalization.details or {},
            },
        )
        return {
            "status": "unsupported",
            "candidate_id": candidate_id,
            "reason_code": normalization.reason_code,
            "details": normalization.details or {},
        }

    # Motion entity IDs can come from candidate prose (index-based evidence
    # paths, issue #518), and prose is LLM output: a hallucinated or
    # paraphrased sensor name would register a rule whose evaluator fails
    # closed forever while its semantic key suppresses re-proposals — a
    # silent, permanent monitoring gap the user believes is active
    # (issue #518 red-team + Codex reviews). Resolve against live states;
    # drop unknown IDs, and refuse the approval when none remain.
    motion_entity_ids = normalized.params.get("motion_entity_ids")
    if hass is not None and isinstance(motion_entity_ids, list) and motion_entity_ids:
        resolved_motion_ids = [
            entity_id
            for entity_id in motion_entity_ids
            if isinstance(entity_id, str) and hass.states.get(entity_id) is not None
        ]
        unresolved_motion_ids = [
            entity_id
            for entity_id in motion_entity_ids
            if entity_id not in resolved_motion_ids
        ]
        if not resolved_motion_ids:
            LOGGER.info(
                "Proposal approval rejected for candidate %s: no configured "
                "motion entity exists (%s)",
                candidate_id,
                unresolved_motion_ids,
            )
            await proposal_store.async_update_status(
                candidate_id,
                "unsupported",
                notes,
                extra={
                    "normalization_reason": "entities_unresolved",
                    "unresolved_entity_ids": unresolved_motion_ids,
                },
            )
            return {
                "status": "unsupported",
                "candidate_id": candidate_id,
                "reason_code": "entities_unresolved",
                "details": {"unresolved_entity_ids": unresolved_motion_ids},
            }
        if unresolved_motion_ids:
            normalized = replace(
                normalized,
                params={
                    **normalized.params,
                    "motion_entity_ids": resolved_motion_ids,
                },
            )
    # Battery sensor IDs can come from the locale fallback (issue #522) —
    # live-validate them (see _validate_low_battery_params) and refuse the
    # approval when no usable battery sensor remains.
    normalized, battery_error = await _validate_low_battery_params(
        hass=hass,
        proposal_store=proposal_store,
        candidate_id=candidate_id,
        notes=notes,
        normalized=normalized,
    )
    if battery_error is not None:
        return battery_error
    # Same-template any-of superset coverage: the key-based check above uses
    # exact entity-set equality, so an existing [kitchen, hall] rule does not
    # cover a kitchen-only candidate there — yet it already alerts on every
    # sensor this candidate would, and registering a second rule guarantees
    # duplicate findings on each event. Runs for fully resolved candidates
    # and for sets reduced by the hallucination filter alike (issue #518
    # verification rounds 3-4). Restricted to the two ANY-OF away-motion
    # templates: motion_while_alarm_disarmed_and_home_present is all-of (a
    # [kitchen, hall] rule fires only when BOTH are active, so it does NOT
    # cover a kitchen-only candidate), and alarm-motion templates carry
    # alarm params that must also match (verification round 5).
    final_motion_ids = normalized.params.get("motion_entity_ids")
    if (
        normalized.template_id
        in {"motion_detected_while_away", "motion_detected_at_night_while_away"}
        and isinstance(final_motion_ids, list)
        and final_motion_ids
    ):
        for existing_rule in rule_registry.list_rules():
            if str(existing_rule.get("template_id") or "") != normalized.template_id:
                continue
            existing_motion = {
                entity_id
                for entity_id in (existing_rule.get("params") or {}).get(
                    "motion_entity_ids", []
                )
                if isinstance(entity_id, str)
            }
            if not existing_motion or not existing_motion.issuperset(final_motion_ids):
                continue
            overlapping_entities = sorted(
                existing_motion.intersection(final_motion_ids)
            )
            existing_rule_id = str(existing_rule.get("rule_id") or "")
            await proposal_store.async_update_status(
                candidate_id,
                "covered_by_existing_rule",
                notes,
                extra={
                    "covered_rule_id": existing_rule_id,
                    "overlapping_entity_ids": overlapping_entities,
                },
            )
            return {
                "status": "covered_by_existing_rule",
                "candidate_id": candidate_id,
                "rule_id": existing_rule_id,
                "overlapping_entity_ids": overlapping_entities,
            }

    covered_specific = _covered_specific_rule_for_any_camera_normalized(
        entry,
        normalized.template_id,
        normalized.params,
    )
    if covered_specific is not None:
        covered_specific_rule_id, overlapping_entities = covered_specific
        await proposal_store.async_update_status(
            candidate_id,
            "covered_by_existing_rule",
            notes,
            extra={
                "covered_rule_id": covered_specific_rule_id,
                "overlapping_entity_ids": overlapping_entities,
            },
        )
        return {
            "status": "covered_by_existing_rule",
            "candidate_id": candidate_id,
            "rule_id": covered_specific_rule_id,
            "overlapping_entity_ids": overlapping_entities,
        }

    existing_rule = rule_registry.find_rule(normalized.rule_id)
    replaced_template = ""
    if existing_rule is not None:
        existing_template = str(existing_rule.get("template_id") or "")
        overlapping_entities = sorted(
            _rule_devices(existing_rule.get("params") or {}).intersection(
                _rule_devices(normalized.params)
            )
        )
        # Another kind of rule about the same device is the same idea read
        # differently; with no device in common the shared id is a
        # coincidence of two model-written slugs, and the old rule stands.
        if existing_template == normalized.template_id or not overlapping_entities:
            await proposal_store.async_update_status(
                candidate_id,
                "covered_by_existing_rule",
                notes,
                extra={
                    "covered_rule_id": normalized.rule_id,
                    "overlapping_entity_ids": overlapping_entities,
                },
            )
            return {
                "status": "covered_by_existing_rule",
                "candidate_id": candidate_id,
                "rule_id": normalized.rule_id,
                "overlapping_entity_ids": overlapping_entities,
            }
        # The rule under this id is of another kind: the proposal reads
        # differently now than when it was approved (a "drops below 3" rule
        # registered as an unusual-value rule before #958). The user is
        # approving the proposal as it reads today, so it takes the place of
        # the old rule; calling the old one a cover would leave them with a
        # rule that does something else.
        replaced_template = existing_template
        LOGGER.info(
            "Approved proposal %s replaces rule %s: %s becomes %s.",
            candidate_id,
            normalized.rule_id,
            existing_template or "unknown template",
            normalized.template_id,
        )

    rule_spec = normalized.as_dict()
    rule_spec["created_at"] = dt_util.utcnow().isoformat()
    rule_spec["source_candidate_id"] = candidate_id
    if replaced_template:
        added = await rule_registry.async_replace_rule(rule_spec)
        if added:
            await _forget_snooze(entry, str(rule_spec["rule_id"]))
    else:
        added = await rule_registry.async_add_rule(rule_spec)
    await proposal_store.async_update_status(
        candidate_id,
        "approved",
        notes,
        extra={"rule_id": rule_spec["rule_id"], "rule_spec": rule_spec},
    )
    if added:
        sentinel = entry.runtime_data.sentinel
        if sentinel is not None:
            await sentinel.async_run_now()
        result = {
            "status": "ok",
            "candidate_id": candidate_id,
            "rule_id": rule_spec["rule_id"],
        }
        if replaced_template:
            result["replaced_template_id"] = replaced_template
        return result

    await proposal_store.async_update_status(
        candidate_id,
        "covered_by_existing_rule",
        notes,
        extra={"covered_rule_id": rule_spec["rule_id"]},
    )
    return {
        "status": "covered_by_existing_rule",
        "candidate_id": candidate_id,
        "rule_id": rule_spec["rule_id"],
    }


async def _preview_rule_proposal(
    hass: HomeAssistant,
    entry: HGAConfigEntry,
    *,
    candidate_id: str,
) -> dict[str, Any]:
    proposal_store = entry.runtime_data.proposal_store
    if proposal_store is None:
        return {"status": "unavailable"}

    record = proposal_store.find_by_candidate_id(candidate_id)
    candidate = record.get("candidate") if record else None
    if not candidate:
        return {"status": "not_found", "candidate_id": candidate_id}

    # Drafts persisted before the environmental sanitizer shipped still
    # carry occupancy decoration; sanitize at this boundary too so an old
    # card cannot activate (or preview) a rule whose ID and prose advertise
    # conditioning the rule never has (Codex structured review P1).
    sanitized_candidate = sanitize_environmental_candidate(candidate)
    if sanitized_candidate is not None:
        candidate = sanitized_candidate

    normalization = explain_normalize_candidate(candidate)
    normalized = normalization.normalized
    if normalized is None:
        return {
            "status": "unsupported",
            "candidate_id": candidate_id,
            "reason_code": normalization.reason_code,
            "details": normalization.details or {},
        }

    snapshot = await async_build_full_state_snapshot(hass)
    findings = evaluate_dynamic_rule(snapshot, normalized.as_dict())
    matching_entity_ids = sorted(
        {entity_id for finding in findings for entity_id in finding.triggering_entities}
    )
    return {
        "status": "ok",
        "candidate_id": candidate_id,
        "rule_id": normalized.rule_id,
        "template_id": normalized.template_id,
        "would_trigger": bool(findings),
        "matching_entity_ids": matching_entity_ids,
        "findings": [finding.as_dict() for finding in findings],
    }
