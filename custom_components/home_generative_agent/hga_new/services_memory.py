"""The memory, its backup and what is reported from it."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

import voluptuous as vol
from homeassistant.core import SupportsResponse
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import config_validation as cv
from homeassistant.util import dt as dt_util

from . import quality
from . import refs as broken_refs
from .config import (
    SERVICE_MEMORY,
    SERVICE_MEMORY_BACKUP,
    SERVICE_PLAN,
    SERVICE_QUALITY,
    SERVICE_REFS,
    SERVICE_REPORT_PREVIEW,
)
from .memory import (
    KINDS,
    MemoryStore,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.core import HomeAssistant, ServiceCall, ServiceResponse

    from .runtime import HgaNewRuntime
from .services_common import _require_admin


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


def register(  # noqa: PLR0915, C901 - one handler per service
    hass: HomeAssistant, runtime: Callable[[], HgaNewRuntime], reg: Callable[..., None]
) -> None:
    """Register the services of this group."""

    async def memory_service(call: ServiceCall) -> dict[str, Any]:  # noqa: PLR0911, PLR0912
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

    reg(SERVICE_MEMORY_BACKUP, backup_service, vol.Schema({}), SupportsResponse.ONLY)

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

    async def plan_service(_: ServiceCall) -> ServiceResponse:
        rt = runtime()
        if rt.planner is None:
            msg = "Planning is not running."
            raise HomeAssistantError(msg)
        rt.planner.evaluate()
        return {**rt.planner.status(), "advisory_only": True}

    reg(SERVICE_PLAN, plan_service, vol.Schema({}), SupportsResponse.ONLY)

    async def refs_service(_: ServiceCall) -> dict[str, Any]:
        found = broken_refs.scan(hass)
        return {"broken": len(found), "items": found, "reads_only": True}

    reg(SERVICE_REFS, refs_service, vol.Schema({}), SupportsResponse.ONLY)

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

    reg(
        SERVICE_REPORT_PREVIEW,
        report_preview_service,
        vol.Schema({}),
        SupportsResponse.ONLY,
    )
