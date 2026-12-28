"""
HGA weather intelligence core: MeteoAlarm CAP parser and decision engine.

Pure Python (no Home Assistant imports) so it can be tested with sample
data. The CAP message is the source of truth: this module never rewrites the
official meaning, it only normalises fields and compares versions.

Data flow: feed JSON -> parse_feed -> resolve_active -> evaluate -> events.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, tzinfo
from typing import Any, cast

FEED_URL = "https://feeds.meteoalarm.org/api/v1/warnings/feeds-serbia"
DEFAULT_REGIONS: dict[str, str] = {"RS003": "Beograd"}

LEVEL_NAMES = {1: "zeleno", 2: "žuto", 3: "narandžasto", 4: "crveno"}
HAZARDS = {
    1: "vetar",
    2: "sneg i led",
    3: "grmljavina",
    4: "magla",
    5: "visoka temperatura",
    6: "niska temperatura",
    7: "obalni događaj",
    8: "šumski požar",
    9: "lavine",
    10: "kiša",
    11: "poplave",
    12: "kiša i poplave",
}
LANG_PREFERENCE = ("sr-Latn", "sr-latn", "en-GB", "en")
KEEP_CLOSED = timedelta(hours=48)
NO_DATA_TEXT = "Trenutno ne mogu da proverim zvanična meteorološka upozorenja."


def parse_time(value: Any, tz: tzinfo) -> datetime | None:
    """Parse an ISO 8601 time from the feed into an aware local datetime."""
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=tz)
    return parsed.astimezone(tz)


def _param(info: dict[str, Any], name: str) -> str | None:
    for item in info.get("parameter") or []:
        if isinstance(item, dict) and item.get("valueName") == name:
            return str(item.get("value"))
    return None


def _leading_int(text: str | None) -> int | None:
    match = re.match(r"\s*(\d+)", text or "")
    return int(match.group(1)) if match else None


def _references(alert: dict[str, Any]) -> list[str]:
    """CAP references: whitespace separated 'sender,identifier,sent' triples."""
    refs = alert.get("references")
    if isinstance(refs, list):
        refs = " ".join(str(r) for r in refs)
    out: list[str] = []
    for triple in str(refs or "").split():
        parts = triple.split(",")
        if len(parts) >= 2 and parts[1]:  # noqa: PLR2004
            out.append(parts[1])
    return out


def _pick_info(
    alert: dict[str, Any], emma_id: str
) -> tuple[dict[str, Any], str] | None:
    """Choose the info block for the region, preferring Serbian Latin."""
    candidates: list[tuple[dict[str, Any], str]] = []
    for info in alert.get("info") or []:
        if not isinstance(info, dict):
            continue
        candidates.extend(
            (info, str(area.get("areaDesc") or ""))
            for area in info.get("area") or []
            for code in area.get("geocode") or []
            if isinstance(code, dict)
            and code.get("valueName") == "EMMA_ID"
            and code.get("value") == emma_id
        )
    if not candidates:
        return None
    for lang in LANG_PREFERENCE:
        for info, area in candidates:
            if info.get("language") == lang:
                return info, area
    return candidates[0]


def parse_feed(data: Any, emma_id: str, tz: tzinfo) -> dict[str, Any]:
    """
    Parse the feed for one region.

    Raises ValueError if the document is not a MeteoAlarm warnings feed, so
    the caller can report the source as unavailable instead of "no warnings".
    """
    if not isinstance(data, dict) or not isinstance(data.get("warnings"), list):
        msg = "unexpected feed format (no 'warnings' list)"
        raise ValueError(msg)  # noqa: TRY004
    alerts: list[dict[str, Any]] = []
    superseded: set[str] = set()
    cancelled: set[str] = set()
    ignored_non_actual = 0
    for entry in data["warnings"]:
        alert = entry.get("alert") if isinstance(entry, dict) else None
        if not isinstance(alert, dict):
            continue
        refs = _references(alert)
        superseded.update(refs)
        if alert.get("msgType") == "Cancel":
            cancelled.update(refs)
            continue
        picked = _pick_info(alert, emma_id)
        if picked is None:
            continue
        if alert.get("status") != "Actual":
            ignored_non_actual += 1  # Test/Exercise/Draft are never official
            continue
        info, area = picked
        level = _leading_int(_param(info, "awareness_level"))
        type_id = _leading_int(_param(info, "awareness_type"))
        alerts.append(
            {
                "identifier": str(alert.get("identifier") or ""),
                "references": refs,
                "msg_type": alert.get("msgType"),
                "sent": parse_time(alert.get("sent"), tz),
                "event": info.get("event"),
                "level": level,
                "level_raw": _param(info, "awareness_level"),
                "type_id": type_id,
                "type_raw": _param(info, "awareness_type"),
                "severity": info.get("severity"),
                "certainty": info.get("certainty"),
                "urgency": info.get("urgency"),
                "onset": parse_time(info.get("onset") or info.get("effective"), tz),
                "effective": parse_time(info.get("effective"), tz),
                "expires": parse_time(info.get("expires"), tz),
                "headline": info.get("headline") or "",
                "description": info.get("description") or "",
                "instruction": info.get("instruction") or "",
                "area": area,
                "language": info.get("language"),
            }
        )
    return {
        "alerts": [a for a in alerts if a["identifier"]],
        "superseded": superseded,
        "cancelled": cancelled,
        "ignored_non_actual": ignored_non_actual,
        "total": len(data["warnings"]),
    }


def resolve_active(parsed: dict[str, Any], now: datetime) -> list[dict[str, Any]]:
    """Warnings that are in force or announced: level >= 2, not replaced."""
    active: list[dict[str, Any]] = []
    seen: set[str] = set()
    for alert in parsed["alerts"]:
        ident = alert["identifier"]
        if (
            ident in seen
            or ident in parsed["superseded"]
            or ident in parsed["cancelled"]
        ):
            continue
        if (alert["level"] or 0) < 2:  # noqa: PLR2004 - green means no warning
            continue
        if alert["expires"] is not None and alert["expires"] <= now:
            continue
        seen.add(ident)
        onset = alert["onset"]
        active.append(
            {**alert, "phase": "announced" if onset and onset > now else "active"}
        )
    active.sort(
        key=lambda a: (
            -(a["level"] or 0),
            a["onset"] or datetime.max.replace(tzinfo=now.tzinfo),
        )
    )
    return active


def _fmt(value: datetime | None) -> str:
    return value.strftime("%d.%m. %H:%M") if value else "?"


def short_text(region_name: str, warning: dict[str, Any]) -> str:
    """Deterministic short message built only from official fields."""
    level = LEVEL_NAMES.get(warning["level"] or 0, "?")
    hazard = HAZARDS.get(warning["type_id"] or 0) or warning["event"] or "upozorenje"
    when = (
        f"od {_fmt(warning['onset'])} do {_fmt(warning['expires'])}"
        if warning["phase"] == "announced" or warning["expires"]
        else f"od {_fmt(warning['onset'])}"
    )
    state = "najavljeno" if warning["phase"] == "announced" else "na snazi"
    return f"{region_name}: {level} upozorenje, {hazard} ({state}), {when}."


def public(warning: dict[str, Any], limit: int = 280) -> dict[str, Any]:
    """JSON-safe copy for entity attributes and events."""
    out: dict[str, Any] = {}
    for key, value in warning.items():
        if isinstance(value, datetime):
            out[key] = value.isoformat()
        elif isinstance(value, str) and len(value) > limit:
            out[key] = value[: limit - 1] + "…"
        else:
            out[key] = value
    out["level_name"] = LEVEL_NAMES.get(warning.get("level") or 0)
    out["hazard"] = HAZARDS.get(warning.get("type_id") or 0)
    return out


def new_memory() -> dict[str, Any]:
    """Empty dedup memory."""
    return {"baseline_done": False, "ids": {}, "lineages": {}}


def _event(
    kind: str, region: str, name: str, warning: dict[str, Any], **extra: Any
) -> dict[str, Any]:
    level = warning.get("level") or 0
    return {
        "kind": kind,
        "region": name,
        "emma_id": region,
        "priority": "crveno" if level >= 4 else "visok" if level == 3 else "normalan",  # noqa: PLR2004
        "text": short_text(name, warning),
        "warning": public(warning),
        **extra,
    }


def evaluate(  # noqa: PLR0912, PLR0913
    memory: dict[str, Any],
    active: list[dict[str, Any]],
    parsed: dict[str, Any],
    region: str,
    name: str,
    now: datetime,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Compare the current warnings with memory; return (events, new memory).

    Only call with a successful, valid feed: a failed fetch must never close
    or clear anything.
    """
    mem = {
        "baseline_done": memory.get("baseline_done", False),
        "ids": dict(memory.get("ids", {})),
        "lineages": {k: dict(v) for k, v in memory.get("lineages", {}).items()},
    }
    baseline = not mem["baseline_done"]
    events: list[dict[str, Any]] = []
    current: set[str] = set()

    for warning in active:
        lineage = next(
            (mem["ids"][r] for r in warning["references"] if r in mem["ids"]),
            warning["identifier"],
        )
        current.add(lineage)
        mem["ids"][warning["identifier"]] = lineage
        prev = mem["lineages"].get(lineage)
        snap = {
            "identifier": warning["identifier"],
            "event": warning["event"],
            "level": warning["level"],
            "phase": warning["phase"],
            "onset": warning["onset"].isoformat() if warning["onset"] else None,
            "expires": warning["expires"].isoformat() if warning["expires"] else None,
            "status": "open",
            "last_seen": now.isoformat(),
            "closed_at": None,
        }
        kind = None
        extra: dict[str, Any] = {}
        if prev is None or prev.get("status") != "open":
            kind = "new"
        elif prev["identifier"] != warning["identifier"]:
            old, cur = prev.get("level") or 0, warning["level"] or 0
            if cur > old:
                kind = "escalation"
            elif cur < old:
                kind = "deescalation"
            elif prev.get("expires") != snap["expires"]:
                later = (snap["expires"] or "") > (prev.get("expires") or "")
                kind = "extended" if later else "shortened"
            else:
                kind = "changed"
            extra["previous_level"] = old
        elif prev.get("phase") == "announced" and warning["phase"] == "active":
            kind = "started"
        mem["lineages"][lineage] = snap
        if kind:
            events.append(
                _event(kind, region, name, warning, baseline=baseline, **extra)
            )

    for lineage, snap in mem["lineages"].items():
        if snap.get("status") != "open" or lineage in current:
            continue
        expires = parse_time(
            snap.get("expires"), cast("tzinfo", now.tzinfo or now.astimezone().tzinfo)
        )
        if snap["identifier"] in parsed["cancelled"]:
            kind = "cancelled"
        elif expires is not None and expires <= now:
            kind = "ended"
        else:
            kind = "removed"  # vanished from the feed without a cancel
        snap["status"] = "closed"
        snap["closed_at"] = now.isoformat()
        stub = {
            "identifier": snap["identifier"],
            "references": [],
            "event": snap.get("event"),
            "level": snap.get("level"),
            "type_id": None,
            "phase": snap.get("phase"),
            "onset": parse_time(snap.get("onset"), cast("tzinfo", now.tzinfo)),
            "expires": expires,
        }
        events.append(_event(kind, region, name, stub, baseline=baseline))

    # Forget warnings that ended long ago (no stale warnings after weeks).
    for lineage in [
        k
        for k, v in mem["lineages"].items()
        if v.get("status") == "closed"
        and (c := parse_time(v.get("closed_at"), cast("tzinfo", now.tzinfo)))
        and now - c > KEEP_CLOSED
    ]:
        del mem["lineages"][lineage]
    mem["ids"] = {i: lin for i, lin in mem["ids"].items() if lin in mem["lineages"]}
    mem["baseline_done"] = True
    return events, mem
