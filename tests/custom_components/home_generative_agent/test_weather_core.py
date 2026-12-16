# ruff: noqa: S101, PT018, ANN202, PLR0913, PLC0415, RUF059
"""Tests for the MeteoAlarm parser and decision engine (sample data only)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from custom_components.home_generative_agent import weather_core as wc

TZ = timezone(timedelta(hours=1))
NOW = datetime(2026, 12, 16, 23, 0, tzinfo=TZ)
REG = "RS003"


def _alert(
    ident,
    level=2,
    type_id=4,
    *,
    area="RS003",
    refs="",
    msg="Alert",
    onset="2026-12-17T00:00:00+01:00",
    expires="2026-12-17T23:59:59+01:00",
    status="Actual",
    lang="sr-Latn",
):
    names = {2: "yellow", 3: "orange", 4: "red", 1: "green"}
    return {
        "uuid": ident,
        "alert": {
            "identifier": ident,
            "msgType": msg,
            "status": status,
            "references": refs,
            "sent": "2026-12-16T22:00:00+01:00",
            "info": [
                {
                    "language": "en-GB",
                    "event": "EN",
                    "headline": "EN head",
                    "onset": onset,
                    "expires": expires,
                    "parameter": [
                        {
                            "valueName": "awareness_level",
                            "value": f"{level}; {names[level]}; x",
                        },
                        {"valueName": "awareness_type", "value": f"{type_id}; t"},
                    ],
                    "area": [
                        {
                            "areaDesc": "Belgrade",
                            "geocode": [{"valueName": "EMMA_ID", "value": area}],
                        }
                    ],
                },
                {
                    "language": lang,
                    "event": "Magla",
                    "headline": "SR head",
                    "description": "opis",
                    "onset": onset,
                    "expires": expires,
                    "parameter": [
                        {
                            "valueName": "awareness_level",
                            "value": f"{level}; {names[level]}; x",
                        },
                        {"valueName": "awareness_type", "value": f"{type_id}; t"},
                    ],
                    "area": [
                        {
                            "areaDesc": "Beograd",
                            "geocode": [{"valueName": "EMMA_ID", "value": area}],
                        }
                    ],
                },
            ],
        },
    }


def _run(feed, mem=None, now=NOW):
    parsed = wc.parse_feed({"warnings": feed}, REG, TZ)
    active = wc.resolve_active(parsed, now)
    events, mem = wc.evaluate(
        mem or wc.new_memory(), active, parsed, REG, "Beograd", now
    )
    return active, events, mem


def test_picks_serbian_latin_and_region_only():
    active, _, _ = _run([_alert("a1"), _alert("a2", area="RS005")])
    assert [a["identifier"] for a in active] == ["a1"]
    assert active[0]["event"] == "Magla" and active[0]["phase"] == "announced"


def test_green_expired_and_nonactual_ignored():
    feed = [
        _alert("g", 1),
        _alert("e", expires="2026-12-16T10:00:00+01:00"),
        _alert("t", status="Test"),
    ]
    active, events, _ = _run(feed)
    assert active == [] and events == []


def test_bad_feed_raises():
    for bad in (None, {}, {"warnings": "x"}, []):
        try:
            wc.parse_feed(bad, REG, TZ)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_new_then_no_duplicate_then_baseline_flag():
    _, ev, mem = _run([_alert("a1")])
    assert [e["kind"] for e in ev] == ["new"] and ev[0]["baseline"] is True
    _, ev2, mem = _run([_alert("a1")], mem)
    assert ev2 == []


def test_update_escalation_extension_change():
    _, _, mem = _run([_alert("a1")])
    _, ev, mem = _run(
        [
            _alert("a1"),
            _alert("a2", 3, refs="x,a1,2026-12-16T22:00:00+01:00", msg="Update"),
        ],
        mem,
    )
    assert [e["kind"] for e in ev] == ["escalation"] and ev[0]["previous_level"] == 2
    _, ev, mem = _run(
        [
            _alert(
                "a3",
                3,
                refs="x,a2,t",
                msg="Update",
                expires="2026-12-18T12:00:00+01:00",
            )
        ],
        mem,
    )
    assert [e["kind"] for e in ev] == ["extended"]
    _, ev, mem = _run(
        [
            _alert(
                "a4",
                2,
                refs="x,a3,t",
                msg="Update",
                expires="2026-12-18T12:00:00+01:00",
            )
        ],
        mem,
    )
    assert [e["kind"] for e in ev] == ["deescalation"]


def test_started_when_onset_passes():
    _, _, mem = _run([_alert("a1")])
    later = NOW + timedelta(hours=2)
    _, ev, _ = _run([_alert("a1")], mem, later)
    assert [e["kind"] for e in ev] == ["started"]


def test_cancel_end_and_removed():
    _, _, mem = _run([_alert("a1")])
    cancel = _alert("c1", msg="Cancel", refs="x,a1,t", area="RS999")
    _, ev, _ = _run([cancel], mem)
    assert [e["kind"] for e in ev] == ["cancelled"]
    _, _, mem = _run([_alert("a1")])
    _, ev, _ = _run([], mem, NOW + timedelta(days=2))
    assert [e["kind"] for e in ev] == ["ended"]
    _, _, mem = _run([_alert("a1")])
    _, ev, _ = _run([], mem)
    assert [e["kind"] for e in ev] == ["removed"]


def test_closed_not_repeated_and_pruned():
    _, _, mem = _run([_alert("a1")])
    _, ev, mem = _run([], mem, NOW + timedelta(days=2))
    _, ev2, mem = _run([], mem, NOW + timedelta(days=2, hours=1))
    assert ev2 == []
    _, _, mem = _run([], mem, NOW + timedelta(days=5))
    assert mem["lineages"] == {}


def test_multiple_warnings_sorted_by_level_then_onset():
    feed = [
        _alert("y1", 2, 4),
        _alert("r1", 4, 1),
        _alert("o1", 3, 3, onset="2026-12-16T12:00:00+01:00"),
    ]
    active, ev, _ = _run(feed)
    assert [a["identifier"] for a in active] == ["r1", "o1", "y1"]
    assert {e["priority"] for e in ev} == {"crveno", "visok", "normalan"}
    assert active[1]["phase"] == "active"


def test_other_region_never_reported_as_belgrade():
    active, ev, _ = _run([_alert("s1", 3, area="RS005"), _alert("s2", 4, area="RS007")])
    assert active == [] and ev == []


def test_memory_survives_restart_as_json():
    import json

    _, _, mem = _run([_alert("a1")])
    mem = json.loads(json.dumps(mem))
    _, ev, _ = _run([_alert("a1")], mem)
    assert ev == []


def test_text_change_and_shortened():
    _, _, mem = _run([_alert("a1", expires="2026-12-18T12:00:00+01:00")])
    _, ev, mem = _run(
        [
            _alert(
                "a2", refs="x,a1,t", msg="Update", expires="2026-12-17T12:00:00+01:00"
            )
        ],
        mem,
    )
    assert [e["kind"] for e in ev] == ["shortened"]
    _, ev, _ = _run(
        [
            _alert(
                "a3", refs="x,a2,t", msg="Update", expires="2026-12-17T12:00:00+01:00"
            )
        ],
        mem,
    )
    assert [e["kind"] for e in ev] == ["changed"]


def test_short_text_uses_official_fields_only():
    active, _, _ = _run([_alert("a1", 3, 1)])
    text = wc.short_text("Beograd", active[0])
    assert "narandžasto" in text and "vetar" in text and "najavljeno" in text
