"""The scorecard only reads, counts honestly and says what it cannot measure."""

# ruff: noqa: S101
from __future__ import annotations

from types import SimpleNamespace

from custom_components.home_generative_agent.hga_new import quality
from custom_components.home_generative_agent.hga_new import runtime as rtm
from custom_components.home_generative_agent.hga_new.gateway.audit import AuditLog
from custom_components.home_generative_agent.hga_new.memory import MemoryStore
from custom_components.home_generative_agent.hga_new.planning import (
    Planner,
    TrendTracker,
)


def fake_runtime(**kw):  # noqa: ANN003
    router = SimpleNamespace(
        quota=SimpleNamespace(
            snapshot=lambda: {
                "m": {"requests": 4, "failures": 1, "rate_limited": 0, "tokens": 90}
            }
        )
    )
    base = {
        "audit": AuditLog(None),
        "memory": MemoryStore(None),
        "router": router,
        "logic": None,
        "orchestrator": None,
        "planner": None,
        "health": None,
    }
    base.update(kw)
    return SimpleNamespace(**base)


def test_decisions_count_outcomes_and_unknowns_stay_none() -> None:
    rt = fake_runtime()
    for ev in ("verified", "verified", "failed", "denied"):
        rt.audit.record(ev)
    rep = quality.build_report(rt)["1_decisions"]
    assert rep["executed_ok"] == 2
    assert rep["failed"] == 1
    assert rep["success_rate"] == 0.667
    assert rep["agreement_with_the_user"] is None


def test_memory_hit_rate_counts_lookups_but_reading_the_card_does_not() -> None:
    rt = fake_runtime()
    rt.memory.remember("semantic", "svetlo dnevna soba", source="t", tags=["house"])
    rt.memory.recall("svetlo")
    rt.memory.recall("nepostojece")
    before = dict(rt.memory.stats)
    quality.build_report(rt)  # must not look like use
    assert rt.memory.stats == before
    rep = quality.build_report(rt)["3_memory"]
    assert rep["lookups"] == 2
    assert rep["hit_rate"] == 0.5


def test_learning_does_not_count_its_own_reading_as_use() -> None:
    rt = fake_runtime()
    rt.memory.remember(
        "procedural", "x: 3 od 3", source="t", tags=["learned"], key="learned-1"
    )
    quality.build_report(rt)
    quality.build_report(rt)
    assert rt.memory.peek(["learned"])[0].uses == 0


def test_prediction_counts_proposals_and_leaves_precision_open() -> None:
    clock = SimpleNamespace(t=10_000.0)
    tr = TrendTracker(clock=lambda: clock.t)
    for i in range(12):
        tr.add("t", 24.0 - i * 0.1, ts=clock.t - (12 - i) * 300)
    pl = Planner(tr, keys={"indoor_temp": "t"}, clock=lambda: clock.t)
    pl.evaluate()
    rep = quality.build_report(fake_runtime(planner=pl))["5_prediction"]
    assert rep["proposed"] == 1
    assert rep["open_now"] == 1
    assert rep["precision"] is None


def test_problem_solving_measures_time_to_resolve() -> None:
    rt = fake_runtime()
    rt.audit.record("incident_opened", key="a")
    rt.audit.record("incident_resolved", key="a")
    rep = quality.build_report(rt)["6_problem_solving"]
    assert rep["incidents_opened"] == 1
    assert rep["incidents_resolved"] == 1
    assert rep["median_minutes_to_resolve"] is not None
    assert rep["root_cause_found_by_the_brain"] is None


def test_efficiency_reports_model_calls_and_what_it_cannot_count() -> None:
    rt = fake_runtime()
    rt.audit.record("duplicate")
    rep = quality.build_report(rt)["7_efficiency"]
    assert rep["model_requests_since_restart"] == 4
    assert rep["duplicate_calls_blocked"] == 1
    assert rep["legacy_embedding_calls"] is None


def test_one_scorecard_a_day_is_kept_for_the_trend() -> None:
    rt = fake_runtime()
    rtm._daily_scorecard(rt)
    rtm._daily_scorecard(rt)
    kept = rt.memory.peek(["quality"])
    assert len(kept) == 1
    assert "success_rate" in kept[0].data["summary"]


def test_context_lists_the_sentences_nobody_understood() -> None:
    rt = fake_runtime(orchestrator=SimpleNamespace(routes={"lights": 1}, unrouted=3))
    for text in ("hladno mi je", "ugasi sve", "hladno mi je"):
        rt.audit.record("orchestrator_unrouted", source="telegram", text=text)
    rt.audit.record("orchestrator_routed", source="telegram", text="kolika je vlaga")
    rep = quality.build_report(rt)["4_context"]
    assert rep["not_understood_examples"] == ["hladno mi je", "ugasi sve"]
    assert rep["requests_not_understood"] == 3
