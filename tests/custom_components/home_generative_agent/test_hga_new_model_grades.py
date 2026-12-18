"""Tests for the router's model grades."""

from __future__ import annotations

from custom_components.home_generative_agent.hga_new.model_router.quota import (
    QuotaTracker,
)
from custom_components.home_generative_agent.hga_new.model_router.router import (
    ModelRouter,
    ModelSpec,
    TaskProfile,
)


class _Adapter:
    """Never called: only the order of the candidates is tested."""


def _router() -> ModelRouter:
    profiles = frozenset(TaskProfile)
    specs = [
        ModelSpec(provider="p", model="a", profiles=profiles, priority=0),
        ModelSpec(provider="p", model="b", profiles=profiles, priority=1),
    ]
    return ModelRouter({"p": _Adapter()}, specs, QuotaTracker())  # type: ignore[dict-item]


def test_bad_model_goes_behind_and_can_be_avoided() -> None:
    """A model that is often wrong is tried last; ``avoid`` skips a model."""
    router = _router()
    order = [s.model for s in router.candidates(TaskProfile.FAST)[0]]
    assert order == ["a", "b"]
    for _ in range(6):
        router.grade("p/a", good=False)
    order = [s.model for s in router.candidates(TaskProfile.FAST)[0]]
    assert order == ["b", "a"]
    only = router.candidates(TaskProfile.FAST, avoid=frozenset({"p/b"}))[0]
    assert [s.model for s in only] == ["a"]


def test_preferred_model_goes_first() -> None:
    """A preferred name part moves a model to the front of the order."""
    router = _router()
    first = router.candidates(TaskProfile.FAST, prefer=("p/b",))[0]
    assert [s.model for s in first] == ["b", "a"]
