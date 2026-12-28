"""
Rules: what to read, when it holds, what would follow.

A rule is plain data plus one pure function. Its inputs name the entities (one
or several sensors that together form one fact) and how to combine them. The
engine reads them, drops the ones it cannot trust, requires a quorum, and only
then asks the rule's ``when``. A rule never calls Home Assistant; it names the
action it would take and the engine sends that through the Tool Gateway.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from .readings import Reading, read

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.core import HomeAssistant

_NUMERIC_AGG = {
    "mean": statistics.fmean,
    "min": min,
    "max": max,
    "median": statistics.median,
}
_STATE_AGG = ("first", "any_on", "all_on")


@dataclass(frozen=True, slots=True)
class Input:
    """One named fact built from one or more entities."""

    name: str
    entities: tuple[str, ...]
    numeric: bool = True
    agg: str = "mean"  # numeric: mean|min|max|median; state: first|any_on|all_on
    quorum: int = 1  # how many entities must be usable
    max_age_s: float | None = 3600.0  # None: a value that rarely changes is fine
    plausible: tuple[float, float] | None = None
    optional: bool = False  # an unusable optional input does not stop the rule

    def __post_init__(self) -> None:
        """Reject a combination that cannot be computed."""
        allowed = tuple(_NUMERIC_AGG) if self.numeric else _STATE_AGG
        if self.agg not in allowed:
            msg = f"input {self.name}: agg {self.agg!r} not in {allowed}"
            raise ValueError(msg)
        if not self.entities or not 1 <= self.quorum <= len(self.entities):
            msg = f"input {self.name}: quorum must be 1..{len(self.entities)}"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class Fact:
    """An input after reading: its value, and which sensors were (not) used."""

    name: str
    value: float | str | bool | None
    usable: bool
    used: tuple[Reading, ...] = ()
    dropped: tuple[Reading, ...] = ()

    def note(self) -> str:
        """Return a one-line account of the sensors behind this fact."""
        bad = "; ".join(r.why() for r in self.dropped)
        shown = "n/a" if self.value is None else self.value
        return f"{self.name}={shown}" + (f" (odbačeno: {bad})" if bad else "")


class Facts:
    """The facts of one evaluation, by name."""

    def __init__(self, items: dict[str, Fact]) -> None:
        """Hold the facts."""
        self._items = items

    def __getitem__(self, name: str) -> Fact:
        """Return a fact (KeyError for a name the rule did not declare)."""
        return self._items[name]

    def num(self, name: str) -> float | None:
        """Return a usable numeric fact, else None."""
        f = self._items[name]
        return (
            float(f.value) if f.usable and isinstance(f.value, (int, float)) else None
        )

    def state(self, name: str) -> str | bool | None:
        """Return a usable state fact, else None."""
        f = self._items[name]
        return (
            cast("str | bool", f.value)
            if f.usable and not isinstance(f.value, float)
            else None
        )

    def items(self) -> dict[str, Fact]:
        """Return all facts."""
        return dict(self._items)

    def summary(self) -> list[str]:
        """Return one line per fact (for the decision's reasons)."""
        return [f.note() for f in self._items.values()]


@dataclass(frozen=True, slots=True)
class ActionSpec:
    """The physical action a true rule would take."""

    domain: str
    service: str
    entity_ids: tuple[str, ...]
    data: dict[str, Any] = field(default_factory=dict)

    def signature(self) -> tuple[Any, ...]:
        """Return what makes two actions the same (used to find conflicts)."""
        return (
            self.domain,
            self.service,
            tuple(sorted(self.entity_ids)),
            tuple(sorted((k, repr(v)) for k, v in self.data.items())),
        )


@dataclass(frozen=True, slots=True)
class Rule:
    """A deterministic rule."""

    id: str
    description: str
    inputs: tuple[Input, ...]
    when: Callable[[Facts], bool | None]  # None: the rule cannot tell
    action: ActionSpec | None = None
    priority: int = 50  # higher wins a conflict
    hold_s: float = 0.0  # the condition must hold this long
    cooldown_s: float = 300.0  # at least this long between two actions
    ownership_flag: str | None = None  # input_boolean that must be on to act
    replaces: tuple[str, ...] = ()  # automations this rule is meant to replace
    tolerate: tuple[str, ...] = ()  # automations that merely observe the targets
    owner: str = "logic"

    def entities(self) -> set[str]:
        """Return every entity whose change can change this rule's answer."""
        return {e for i in self.inputs for e in i.entities}


def collect(hass: HomeAssistant, rule: Rule, *, now: float) -> Facts:
    """Read all inputs of ``rule`` and combine the usable readings."""
    items: dict[str, Fact] = {}
    for inp in rule.inputs:
        readings = [
            read(
                hass,
                e,
                now=now,
                numeric=inp.numeric,
                max_age_s=inp.max_age_s,
                plausible=inp.plausible,
            )
            for e in inp.entities
        ]
        good = tuple(r for r in readings if r.ok)
        bad = tuple(r for r in readings if not r.ok)
        if len(good) < inp.quorum:
            items[inp.name] = Fact(inp.name, None, usable=False, used=good, dropped=bad)
            continue
        items[inp.name] = Fact(
            inp.name, _combine(inp, good), usable=True, used=good, dropped=bad
        )
    return Facts(items)


def _combine(inp: Input, good: tuple[Reading, ...]) -> float | str | bool:
    if inp.numeric:
        return float(
            _NUMERIC_AGG[inp.agg]([r.value for r in good if r.value is not None])
        )
    states = [r.state for r in good]
    if inp.agg == "any_on":
        return any(s == "on" for s in states)
    if inp.agg == "all_on":
        return all(s == "on" for s in states)
    return str(states[0])


def blocking(rule: Rule, facts: Facts) -> list[str]:
    """Return why the rule cannot be evaluated (a required input is unusable)."""
    out: list[str] = []
    for inp in rule.inputs:
        f = facts[inp.name]
        if not f.usable and not inp.optional:
            out.append(f.note() + f" (treba {inp.quorum} od {len(inp.entities)})")
    return out
