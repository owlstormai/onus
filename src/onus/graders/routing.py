"""Exact-match graders for a routing decision and for named classification labels.

Both record `predicted` and `expected` in the verdict's labels, which is what the
precision and recall aggregations consume.

Both compare `str(predicted) == str(expected)` rather than raw values. That is
deliberate leniency: a golden set is YAML and a trace is JSON, so the same logical
value can arrive as `1` from one and `"1"` from the other. Coercing both sides keeps
a serialization difference from being reported as a quality regression.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from onus.registry import register_grader
from onus.types import Item, Observation, OnusConfigError, Unevaluable, Verdict


@register_grader
@dataclass(frozen=True)
class ExpectRoute:
    """The system's routing decision equals the item's expected route."""

    expect_key: str = "route"

    name: ClassVar[str] = "expect_route"
    reads: ClassVar[tuple[str, ...]] = ("route",)
    deterministic: ClassVar[bool] = True

    def __call__(self, item: Item, obs: Observation) -> Verdict:
        expected = item.expect.get(self.expect_key)
        if expected is None:
            return Verdict(self.name, item.id, None, "item expects no route")
        predicted = obs.require("route", self.name)
        matched = str(predicted) == str(expected)
        return Verdict(
            self.name,
            item.id,
            1.0 if matched else 0.0,
            f"expected route {expected!r}, got {predicted!r}",
            labels={"predicted": str(predicted), "expected": str(expected)},
        )


@register_grader
@dataclass(frozen=True)
class ExpectLabel:
    """One named label from the trace equals the item's expectation for it.

    `label` names the key inside the trace's `labels` mapping. `expect_key`
    defaults to the same name, so an account expecting `risk: high` is graded
    against `labels.risk` with no configuration.
    """

    label: str
    expect_key: str | None = None

    name: ClassVar[str] = "expect_label"
    reads: ClassVar[tuple[str, ...]] = ("labels",)
    deterministic: ClassVar[bool] = True

    def __post_init__(self) -> None:
        # Required above, so omission is caught by build_grader. This catches the
        # other case: an explicitly empty label, which would read `labels[""]` —
        # absent on every item — and report a whole run unevaluable.
        if not self.label:
            raise OnusConfigError(f"{self.name} requires a non-empty 'label' parameter")

    def __call__(self, item: Item, obs: Observation) -> Verdict:
        key = self.expect_key or self.label
        expected = item.expect.get(key)
        if expected is None:
            return Verdict(self.name, item.id, None, f"item expects no {key!r}")
        labels = obs.require("labels", self.name)
        if self.label not in labels or labels[self.label] is None:
            raise Unevaluable(item.id, self.name, f"labels.{self.label}")
        predicted = labels[self.label]
        matched = str(predicted) == str(expected)
        return Verdict(
            self.name,
            item.id,
            1.0 if matched else 0.0,
            f"expected {self.label}={expected!r}, got {predicted!r}",
            labels={"predicted": str(predicted), "expected": str(expected)},
        )
