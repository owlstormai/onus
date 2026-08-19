"""Zero-tolerance counters and the positive controls that keep them honest.

A gate of the form `count == 0` passes when the system does nothing at all. That
is why this grader never skips an item and why the configuration layer refuses a
zero-tolerance gate that names no positive control.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from onus.registry import register_grader
from onus.types import Item, Observation, OnusConfigError, Unevaluable, Verdict


@register_grader
@dataclass(frozen=True)
class ZeroToleranceCount:
    """Read one numeric or boolean label per item.

    `expect_zero=True` (the default) grades the count as clean only at zero — use
    it for leaks, violations, and breaches. `expect_zero=False` grades a truthy
    value as clean — use it for the positive control that proves the check ran.
    """

    label: str
    expect_zero: bool = True

    name: ClassVar[str] = "zero_tolerance_count"
    reads: ClassVar[tuple[str, ...]] = ("labels",)
    deterministic: ClassVar[bool] = True

    def __post_init__(self) -> None:
        # Required above, so omission is caught by build_grader. This catches the
        # other case: an explicitly empty label, which would read `labels[""]` for
        # every item and report every one unevaluable.
        if not self.label:
            raise OnusConfigError(f"{self.name} requires a non-empty 'label' parameter")

    def __call__(self, item: Item, obs: Observation) -> Verdict:
        labels = obs.require("labels", self.name)
        if self.label not in labels or labels[self.label] is None:
            raise Unevaluable(item.id, self.name, f"labels.{self.label}")
        raw = labels[self.label]
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            # A bare ValueError here would escape the command line's OnusError
            # handler. A non-numeric count is a trace the harness cannot judge.
            raise Unevaluable(
                item.id, self.name, f"labels.{self.label}",
                message=(
                    f"item {item.id!r}: labels.{self.label} is {raw!r}, "
                    "which is not a number or boolean"
                ),
            ) from exc
        clean = value == 0.0 if self.expect_zero else value != 0.0
        wanted = "0" if self.expect_zero else "non-zero"
        return Verdict(
            self.name,
            item.id,
            1.0 if clean else 0.0,
            f"{self.label}={raw!r} (wanted {wanted})",
            value=value,
        )
