"""onus.yaml parsing and validation.

This module is where the three invariants are enforced. All three fail at load
time, before any grading runs, because a harness that discovers its own
misconfiguration halfway through a run has already wasted the engineer's trust.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from onus.files import read_yaml
from onus.metrics import AGGREGATIONS
from onus.registry import build_grader
from onus.types import Grader, OnusConfigError

_NEEDS_POSITIVE = ("precision", "recall")
_METRIC_KEYS = {"from", "aggregate", "positive"}
_GATE_KEYS = {"floor", "zero_tolerance", "positive_control", "drop"}
_TOP_LEVEL_KEYS = {"loader", "loader_args", "graders", "metrics", "gates"}


def _reject_unknown_keys(body: Mapping[str, Any], known: set[str], where: str) -> None:
    # Unknown parameters are already rejected in build_grader, with the rationale
    # that a typo in a threshold parameter must not quietly grade with the default.
    # A typo here is worse: `gate:` (singular) leaves `gates` entirely unset, so
    # nothing can ever fail, and `floor:` inside a metric body is silently ignored.
    unknown = sorted(set(body) - known)
    if unknown:
        raise OnusConfigError(f"{where} has unknown key(s) {unknown}; accepted: {sorted(known)}")


@dataclass(frozen=True)
class MetricSpec:
    name: str
    source: str
    aggregate: str
    positive: str | None = None


@dataclass(frozen=True)
class GateSpec:
    metric: str
    floor: float | None = None
    zero_tolerance: bool = False
    positive_control: str | None = None
    drop: float | None = None


@dataclass(frozen=True)
class Config:
    loader: str
    loader_args: Mapping[str, Any]
    graders: Mapping[str, Grader]
    metrics: tuple[MetricSpec, ...]
    gates: tuple[GateSpec, ...]

    @property
    def gated_grader_labels(self) -> frozenset[str]:
        """Grader labels backing at least one gate, directly or as a positive control.

        A report has to tell a real gate failure apart from a partial score on a
        metric nobody gates (Fix 3): `claim_support_mean` reading 0.9 is fine to
        report, but misleading to show as "failing" when nothing in onus.yaml
        ever fails a build over it. A zero-tolerance gate's positive control is
        included because a failure there sinks the gate just as surely as the
        counted metric itself.
        """
        gated_metrics = {g.metric for g in self.gates} | {
            g.positive_control for g in self.gates if g.positive_control
        }
        by_name = {m.name: m for m in self.metrics}
        return frozenset(
            by_name[name].source for name in gated_metrics if name in by_name
        )

    @property
    def drop_gate_metrics(self) -> tuple[str, ...]:
        """Metric names carrying a `drop` gate, in declaration order.

        A `drop` gate asks a question about history — "did this get worse than
        before" — that an invocation with no baseline cannot answer. This is
        what names the gates in that error (see grade.grade's case-1 check),
        so the answer lives on Config rather than being recomputed at the call
        site.
        """
        return tuple(g.metric for g in self.gates if g.drop is not None)


def _require_mapping(raw: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping):
        raise OnusConfigError(f"{where} must be a mapping, got {type(raw).__name__}")
    return raw


def _parse_graders(raw: Any) -> dict[str, Grader]:
    if not isinstance(raw, list) or not raw:
        raise OnusConfigError("'graders' must be a non-empty list")
    graders: dict[str, Grader] = {}
    for i, entry in enumerate(raw):
        if isinstance(entry, str):
            entry = {"grader": entry, "name": entry}
        entry = _require_mapping(entry, f"graders[{i}]")
        label = entry.get("name") or entry.get("grader")
        if not isinstance(label, str) or not label:
            raise OnusConfigError(f"graders[{i}] needs a 'name' or 'grader': {dict(entry)!r}")
        if label in graders:
            raise OnusConfigError(f"duplicate grader label {label!r}")
        spec = dict(entry)
        spec.setdefault("grader", label)
        graders[label] = build_grader(spec)
    return graders


def _parse_metrics(raw: Any, graders: Mapping[str, Grader]) -> tuple[MetricSpec, ...]:
    raw = _require_mapping(raw, "'metrics'")
    if not raw:
        raise OnusConfigError("'metrics' must not be empty")
    out: list[MetricSpec] = []
    for name, body in raw.items():
        body = _require_mapping(body, f"metric {name!r}")
        _reject_unknown_keys(body, _METRIC_KEYS, f"metric {name!r}")
        source = body.get("from")
        if source not in graders:
            raise OnusConfigError(
                f"metric {name!r} reads from unknown grader {source!r}; "
                f"configured graders: {sorted(graders)}"
            )
        aggregation = body.get("aggregate")
        if aggregation not in AGGREGATIONS:
            raise OnusConfigError(
                f"metric {name!r} has unknown aggregate {aggregation!r}; expected one of {AGGREGATIONS}"
            )
        positive = body.get("positive")
        if aggregation in _NEEDS_POSITIVE and not positive:
            raise OnusConfigError(
                f"metric {name!r} uses {aggregation!r} and so requires a 'positive' class"
            )
        if aggregation not in _NEEDS_POSITIVE and positive:
            # Silently accepting it would leave the author believing they gated the
            # named class, when `mean`/`rate`/`sum` never look at `positive` at all —
            # `{aggregate: rate, positive: abstained}` reports overall route accuracy,
            # not the abstained-class rate the author believes they configured.
            raise OnusConfigError(
                f"metric {name!r} sets 'positive' but aggregate {aggregation!r} does not "
                f"use it; only {_NEEDS_POSITIVE} do"
            )
        out.append(MetricSpec(name=name, source=source, aggregate=aggregation, positive=positive))
    return tuple(out)


def _parse_gates(raw: Any, metrics: Mapping[str, MetricSpec]) -> tuple[GateSpec, ...]:
    raw = _require_mapping(raw or {}, "'gates'")
    out: list[GateSpec] = []
    for name, body in raw.items():
        body = _require_mapping(body, f"gate {name!r}")
        _reject_unknown_keys(body, _GATE_KEYS, f"gate {name!r}")
        if name not in metrics:
            raise OnusConfigError(
                f"gate {name!r} names no configured metric; configured: {sorted(metrics)}"
            )
        floor = body.get("floor")
        zero_tolerance = bool(body.get("zero_tolerance", False))
        drop = body.get("drop")
        kinds_set = sum([floor is not None, zero_tolerance, drop is not None])
        if kinds_set != 1:
            raise OnusConfigError(
                f"gate {name!r} needs exactly one of 'floor', 'zero_tolerance', or 'drop'"
            )
        if floor is not None:
            try:
                floor = float(floor)
            except (TypeError, ValueError) as exc:
                # A bare ValueError would escape the command line's OnusError handler.
                raise OnusConfigError(
                    f"gate {name!r}: floor {floor!r} is not a number"
                ) from exc
            if not math.isfinite(floor):
                # YAML 1.1 parses `.nan`/`.inf` as real floats, not a ValueError, so
                # the float() guard above never catches this. `value < nan` is `False`
                # for every value, so a NaN floor could never fail regardless of how
                # far the metric collapsed -- the same vacuous-pass shape already
                # guarded against for `drop`. Caught by testing this directly.
                raise OnusConfigError(
                    f"gate {name!r}: floor {floor!r} is not a finite number"
                )
        if drop is not None:
            try:
                drop = float(drop)
            except (TypeError, ValueError) as exc:
                raise OnusConfigError(
                    f"gate {name!r}: drop {drop!r} is not a number"
                ) from exc
            if not math.isfinite(drop):
                # YAML 1.1 parses `.nan`/`.inf` as real floats, not a ValueError, so
                # the float() guard above never catches this. A NaN drop is a worse
                # version of the negative case below: `value < baseline - nan` is
                # `False` for every value, so the gate could never fail regardless
                # of how far the metric collapsed. Caught by testing this directly.
                raise OnusConfigError(
                    f"gate {name!r}: drop {drop!r} is not a finite number"
                )
            if drop < 0:
                # A negative allowance would silently never fire: a metric can only
                # ever be an infinite amount above its baseline, never below by a
                # negative number, so `< baseline - (-x)` never triggers.
                raise OnusConfigError(
                    f"gate {name!r}: drop {drop!r} is negative; a negative allowance "
                    "would never fire"
                )
        control = body.get("positive_control")
        if zero_tolerance:
            # Invariant 3.1 — a gate that can pass by doing nothing is not a gate.
            # grade.py enforces at run time that this control actually reads 1.0.
            if not control:
                raise OnusConfigError(
                    f"zero-tolerance gate {name!r} must name a 'positive_control' metric "
                    "proving the check was live; a count of zero is otherwise "
                    "indistinguishable from a check that never ran"
                )
            if control == name:
                raise OnusConfigError(f"gate {name!r} cannot be its own positive_control")
            if control not in metrics:
                raise OnusConfigError(
                    f"gate {name!r}: positive_control {control!r} names no configured metric"
                )
        elif control:
            # Silently ignoring it would leave the author believing they had a
            # control. Only a zero-tolerance gate can pass by doing nothing, so
            # only a zero-tolerance gate has anything for a control to prove.
            raise OnusConfigError(
                f"gate {name!r} sets 'positive_control' but is not a zero-tolerance gate; "
                "a non-zero-tolerance gate cannot pass vacuously, so a control would "
                "prove nothing"
            )
        out.append(
            GateSpec(
                metric=name,
                floor=floor,
                zero_tolerance=zero_tolerance,
                positive_control=control,
                drop=drop,
            )
        )
    return tuple(out)


def _check_determinism(
    gates: tuple[GateSpec, ...], metrics: Mapping[str, MetricSpec], graders: Mapping[str, Grader]
) -> None:
    """Invariant 3.2 — only a deterministic grader may hold a blocking gate."""
    for gate in gates:
        for metric_name in filter(None, (gate.metric, gate.positive_control)):
            grader = graders[metrics[metric_name].source]
            if not grader.deterministic:
                raise OnusConfigError(
                    f"gate {gate.metric!r} depends on metric {metric_name!r}, whose "
                    f"grader {grader.name!r} is not deterministic. Non-deterministic "
                    "graders may be reported but never gated: a build that fails for a "
                    "reason it cannot reproduce stops being believed."
                )


def load_config(path: str | Path) -> Config:
    raw = _require_mapping(read_yaml(path, "config"), f"{path}")
    _reject_unknown_keys(raw, _TOP_LEVEL_KEYS, f"{path}")
    loader = raw.get("loader")
    if not isinstance(loader, str) or not loader:
        raise OnusConfigError("'loader' must be a registered loader name")
    loader_args = dict(_require_mapping(raw.get("loader_args", {}), "'loader_args'"))
    graders = _parse_graders(raw.get("graders"))
    metrics = _parse_metrics(raw.get("metrics"), graders)
    by_name = {m.name: m for m in metrics}
    gates = _parse_gates(raw.get("gates"), by_name)
    _check_determinism(gates, by_name, graders)
    return Config(
        loader=loader, loader_args=loader_args, graders=graders, metrics=metrics, gates=gates
    )
