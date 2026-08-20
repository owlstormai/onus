"""Orchestration: items plus a trace file in, a graded report out.

This module never imports the system under test. That is the whole point of the
file contract: Onus's own tests run on fixtures, and a consumer written in any
language can produce a trace.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

from onus.config import Config
from onus.files import read_text
from onus.metrics import aggregate
from onus.types import EmptyMetric, Item, Observation, OnusConfigError, OnusError, Unevaluable, Verdict


@dataclass(frozen=True)
class GradeReport:
    metrics: Mapping[str, float | None]
    gate_failures: tuple[str, ...]
    verdicts: tuple[Verdict, ...]
    counts: Mapping[str, Mapping[str, int]]
    n_items: int = 0
    errors: tuple[str, ...] = field(default_factory=tuple)
    undefined: Mapping[str, str] = field(default_factory=dict)
    # The baseline value a `drop` gate actually compared against, keyed by metric
    # name — populated only when one was found. The report layer shows this
    # (and the delta it implies) rather than re-deriving it from a second read
    # of history.jsonl.
    baseline: Mapping[str, float] = field(default_factory=dict)
    # Metric names carrying a `drop` gate for which no baseline value was found —
    # a genuine first run, a newly added metric, or an explicit --no-baseline.
    # The gate cannot fail in this state, but that must stay visible rather than
    # look identical to an ordinary pass.
    no_baseline_gates: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        # Two structures, one fact: a metric is undefined iff its value is None. The
        # AGGREGATIONS drift fixed earlier in this codebase was the same shape of bug,
        # so make disagreement impossible to construct rather than merely unlikely.
        none_valued = {name for name, value in self.metrics.items() if value is None}
        if none_valued != set(self.undefined):
            raise ValueError(
                f"metrics with no value {sorted(none_valued)} must match the undefined "
                f"reasons {sorted(self.undefined)}"
            )
        # A metric cannot simultaneously have a known baseline value and be
        # reported as having none — the same shape of drift the check above
        # guards against, one level up.
        overlap = set(self.baseline) & set(self.no_baseline_gates)
        if overlap:
            raise ValueError(
                f"metrics {sorted(overlap)} cannot both have a baseline value and be "
                "listed among no_baseline_gates"
            )

    @property
    def passed(self) -> bool:
        return not self.gate_failures


def load_trace(path: str | Path) -> dict[str, Observation]:
    """Read onus-trace.jsonl into observations keyed by item id."""
    path = Path(path)
    out: dict[str, Observation] = {}
    for lineno, line in enumerate(read_text(path, "trace file").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise Unevaluable.malformed_trace(
                f"{path}: line {lineno} is not valid JSON: {exc}"
            ) from exc
        if not isinstance(record, dict):
            # `42` and `[1, 2]` are valid JSON. Without this they reach .pop() and
            # raise, escaping the command line's OnusError handling — the same guard
            # trajectory.py already carries for its own sub-trace.
            raise Unevaluable.malformed_trace(
                f"{path}: line {lineno} is not a JSON object, got {type(record).__name__}"
            )
        item_id = record.pop("item_id", None)
        if not isinstance(item_id, str) or not item_id:
            raise Unevaluable.malformed_trace(f"{path}: line {lineno} has no 'item_id'")
        if item_id in out:
            raise Unevaluable.malformed_trace(
                f"{path}: line {lineno} duplicates item_id {item_id!r}"
            )
        out[item_id] = Observation(item_id=item_id, data=record)
    return out


def _select(items: Sequence[Item], only: tuple[str, ...] | None, limit: int | None) -> list[Item]:
    chosen = [i for i in items if not only or set(i.tags) & set(only)]
    return chosen[:limit] if limit is not None else chosen


def grade(
    config: Config,
    items: Sequence[Item],
    observations: Mapping[str, Observation],
    only: tuple[str, ...] | None = None,
    limit: int | None = None,
    baseline: Mapping[str, float] | None = None,
) -> GradeReport:
    if limit is not None and limit < 1:
        raise OnusConfigError(f"--limit must be at least 1, got {limit}")
    drop_metrics = config.drop_gate_metrics
    if drop_metrics and baseline is None:
        # A `drop` gate asks "did this get worse than before" -- a question about
        # history. An invocation that supplies no baseline at all cannot answer
        # it, and letting the gate pass anyway would be exactly the vacuous green
        # this library exists to prevent. --no-baseline (an explicit, empty
        # mapping) is the deliberate way to say "there is no history yet"; simply
        # omitting --baseline is a configuration error, not that acknowledgement.
        raise OnusConfigError(
            f"gate(s) {', '.join(drop_metrics)} use 'drop' but no baseline was given; "
            "pass --baseline PATH to compare against history.jsonl, or --no-baseline "
            "to acknowledge there is none yet"
        )
    items = list(items)
    selected = _select(items, only, limit)
    if not selected:
        # A zero-item run is a misconfiguration, not a quality signal: every metric
        # would come back undefined and every gate over it would fail, reporting a
        # quality regression (exit 1) for what is actually a bad --only tag or an
        # empty golden set (exit 2's job). `_scored` names this same failure mode.
        raise OnusConfigError(
            f"no items selected for grading: {len(items)} loaded, 0 matched "
            f"(only={list(only) if only else None}, limit={limit})"
        )
    verdicts: list[Verdict] = []
    by_label: dict[str, list[Verdict]] = {label: [] for label in config.graders}
    errors: list[str] = []
    errored: set[str] = set()

    for item in selected:
        obs = observations.get(item.id)
        if obs is None:
            # Unevaluable is deliberately not caught. An empty denominator taints one
            # metric, so it is collected and the run continues; a trace that failed to
            # record something an item expected taints every grader reading that item,
            # and is an integration bug rather than a quality signal — the run stops.
            raise Unevaluable(
                item.id, None, None,
                message=f"item {item.id!r}: the trace recorded no line for this item",
            )
        recorded_error = obs.data.get("error")
        for label, grader in config.graders.items():
            if recorded_error:
                # A crashed pipeline is a failure, not an absence. Scoring it as a
                # skip would shrink the denominator and flatter the system.
                verdict = Verdict(grader.name, item.id, 0.0, f"system error: {recorded_error}")
                if item.id not in errors:
                    errors.append(item.id)
                errored.add(item.id)
            else:
                try:
                    verdict = grader(item, obs)
                except OnusError:
                    raise
                except Exception as exc:  # noqa: BLE001 - a third-party grader may raise anything
                    # Shipped graders take care never to raise a non-OnusError, but a
                    # consumer-registered one has no such discipline. Converting keeps
                    # a broken grader an exit 2 rather than a phantom regression.
                    raise Unevaluable(
                        item.id, label, None,
                        message=(
                            f"item {item.id!r}: grader {label!r} raised "
                            f"{type(exc).__name__}: {exc}"
                        ),
                    ) from exc
            # A config may instantiate the same grader class twice under different
            # labels (two `zero_tolerance_count`, two `retrieval_recall_at_k` at
            # different k). Verdict.grader only ever holds the class name, so the
            # config label is attached here — the one place that knows both.
            verdict = dataclasses.replace(verdict, label=label)
            verdicts.append(verdict)
            by_label[label].append(verdict)

    # Every metric is computed before any gate is judged. An undefined metric must
    # not abort the run: if a system stops abstaining, `abstention_precision` has no
    # predicted positives, and raising there would hide the far more informative
    # `abstention_recall` collapse behind an "empty denominator" message — and would
    # report a quality regression with the exit code reserved for misconfiguration.
    metrics: dict[str, float | None] = {}
    undefined: dict[str, str] = {}
    for spec in config.metrics:
        # A raw count cannot be trusted when an item behind it never ran. Score-based
        # aggregations score a crashed item 0.0, which fails the metric conservatively;
        # `sum` would instead drop it, reporting a clean count for a run that was never
        # fully measured — the vacuous green this library exists to prevent.
        if spec.aggregate == "sum" and errored:
            tainted = sorted(errored)
            undefined[spec.name] = (
                f"{len(tainted)} item(s) recorded a system error, so a raw count "
                f"cannot be trusted: {tainted[:5]}"
            )
            metrics[spec.name] = None
            continue
        try:
            metrics[spec.name] = aggregate(
                spec.name, spec.aggregate, by_label[spec.source], positive=spec.positive
            )
        except EmptyMetric as exc:
            metrics[spec.name] = None
            undefined[spec.name] = exc.reason

    failures: list[str] = []
    baseline_used: dict[str, float] = {}
    no_baseline: list[str] = []
    for gate in config.gates:
        value = metrics[gate.metric]
        if value is None:
            # A gate over an undefined metric fails. It is not satisfied, and
            # treating "no data" as a pass is exactly the vacuous green this
            # library exists to prevent. This applies to a `drop` gate exactly as
            # it does to the other two kinds.
            failures.append(f"{gate.metric}: undefined — {undefined[gate.metric]}")
            continue
        if gate.zero_tolerance:
            if value != 0.0:
                failures.append(f"{gate.metric}: {value:g} is not zero (zero-tolerance gate)")
            # config.py already guarantees the control was declared and names a
            # deterministic, configured metric. This is where we verify it actually held.
            control = metrics[gate.positive_control]
            if control is None:
                failures.append(
                    f"{gate.metric}: positive control {gate.positive_control} is "
                    f"undefined — {undefined[gate.positive_control]}"
                )
                continue
            if control < 1.0:
                failures.append(
                    f"{gate.metric}: positive control {gate.positive_control} is "
                    f"{control:.3f}, not 1.000 — the check did not run cleanly, so a "
                    "zero count proves nothing"
                )
        elif gate.floor is not None:
            if value < gate.floor:
                failures.append(f"{gate.metric}: {value:.3f} below floor {gate.floor:.3f}")
        else:
            # gate.drop is not None: config.py guarantees exactly one of the three
            # kinds is set, so reaching here means this is a drop gate. The guard
            # above already raised if any drop gate exists and baseline is None.
            base_value = baseline.get(gate.metric)
            if base_value is None:
                # A genuine first run, a newly added metric, or an explicit
                # --no-baseline: there is nothing to regress against, so the gate
                # cannot fail -- but this must stay visible, never look like an
                # ordinary pass (see GradeReport.no_baseline_gates).
                no_baseline.append(gate.metric)
            else:
                baseline_used[gate.metric] = base_value
                allowed_floor = base_value - gate.drop
                if value < allowed_floor:
                    delta = base_value - value
                    failures.append(
                        f"{gate.metric}: {value:.3f} is {delta:.3f} below the baseline "
                        f"{base_value:.3f} (max allowed drop {gate.drop:.3f})"
                    )

    counts = {
        label: {
            "pass": sum(1 for v in vs if v.status == "pass"),
            "fail": sum(1 for v in vs if v.status == "fail"),
            "skip": sum(1 for v in vs if v.status == "skip"),
        }
        for label, vs in by_label.items()
    }

    return GradeReport(
        metrics=metrics,
        gate_failures=tuple(failures),
        verdicts=tuple(verdicts),
        counts=counts,
        n_items=len(selected),
        errors=tuple(errors),
        undefined=undefined,
        baseline=baseline_used,
        no_baseline_gates=tuple(no_baseline),
    )
