"""Turning verdicts into one number.

Every aggregation here refuses an empty denominator. A metric with nothing in it
is not a passing metric — it is a broken integration wearing a score.
"""

from __future__ import annotations

from typing import Sequence

from onus.types import EmptyMetric, OnusConfigError, Verdict

AGGREGATIONS = ("mean", "rate", "precision", "recall", "sum")


def _scored(metric: str, verdicts: Sequence[Verdict]) -> list[Verdict]:
    if not verdicts:
        raise EmptyMetric(metric, "no verdicts were produced for its grader")
    scored = [v for v in verdicts if not v.skipped]
    if not scored:
        raise EmptyMetric(
            metric, f"every verdict was skipped across {len(verdicts)} items"
        )
    return scored


def aggregate(
    metric: str,
    aggregation: str,
    verdicts: Sequence[Verdict],
    positive: str | None = None,
) -> float:
    if aggregation not in AGGREGATIONS:
        # Not an empty denominator — a misconfigured metric. Config validation
        # normally catches this first; this guards the library's own API.
        raise OnusConfigError(
            f"metric {metric!r}: unknown aggregation {aggregation!r}; expected one of {AGGREGATIONS}"
        )

    if aggregation == "sum":
        valued = [v.value for v in verdicts if v.value is not None]
        if not valued:
            raise EmptyMetric(metric, "no verdict carried a value to sum")
        return float(sum(valued))

    scored = _scored(metric, verdicts)

    if aggregation == "mean":
        return sum(v.score for v in scored) / len(scored)

    if aggregation == "rate":
        return sum(1 for v in scored if v.score >= 1.0) / len(scored)

    if positive is None:
        raise OnusConfigError(
            f"metric {metric!r}: aggregation {aggregation!r} requires a 'positive' class"
        )

    if aggregation == "precision":
        predicted = [v for v in scored if v.labels.get("predicted") == positive]
        if not predicted:
            raise EmptyMetric(metric, f"no verdict predicted {positive!r}")
        hits = sum(1 for v in predicted if v.labels.get("expected") == positive)
        return hits / len(predicted)

    expected = [v for v in scored if v.labels.get("expected") == positive]
    if not expected:
        raise EmptyMetric(metric, f"no verdict expected {positive!r}")
    hits = sum(1 for v in expected if v.labels.get("predicted") == positive)
    return hits / len(expected)
