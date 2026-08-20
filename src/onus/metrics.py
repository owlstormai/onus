"""Turning verdicts into one number.

Every aggregation here refuses an empty denominator. A metric with nothing in it
is not a passing metric — it is a broken integration wearing a score.

The aggregations are a dict rather than an if-chain, and `AGGREGATIONS` is derived
from it rather than maintained alongside it. That is not style: the config layer
validates a metric's aggregation against `AGGREGATIONS`, so a name present in the
tuple with no matching implementation would validate, then silently fall through to
whichever branch happened to be last and return a number computed as the wrong
metric. Deriving the tuple makes that impossible to express.
"""

from __future__ import annotations

from typing import Callable, Sequence

from onus.types import EmptyMetric, OnusConfigError, Verdict


def _scored(metric: str, verdicts: Sequence[Verdict]) -> list[Verdict]:
    if not verdicts:
        raise EmptyMetric(
            metric,
            "no verdicts were produced for its grader; either the golden set is empty "
            "or a --only tag filter excluded every item",
        )
    scored = [v for v in verdicts if not v.skipped]
    if not scored:
        raise EmptyMetric(metric, f"every verdict was skipped across {len(verdicts)} items")
    return scored


def _mean(metric: str, verdicts: Sequence[Verdict], positive: str | None) -> float:
    scored = _scored(metric, verdicts)
    return sum(v.score for v in scored) / len(scored)


def _rate(metric: str, verdicts: Sequence[Verdict], positive: str | None) -> float:
    scored = _scored(metric, verdicts)
    return sum(1 for v in scored if v.score >= 1.0) / len(scored)


def _sum(metric: str, verdicts: Sequence[Verdict], positive: str | None) -> float:
    """Raw un-normalised values, deliberately not filtered by skip.

    `value` is independent of `score`: a zero-tolerance grader never skips, and its
    counts are the point. Filtering on `is not None` rather than truthiness matters —
    a clean isolation run is exactly `0` leaks, and treating that as absence would
    make a passing run fail its own gate.
    """
    valued = [v.value for v in verdicts if v.value is not None]
    if not valued:
        raise EmptyMetric(
            metric,
            "no verdict carried a value to sum"
            f" (grader produced {len(verdicts)} verdicts, none with a value — check the "
            "metric reads a grader that records one)",
        )
    return float(sum(valued))


def _require_positive(metric: str, aggregation: str, positive: str | None) -> str:
    if positive is None:
        raise OnusConfigError(
            f"metric {metric!r}: aggregation {aggregation!r} requires a 'positive' class"
        )
    return positive


def _precision(metric: str, verdicts: Sequence[Verdict], positive: str | None) -> float:
    """Of the verdicts that predicted the positive class, how many were right."""
    positive = _require_positive(metric, "precision", positive)
    scored = _scored(metric, verdicts)
    predicted = [v for v in scored if v.labels.get("predicted") == positive]
    if not predicted:
        raise EmptyMetric(metric, f"no verdict predicted {positive!r}")
    return sum(1 for v in predicted if v.labels.get("expected") == positive) / len(predicted)


def _recall(metric: str, verdicts: Sequence[Verdict], positive: str | None) -> float:
    """Of the verdicts that expected the positive class, how many were found."""
    positive = _require_positive(metric, "recall", positive)
    scored = _scored(metric, verdicts)
    expected = [v for v in scored if v.labels.get("expected") == positive]
    if not expected:
        raise EmptyMetric(metric, f"no verdict expected {positive!r}")
    return sum(1 for v in expected if v.labels.get("predicted") == positive) / len(expected)


_AGGREGATORS: dict[str, Callable[[str, Sequence[Verdict], str | None], float]] = {
    "mean": _mean,
    "rate": _rate,
    "precision": _precision,
    "recall": _recall,
    "sum": _sum,
}

AGGREGATIONS = tuple(_AGGREGATORS)


def aggregate(
    metric: str,
    aggregation: str,
    verdicts: Sequence[Verdict],
    positive: str | None = None,
) -> float:
    try:
        aggregator = _AGGREGATORS[aggregation]
    except KeyError:
        raise OnusConfigError(
            f"metric {metric!r}: unknown aggregation {aggregation!r}; "
            f"expected one of {AGGREGATIONS}"
        ) from None
    return aggregator(metric, verdicts, positive)
