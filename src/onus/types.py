"""Core value types. Nothing in this module does I/O."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Protocol, runtime_checkable

Status = Literal["pass", "fail", "skip"]


class OnusError(Exception):
    """Base for every error Onus raises deliberately. The command line catches this."""


class OnusConfigError(OnusError):
    """The configuration is invalid. Raised at load time; exits 2."""


class Unevaluable(OnusError):
    """An item expects something the trace did not record. An integration bug; exits 2.

    `message` overrides the composed sentence. Prefer the `malformed_trace`
    constructor for structural problems with the trace file itself, where there is
    no item and no grader to name and "needs observation key" would read as nonsense.
    """

    def __init__(
        self,
        item_id: str | None,
        grader: str | None,
        missing: str | None,
        message: str | None = None,
    ) -> None:
        super().__init__(
            message
            or (
                f"item {item_id!r}: grader {grader!r} needs observation key {missing!r}, "
                "which the trace did not record"
            )
        )
        self.item_id = item_id
        self.grader = grader
        self.missing = missing

    @classmethod
    def malformed_trace(cls, message: str) -> "Unevaluable":
        """The trace file is structurally wrong — no item or grader is implicated."""
        return cls(None, None, None, message=message)


class EmptyMetric(OnusError):
    """A metric had nothing to aggregate. An empty denominator is never a score; exits 2."""

    def __init__(self, metric: str, reason: str) -> None:
        super().__init__(f"metric {metric!r} has an empty denominator: {reason}")
        self.metric = metric
        self.reason = reason


@dataclass(frozen=True)
class Item:
    """One row of the golden set. Generic on purpose: a question or an account."""

    id: str
    expect: Mapping[str, Any]
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class Observation:
    """What the system under test recorded for one item, from the trace file."""

    item_id: str
    data: Mapping[str, Any]

    def require(self, key: str, grader: str) -> Any:
        """Fetch an observation key or raise Unevaluable.

        An empty list is present; a missing key or an explicit null is not. That
        distinction is what separates a system that retrieved nothing (a real,
        gradeable result) from a trace that forgot to record retrieval at all.
        """
        if key not in self.data or self.data[key] is None:
            raise Unevaluable(self.item_id, grader, key)
        return self.data[key]


@dataclass(frozen=True)
class Verdict:
    """One grader's judgement of one item.

    `score` is the single source of truth: None means the grader did not apply to
    this item, otherwise a float in [0.0, 1.0]. `status` is derived so the two can
    never disagree.

    `grader` is the class's registered name (e.g. 'zero_tolerance_count'), fixed
    per grader implementation. `label` is the onus.yaml config label the grader
    was instantiated under (e.g. 'pii_leaks'), set by `grade()` and left `None`
    for a verdict built by hand. The two differ whenever a config uses the same
    grader class more than once under different labels — two
    `zero_tolerance_count` gates, or two `retrieval_recall_at_k` at different k —
    which is exactly the case a report must tell apart. Do not confuse `label`
    with `labels` below, the predicted/expected classification precision/recall
    read.
    """

    grader: str
    item_id: str
    score: float | None
    detail: str
    labels: Mapping[str, str] = field(default_factory=dict)
    value: float | None = None
    label: str | None = None

    def __post_init__(self) -> None:
        if self.score is not None and not 0.0 <= self.score <= 1.0:
            raise ValueError(
                f"verdict score must be in [0.0, 1.0] or None, got {self.score!r}"
            )

    @property
    def skipped(self) -> bool:
        return self.score is None

    @property
    def status(self) -> Status:
        """A binary view for exact-match graders and report tables.

        Partial credit reads as "fail": a fractional grader scoring 0.83 gets
        `"fail"` here, because the item did not fully satisfy its expectation.
        Aggregation and gating must therefore use `score`, never `status` — the
        real bar for a fractional metric is the aggregate gate, not any one item.
        """
        if self.score is None:
            return "skip"
        return "pass" if self.score >= 1.0 else "fail"


@runtime_checkable
class Grader(Protocol):
    """A callable that judges one item. Instances carry their parameters."""

    name: str
    reads: tuple[str, ...]
    deterministic: bool

    def __call__(self, item: Item, obs: Observation) -> Verdict: ...
