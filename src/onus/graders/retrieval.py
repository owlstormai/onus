"""Retrieval quality graders: recall@k and reciprocal rank."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from onus.graders._shared import expected_ids, observed_ids
from onus.registry import register_grader
from onus.types import Item, Observation, OnusConfigError, Verdict


@register_grader
@dataclass(frozen=True)
class RecallAtK:
    """Fraction of the item's expected doc ids present in the top k retrieved."""

    k: int = 5
    expect_key: str = "doc_ids"

    name: ClassVar[str] = "retrieval_recall_at_k"
    reads: ClassVar[tuple[str, ...]] = ("retrieved_ids",)
    deterministic: ClassVar[bool] = True

    def __post_init__(self) -> None:
        if self.k < 1:
            raise OnusConfigError(f"{self.name}: k must be >= 1, got {self.k}")

    def __call__(self, item: Item, obs: Observation) -> Verdict:
        expected = expected_ids(item, self.expect_key)
        if not expected:
            return Verdict(self.name, item.id, None, "item expects no documents")
        got = observed_ids(obs, self.name, "retrieved_ids")[: self.k]
        hits = [d for d in expected if d in got]
        missing = [d for d in expected if d not in got]
        score = len(hits) / len(expected)
        detail = (
            f"{len(hits)}/{len(expected)} expected docs in top-{self.k}"
            + (f"; missing {missing}" if missing else "")
        )
        return Verdict(self.name, item.id, score, detail)


@register_grader
@dataclass(frozen=True)
class ReciprocalRank:
    """Reciprocal rank of the earliest expected doc id within the top k retrieved."""

    k: int = 5
    expect_key: str = "doc_ids"

    name: ClassVar[str] = "retrieval_mrr"
    reads: ClassVar[tuple[str, ...]] = ("retrieved_ids",)
    deterministic: ClassVar[bool] = True

    def __post_init__(self) -> None:
        if self.k < 1:
            raise OnusConfigError(f"{self.name}: k must be >= 1, got {self.k}")

    def __call__(self, item: Item, obs: Observation) -> Verdict:
        expected = set(expected_ids(item, self.expect_key))
        if not expected:
            return Verdict(self.name, item.id, None, "item expects no documents")
        got = observed_ids(obs, self.name, "retrieved_ids")[: self.k]
        rank = next((i for i, d in enumerate(got, start=1) if d in expected), None)
        if rank is None:
            return Verdict(self.name, item.id, 0.0, f"no expected doc in top-{self.k}")
        return Verdict(self.name, item.id, 1.0 / rank, f"first expected doc at rank {rank}")
