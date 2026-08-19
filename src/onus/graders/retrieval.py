"""Retrieval quality graders: recall@k and reciprocal rank."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from onus.registry import register_grader
from onus.types import Item, Observation, Verdict

_EXPECT_KEY = "doc_ids"


@register_grader
@dataclass(frozen=True)
class RecallAtK:
    """Fraction of the item's expected doc ids present in the top k retrieved."""

    k: int = 5

    name: ClassVar[str] = "retrieval_recall_at_k"
    reads: ClassVar[tuple[str, ...]] = ("retrieved_ids",)
    deterministic: ClassVar[bool] = True

    def __call__(self, item: Item, obs: Observation) -> Verdict:
        # Deduplicated, order preserved. A golden set with an accidental duplicate
        # would otherwise inflate the score: ["a", "a", "b"] against a retrieval of
        # ["a"] counts the duplicate on both sides of the fraction and reports 2/3
        # where distinct-document recall is 1/2.
        expected = list(dict.fromkeys(str(d) for d in item.expect.get(_EXPECT_KEY) or []))
        if not expected:
            return Verdict(self.name, item.id, None, "item expects no documents")
        got = [str(d) for d in obs.require("retrieved_ids", self.name)][: self.k]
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

    name: ClassVar[str] = "retrieval_mrr"
    reads: ClassVar[tuple[str, ...]] = ("retrieved_ids",)
    deterministic: ClassVar[bool] = True

    def __call__(self, item: Item, obs: Observation) -> Verdict:
        expected = {str(d) for d in item.expect.get(_EXPECT_KEY) or []}
        if not expected:
            return Verdict(self.name, item.id, None, "item expects no documents")
        got = [str(d) for d in obs.require("retrieved_ids", self.name)][: self.k]
        rank = next((i for i, d in enumerate(got, start=1) if d in expected), None)
        if rank is None:
            return Verdict(self.name, item.id, 0.0, f"no expected doc in top-{self.k}")
        return Verdict(self.name, item.id, 1.0 / rank, f"first expected doc at rank {rank}")
