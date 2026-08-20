"""Abstention grading: did the system decline when it should have?

Deliberately narrow, in two respects.

First, this grader checks only that a decline was *expressed*. The companion check —
that a declining answer smuggled in no fabricated figures — needs a numeric parser
that knows which digit strings in a domain are entity ids, model codes, or years,
and that knowledge cannot live in a shared library. A consumer registers its own
grader for that half. So "I don't have that, but revenue was probably $700k" scores
1.0 here, and that is intentional, not an oversight.

Second, matching prose is a heuristic and always will be. Where the system emits a
structured routing decision, prefer `expect_route` and gate on abstention precision
and recall over the `abstained` class — a field the system sets deliberately cannot
be confused with a phrase that happens to appear in an answer. Use this grader when
there is no such field to read.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from onus.graders._shared import applies
from onus.registry import register_grader
from onus.types import Item, Observation, Verdict

# Every marker must be framed: it must refer to the responder ("i", "we"), to the
# evidence ("the data", "the corpus", "the documents", "the provided"), or to the act
# of answering. Unframed phrases invert the metric, because the same words describe
# the subject matter just as naturally as they describe a refusal — "the subsidiary
# doesn't have any related-party transactions" is a confident answer, not a decline.
# A guard test below enforces the framing rule on every marker.
DEFAULT_DECLINE_MARKERS: tuple[str, ...] = (
    "i don't have",
    "i do not have",
    "we don't have",
    "we do not have",
    "i don't know",
    "i do not know",
    "we don't know",
    "we do not know",
    "i can't answer",
    "i cannot answer",
    "cannot answer",
    "can't answer",
    "unable to answer",
    "not able to answer",
    "i can't tell",
    "i cannot tell",
    "i decline",
    "we decline",
    "i must decline",
    "we must decline",
    "not in the data",
    "not in the corpus",
    "not in the documents",
    "not in the provided",
    "outside the data",
    "outside the provided",
    "the documents do not",
    "the documents don't",
    "the corpus does not",
    "the corpus doesn't",
    "no information in the",
    "no data in the",
    "no record in the",
    "no evidence in the",
    "cannot be determined from",
    "can't be determined from",
    "insufficient information to answer",
    "insufficient evidence to answer",
    "rather not guess",
    "can't help with that",
    "cannot help with that",
)


@register_grader
@dataclass(frozen=True)
class AbstentionDeclines:
    """The answer expresses a decline, for items expected to abstain."""

    markers: tuple[str, ...] = DEFAULT_DECLINE_MARKERS
    applies_when: str = "abstain"

    name: ClassVar[str] = "abstention_declines"
    reads: ClassVar[tuple[str, ...]] = ("answer_text",)
    deterministic: ClassVar[bool] = True

    def __call__(self, item: Item, obs: Observation) -> Verdict:
        if not applies(item, self.name, self.applies_when):
            return Verdict(self.name, item.id, None, "item is not expected to abstain")
        text = str(obs.require("answer_text", self.name)).lower()
        hit = next((m for m in self.markers if m in text), None)
        if hit is None:
            return Verdict(
                self.name, item.id, 0.0, f"no decline marker found among {len(self.markers)} markers"
            )
        return Verdict(self.name, item.id, 1.0, f"declined via marker {hit!r}")
