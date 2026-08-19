"""Abstention grading: did the system decline when it should have?

Deliberately narrow. This grader checks only that a decline was expressed. The
companion check — that the declining answer smuggled in no fabricated figures —
needs a numeric parser that knows which digit strings in a domain are entity ids,
model codes, or years, and that knowledge cannot live in a shared library. A
consumer registers its own grader for that half.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from onus.graders._shared import applies
from onus.registry import register_grader
from onus.types import Item, Observation, Verdict

# Every marker must be a phrase that only a *declining* answer would contain.
# Bare words are the trap: "decline" matches "revenue declined 12%" and
# "insufficient" matches "insufficient inventory", so a system that confidently
# answered a question it should have refused would score a perfect abstention.
# Prefer a phrase with a first-person or existential frame.
DEFAULT_DECLINE_MARKERS: tuple[str, ...] = (
    "don't have",
    "do not have",
    "doesn't have",
    "no data",
    "no record",
    "not in the data",
    "not in the corpus",
    "outside the data",
    "can't answer",
    "cannot answer",
    "can't tell",
    "cannot tell",
    "unable to",
    "not able to",
    "don't know",
    "do not know",
    "doesn't cover",
    "does not cover",
    "no information",
    "no evidence",
    "rather not guess",
    "can't help with that",
    "i decline",
    "must decline",
    "insufficient information",
    "insufficient evidence",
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
