"""Four citation graders that measure four different things.

The consumer repositories each ship something called "faithfulness" and each means
something else by it. Onus names them apart:

  citation_subset      cited documents lie inside the expected supporting set
  excerpt_verbatim     each quoted excerpt is a literal substring of its source
  claim_support_mean   mean of the per-claim support scores the system recorded
  lexical_containment  fraction of each claim's tokens found in its cited evidence,
                       computed by Onus rather than reported by the system

Onus ships no grader named `faithfulness`. Collapsing these four is how a harness
starts lying about what it verified.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Mapping, Sequence

from onus.graders._shared import applies, expected_ids
from onus.registry import get_tokenizer, register_grader
from onus.types import Item, Observation, Unevaluable, Verdict


def _citations(obs: Observation, grader: str) -> Sequence[Mapping[str, Any]]:
    raw = obs.require("citations", grader)
    # A str is iterable, so without this a trace recording `citations: "doc-1"`
    # would iterate characters and grade five phantom citations.
    if not isinstance(raw, (list, tuple)):
        raise Unevaluable.malformed_trace(
            f"item {obs.item_id!r}: 'citations' must be a list, "
            f"got {type(raw).__name__} {raw!r}"
        )
    for i, entry in enumerate(raw):
        if not isinstance(entry, Mapping):
            raise Unevaluable.malformed_trace(
                f"item {obs.item_id!r}: citations[{i}] must be a mapping, "
                f"got {type(entry).__name__}"
            )
    return list(raw)


@register_grader
@dataclass(frozen=True)
class CitationSubset:
    """Every cited document id lies within the item's expected supporting set."""

    expect_key: str = "doc_ids"

    name: ClassVar[str] = "citation_subset"
    reads: ClassVar[tuple[str, ...]] = ("citations",)
    deterministic: ClassVar[bool] = True

    def __call__(self, item: Item, obs: Observation) -> Verdict:
        expected = set(expected_ids(item, self.expect_key))
        if not expected:
            return Verdict(self.name, item.id, None, "item expects no supporting documents")
        citations = _citations(obs, self.name)
        if not citations:
            return Verdict(self.name, item.id, 0.0, "no citations in answer")
        cited = []
        for i, c in enumerate(citations):
            # An id-less citation cannot be checked against the supporting set, and
            # letting None through would crash `sorted` on a mixed None/str set.
            if c.get("id") is None:
                raise Unevaluable(item.id, self.name, f"citations[{i}].id")
            cited.append(str(c["id"]))
        extra = sorted({c for c in cited if c not in expected})
        if extra:
            return Verdict(
                self.name, item.id, 0.0, f"cited documents outside the supporting set: {extra}"
            )
        return Verdict(
            self.name, item.id, 1.0, f"cited {sorted(set(cited))} within the supporting set"
        )


@register_grader
@dataclass(frozen=True)
class ExcerptVerbatim:
    """Fraction of citations whose excerpt is a literal substring of its source text.

    The strongest available check: it requires no model and no judgement. Either
    the quoted words are in the document or they are not.

    No whitespace normalisation, deliberately. An excerpt that reads across a
    line-wrap in `source_text` — a newline where the excerpt has a space — will not
    match. Normalise `source_text` in your loader before it reaches Onus if your
    source documents wrap lines; doing it here would mean this grader made a
    judgement call, and its whole value is that it makes none.
    """

    applies_when: str = "verify_excerpts"

    name: ClassVar[str] = "excerpt_verbatim"
    reads: ClassVar[tuple[str, ...]] = ("citations",)
    deterministic: ClassVar[bool] = True

    def __call__(self, item: Item, obs: Observation) -> Verdict:
        if not applies(item, self.name, self.applies_when):
            return Verdict(self.name, item.id, None, "item does not opt into excerpt checking")
        citations = _citations(obs, self.name)
        if not citations:
            return Verdict(self.name, item.id, 0.0, "no citations to verify")
        bad: list[Any] = []
        for i, c in enumerate(citations):
            for key in ("excerpt", "source_text"):
                if key not in c or c[key] is None:
                    raise Unevaluable(item.id, self.name, f"citations[{i}].{key}")
                if not isinstance(c[key], str):
                    # A bare `in` against a non-string either raises TypeError — not
                    # an OnusError, so it escapes the command line — or, for a list,
                    # silently reports a verbatim pass it never verified.
                    raise Unevaluable(
                        item.id, self.name, f"citations[{i}].{key}",
                        message=(
                            f"item {item.id!r}: citations[{i}].{key} must be a string, "
                            f"got {type(c[key]).__name__} {c[key]!r}"
                        ),
                    )
            if c["excerpt"] not in c["source_text"]:
                bad.append(c.get("id", i))
        score = (len(citations) - len(bad)) / len(citations)
        detail = (
            f"{len(citations) - len(bad)}/{len(citations)} excerpts verbatim"
            + (f"; not found in source: {bad}" if bad else "")
        )
        return Verdict(self.name, item.id, score, detail)


@register_grader
@dataclass(frozen=True)
class ClaimSupportMean:
    """Mean of the per-claim support scores the system recorded on its citations.

    Onus trusts these numbers outright. A system that inflates its own support
    scores inflates this metric too, and Onus cannot detect that — it never sees
    the claim or the evidence, only the number. Prefer `lexical_containment`, which
    computes containment itself and cannot be talked into a better score. Use this
    grader when you need parity with a scoring pipeline you do not control.
    """

    applies_when: str = "grounded"

    name: ClassVar[str] = "claim_support_mean"
    reads: ClassVar[tuple[str, ...]] = ("citations",)
    deterministic: ClassVar[bool] = True

    def __call__(self, item: Item, obs: Observation) -> Verdict:
        if not applies(item, self.name, self.applies_when):
            return Verdict(self.name, item.id, None, "item is not expected to be grounded")
        citations = _citations(obs, self.name)
        if not citations:
            return Verdict(self.name, item.id, 0.0, "no citations to score")
        supports: list[float] = []
        for i, c in enumerate(citations):
            where = f"citations[{i}].support"
            if "support" not in c or c["support"] is None:
                raise Unevaluable(item.id, self.name, where)
            try:
                support = float(c["support"])
            except (TypeError, ValueError) as exc:
                raise Unevaluable(
                    item.id, self.name, where,
                    message=f"item {item.id!r}: {where} is {c['support']!r}, not a number",
                ) from exc
            if not 0.0 <= support <= 1.0:
                # A mean above 1.0 would trip Verdict's own range check and surface
                # as a ValueError, which the command line would not catch.
                raise Unevaluable(
                    item.id, self.name, where,
                    message=(
                        f"item {item.id!r}: {where} is {support}, outside [0.0, 1.0]. "
                        "Support scores must be normalised by the system that records them."
                    ),
                )
            supports.append(support)
        score = sum(supports) / len(supports)
        return Verdict(
            self.name, item.id, score, f"mean support {score:.4f} over {len(supports)} claims"
        )


@register_grader
@dataclass(frozen=True)
class LexicalContainment:
    """Mean fraction of each claim's tokens that appear in its cited evidence.

    Containment, not overlap: evidence passages are much longer than claims, so
    what matters is whether the claim is covered, not whether the passage says
    anything extra.
    """

    tokenizer: str = "simple"
    applies_when: str = "grounded"

    name: ClassVar[str] = "lexical_containment"
    reads: ClassVar[tuple[str, ...]] = ("citations",)
    deterministic: ClassVar[bool] = True

    def __post_init__(self) -> None:
        # Resolve the name now, at config load, and discard the result. Looking it
        # up only inside __call__ would defer a typo to the first non-skipped item —
        # and if every item happened to be skipped, the typo would never surface at
        # all, reappearing later as a confusing all-skipped empty metric.
        get_tokenizer(self.tokenizer)

    def __call__(self, item: Item, obs: Observation) -> Verdict:
        if not applies(item, self.name, self.applies_when):
            return Verdict(self.name, item.id, None, "item is not expected to be grounded")
        tokenize = get_tokenizer(self.tokenizer)
        citations = _citations(obs, self.name)
        if not citations:
            return Verdict(self.name, item.id, 0.0, "no citations to score")
        scores: list[float] = []
        empty = 0
        for i, c in enumerate(citations):
            for key in ("claim", "source_text"):
                if key not in c or c[key] is None:
                    raise Unevaluable(item.id, self.name, f"citations[{i}].{key}")
            claim_tokens = tokenize(str(c["claim"]))
            if not claim_tokens:
                # Scored, not skipped, and not fatal. Excluding it would let a system
                # shrink its own denominator by emitting claims that tokenize to
                # nothing; raising would make one unparseable claim abort the run.
                empty += 1
                scores.append(0.0)
                continue
            evidence_tokens = tokenize(str(c["source_text"]))
            scores.append(len(claim_tokens & evidence_tokens) / len(claim_tokens))
        score = sum(scores) / len(scores)
        detail = (
            f"mean containment {score:.4f} over {len(scores)} claims "
            f"(tokenizer {self.tokenizer!r})"
        )
        if empty:
            detail += f"; {empty} had no tokenizable text and scored 0"
        return Verdict(self.name, item.id, score, detail)
