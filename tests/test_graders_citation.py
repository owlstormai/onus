import pytest

from onus.graders.citation import (
    CitationSubset,
    ClaimSupportMean,
    ExcerptVerbatim,
    LexicalContainment,
)
from onus.types import Item, Observation, OnusConfigError, Unevaluable


def _obs(citations, **extra):
    return Observation(item_id="i", data={"citations": citations, **extra})


def test_citation_subset_passes_when_cited_within_expected():
    item = Item(id="i", expect={"doc_ids": ["a", "b"]})
    v = CitationSubset()(item, _obs([{"id": "a"}]))
    assert v.score == 1.0


def test_citation_subset_fails_on_a_doc_outside_the_supporting_set():
    item = Item(id="i", expect={"doc_ids": ["a"]})
    v = CitationSubset()(item, _obs([{"id": "a"}, {"id": "z"}]))
    assert v.score == 0.0
    assert "outside the supporting set: ['z']" in v.detail


def test_citation_subset_fails_when_nothing_is_cited():
    item = Item(id="i", expect={"doc_ids": ["a"]})
    v = CitationSubset()(item, _obs([]))
    assert v.score == 0.0
    assert "no citations" in v.detail


def test_citation_subset_skips_item_with_no_expectation():
    item = Item(id="i", expect={})
    assert CitationSubset()(item, _obs([{"id": "a"}])).skipped is True


def test_citation_subset_unevaluable_without_citations_key():
    item = Item(id="i", expect={"doc_ids": ["a"]})
    with pytest.raises(Unevaluable):
        CitationSubset()(item, Observation(item_id="i", data={}))


def test_excerpt_verbatim_all_excerpts_found():
    item = Item(id="i", expect={"verify_excerpts": True})
    obs = _obs([{"id": "a", "excerpt": "keys rotate annually", "source_text": "our keys rotate annually here"}])
    assert ExcerptVerbatim()(item, obs).score == 1.0


def test_excerpt_verbatim_partial_when_one_excerpt_is_not_a_substring():
    item = Item(id="i", expect={"verify_excerpts": True})
    obs = _obs(
        [
            {"id": "a", "excerpt": "keys rotate annually", "source_text": "our keys rotate annually"},
            {"id": "b", "excerpt": "invented text", "source_text": "nothing like it"},
        ]
    )
    v = ExcerptVerbatim()(item, obs)
    assert v.score == 0.5
    # NB: "b" alone is a substring of "verbatim", so assert the real shape.
    assert "not found in source: ['b']" in v.detail


def test_excerpt_verbatim_skips_when_item_does_not_ask_for_it():
    item = Item(id="i", expect={})
    obs = _obs([{"id": "a", "excerpt": "x", "source_text": "x"}])
    assert ExcerptVerbatim()(item, obs).skipped is True


def test_excerpt_verbatim_unevaluable_when_source_text_missing():
    item = Item(id="i", expect={"verify_excerpts": True})
    obs = _obs([{"id": "a", "excerpt": "x"}])
    with pytest.raises(Unevaluable) as exc:
        ExcerptVerbatim()(item, obs)
    assert exc.value.missing == "citations[0].source_text"


def test_excerpt_verbatim_unevaluable_when_excerpt_missing():
    item = Item(id="i", expect={"verify_excerpts": True})
    with pytest.raises(Unevaluable) as exc:
        ExcerptVerbatim()(item, _obs([{"id": "a", "source_text": "x"}]))
    assert exc.value.missing == "citations[0].excerpt"


def test_excerpt_verbatim_rejects_a_non_string_source_text():
    """A list source_text would pass a bare `in` check without verifying anything."""
    item = Item(id="i", expect={"verify_excerpts": True})
    obs = _obs([{"id": "a", "excerpt": "a", "source_text": ["a", "b"]}])
    with pytest.raises(Unevaluable, match="must be a string, got list"):
        ExcerptVerbatim()(item, obs)


def test_excerpt_verbatim_rejects_a_non_string_excerpt():
    item = Item(id="i", expect={"verify_excerpts": True})
    obs = _obs([{"id": "a", "excerpt": 123, "source_text": "abc123def"}])
    with pytest.raises(Unevaluable, match="must be a string, got int"):
        ExcerptVerbatim()(item, obs)


def test_excerpt_verbatim_does_not_normalise_a_line_wrap():
    """Documented limitation, asserted so it reads as intentional, not accidental."""
    item = Item(id="i", expect={"verify_excerpts": True})
    obs = _obs([{"id": "a", "excerpt": "keys rotate annually",
                 "source_text": "our keys rotate\nannually here"}])
    assert ExcerptVerbatim()(item, obs).score == 0.0


def test_excerpt_verbatim_with_no_citations_scores_zero():
    item = Item(id="i", expect={"verify_excerpts": True})
    v = ExcerptVerbatim()(item, _obs([]))
    assert v.score == 0.0


def test_claim_support_mean_averages_recorded_support():
    item = Item(id="i", expect={"grounded": True})
    obs = _obs([{"id": "a", "support": 1.0}, {"id": "b", "support": 0.5}])
    v = ClaimSupportMean()(item, obs)
    assert v.score == pytest.approx(0.75)


def test_claim_support_mean_skips_when_item_is_not_expected_to_be_grounded():
    item = Item(id="i", expect={"grounded": False})
    obs = _obs([{"id": "a", "support": 1.0}])
    assert ClaimSupportMean()(item, obs).skipped is True


def test_claim_support_mean_unevaluable_when_support_absent():
    item = Item(id="i", expect={"grounded": True})
    with pytest.raises(Unevaluable) as exc:
        ClaimSupportMean()(item, _obs([{"id": "a"}]))
    assert exc.value.missing == "citations[0].support"


def test_claim_support_mean_with_no_citations_scores_zero():
    item = Item(id="i", expect={"grounded": True})
    assert ClaimSupportMean()(item, _obs([])).score == 0.0


def test_citation_subset_unevaluable_when_a_citation_has_no_id():
    """An id-less citation cannot be checked, and None would crash the sort."""
    item = Item(id="i", expect={"doc_ids": ["a"]})
    with pytest.raises(Unevaluable) as exc:
        CitationSubset()(item, _obs([{"id": "a"}, {"excerpt": "no id here"}]))
    assert exc.value.missing == "citations[1].id"


def test_citation_subset_coerces_ids_to_strings():
    """A golden set is YAML and a trace is JSON; 7 and "7" are the same document."""
    item = Item(id="i", expect={"doc_ids": [7]})
    assert CitationSubset()(item, _obs([{"id": "7"}])).score == 1.0


def test_claim_support_mean_rejects_a_non_numeric_support():
    item = Item(id="i", expect={"grounded": True})
    with pytest.raises(Unevaluable, match="not a number"):
        ClaimSupportMean()(item, _obs([{"id": "a", "support": "high"}]))


def test_claim_support_mean_rejects_a_support_above_one():
    """Left unchecked the mean exceeds 1.0 and Verdict raises ValueError, which the
    command line's OnusError handler would not catch."""
    item = Item(id="i", expect={"grounded": True})
    with pytest.raises(Unevaluable, match=r"outside \[0.0, 1.0\]"):
        ClaimSupportMean()(item, _obs([{"id": "a", "support": 1.5}]))


def test_claim_support_mean_rejects_a_negative_support():
    item = Item(id="i", expect={"grounded": True})
    with pytest.raises(Unevaluable, match=r"outside \[0.0, 1.0\]"):
        ClaimSupportMean()(item, _obs([{"id": "a", "support": -0.1}]))


def test_citation_subset_rejects_a_bare_string_expectation():
    """`doc_ids: policy-42` without brackets would otherwise iterate characters."""
    item = Item(id="i", expect={"doc_ids": "policy-42"})
    with pytest.raises(OnusConfigError, match="must be a list of ids"):
        CitationSubset()(item, _obs([{"id": "policy-42"}]))


def test_citations_must_be_a_list():
    item = Item(id="i", expect={"doc_ids": ["a"]})
    obs = Observation(item_id="i", data={"citations": "doc-1"})
    with pytest.raises(Unevaluable, match="'citations' must be a list"):
        CitationSubset()(item, obs)


def test_each_citation_must_be_a_mapping():
    item = Item(id="i", expect={"doc_ids": ["a"]})
    with pytest.raises(Unevaluable, match=r"citations\[0\] must be a mapping"):
        CitationSubset()(item, _obs(["just a string"]))


def test_all_citation_graders_are_deterministic():
    assert CitationSubset.deterministic is True
    assert ExcerptVerbatim.deterministic is True
    assert ClaimSupportMean.deterministic is True
    assert LexicalContainment.deterministic is True


def test_citation_subset_honours_an_overridden_expect_key():
    item = Item(id="i", expect={"allowed_docs": ["a"]})
    assert CitationSubset(expect_key="allowed_docs")(item, _obs([{"id": "a"}])).score == 1.0


def test_opt_in_flag_must_be_a_boolean():
    """`grounded: 0.8` is truthy and would silently switch the grader on."""
    item = Item(id="i", expect={"grounded": 0.8})
    with pytest.raises(OnusConfigError, match="must be true or false, got float"):
        ClaimSupportMean()(item, _obs([{"id": "a", "support": 1.0}]))


def test_a_quoted_no_does_not_silently_enable_a_grader():
    """YAML parses bare `no` as False, but `"no"` stays a truthy string."""
    item = Item(id="i", expect={"verify_excerpts": "no"})
    with pytest.raises(OnusConfigError, match="must be true or false, got str"):
        ExcerptVerbatim()(item, _obs([{"id": "a", "excerpt": "x", "source_text": "x"}]))


def test_applies_when_can_be_overridden():
    item = Item(id="i", expect={"check_grounding": True})
    obs = _obs([{"id": "a", "support": 0.5}])
    assert ClaimSupportMean(applies_when="check_grounding")(item, obs).score == 0.5
