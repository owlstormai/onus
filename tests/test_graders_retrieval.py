import pytest

from onus.graders.retrieval import RecallAtK, ReciprocalRank
from onus.types import Item, Observation, OnusConfigError, Unevaluable


def _obs(ids):
    return Observation(item_id="i", data={"retrieved_ids": ids})


def test_recall_full_hit():
    item = Item(id="i", expect={"doc_ids": ["a", "b"]})
    v = RecallAtK(k=5)(item, _obs(["a", "b", "c"]))
    assert v.score == 1.0
    assert v.status == "pass"


def test_recall_partial_hit():
    item = Item(id="i", expect={"doc_ids": ["a", "b"]})
    v = RecallAtK(k=5)(item, _obs(["a", "z"]))
    assert v.score == 0.5
    assert v.status == "fail"
    assert "missing ['b']" in v.detail, "the detail must name which document was missed"


def test_recall_honours_k_cutoff():
    item = Item(id="i", expect={"doc_ids": ["a"]})
    v = RecallAtK(k=2)(item, _obs(["x", "y", "a"]))
    assert v.score == 0.0


def test_recall_skips_item_with_no_expectation():
    item = Item(id="i", expect={"doc_ids": []})
    v = RecallAtK(k=5)(item, _obs(["a"]))
    assert v.skipped is True
    assert v.status == "skip"


def test_recall_skips_item_missing_the_expect_key_entirely():
    item = Item(id="i", expect={})
    assert RecallAtK(k=5)(item, _obs(["a"])).skipped is True


def test_recall_empty_retrieval_scores_zero_not_skip():
    item = Item(id="i", expect={"doc_ids": ["a"]})
    v = RecallAtK(k=5)(item, _obs([]))
    assert v.score == 0.0


def test_recall_raises_unevaluable_when_trace_omits_retrieval():
    item = Item(id="i", expect={"doc_ids": ["a"]})
    with pytest.raises(Unevaluable):
        RecallAtK(k=5)(item, Observation(item_id="i", data={}))


def test_reciprocal_rank_first_position():
    item = Item(id="i", expect={"doc_ids": ["a"]})
    assert ReciprocalRank(k=5)(item, _obs(["a", "b"])).score == 1.0


def test_reciprocal_rank_third_position():
    item = Item(id="i", expect={"doc_ids": ["c"]})
    v = ReciprocalRank(k=5)(item, _obs(["a", "b", "c"]))
    assert v.score == pytest.approx(1 / 3)


def test_reciprocal_rank_uses_earliest_expected_id():
    item = Item(id="i", expect={"doc_ids": ["c", "b"]})
    v = ReciprocalRank(k=5)(item, _obs(["a", "b", "c"]))
    assert v.score == pytest.approx(0.5)


def test_reciprocal_rank_honours_k_cutoff():
    """A hit below the cutoff is not a hit. Without this, k is silently ignored."""
    item = Item(id="i", expect={"doc_ids": ["c"]})
    v = ReciprocalRank(k=2)(item, _obs(["a", "b", "c"]))
    assert v.score == 0.0


def test_reciprocal_rank_absent_scores_zero():
    item = Item(id="i", expect={"doc_ids": ["z"]})
    assert ReciprocalRank(k=5)(item, _obs(["a", "b"])).score == 0.0


def test_recall_deduplicates_expected_documents():
    """A duplicated expectation must not inflate the score.

    Counted naively, ["a", "a", "b"] against a retrieval of ["a"] scores 2/3,
    because the duplicate lands on both sides of the fraction. Distinct-document
    recall is 1/2.
    """
    item = Item(id="i", expect={"doc_ids": ["a", "a", "b"]})
    v = RecallAtK(k=5)(item, _obs(["a"]))
    assert v.score == 0.5
    assert "1/2" in v.detail


def test_recall_coerces_ids_to_strings():
    """A golden set is YAML and a trace is JSON; 7 and "7" are the same document."""
    item = Item(id="i", expect={"doc_ids": [7]})
    assert RecallAtK(k=5)(item, _obs(["7"])).score == 1.0


def test_reciprocal_rank_coerces_ids_to_strings():
    item = Item(id="i", expect={"doc_ids": [7]})
    assert ReciprocalRank(k=5)(item, _obs(["7"])).score == 1.0


def test_recall_rejects_a_bare_string_expectation():
    """The bug this guard exists for: a perfect retrieval reported as 0/9."""
    item = Item(id="i", expect={"doc_ids": "policy-42"})
    with pytest.raises(OnusConfigError, match="must be a list of ids"):
        RecallAtK(k=5)(item, _obs(["policy-42"]))


def test_recall_rejects_a_bare_string_retrieval():
    item = Item(id="i", expect={"doc_ids": ["a"]})
    with pytest.raises(Unevaluable, match="must be a list of ids"):
        RecallAtK(k=5)(item, _obs("a"))


def test_reciprocal_rank_rejects_a_bare_string_expectation():
    item = Item(id="i", expect={"doc_ids": "policy-42"})
    with pytest.raises(OnusConfigError, match="must be a list of ids"):
        ReciprocalRank(k=5)(item, _obs(["policy-42"]))


def test_both_graders_reject_a_k_below_one():
    for cls in (RecallAtK, ReciprocalRank):
        with pytest.raises(OnusConfigError, match="k must be >= 1"):
            cls(k=0)
        with pytest.raises(OnusConfigError, match="k must be >= 1"):
            cls(k=-1)


def test_recall_honours_an_overridden_expect_key():
    item = Item(id="i", expect={"expected_docs": ["a"]})
    assert RecallAtK(k=5, expect_key="expected_docs")(item, _obs(["a"])).score == 1.0


def test_graders_declare_themselves_deterministic():
    assert RecallAtK.deterministic is True
    assert ReciprocalRank.deterministic is True


def test_importing_onus_graders_registers_them():
    from onus.registry import GRADERS

    import onus.graders  # noqa: F401

    assert GRADERS["retrieval_recall_at_k"] is RecallAtK
    assert GRADERS["retrieval_mrr"] is ReciprocalRank
