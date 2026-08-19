import pytest

from onus.graders._shared import applies, expected_ids, observed_ids
from onus.types import Item, Observation, OnusConfigError, Unevaluable


def test_expected_ids_returns_empty_when_the_key_is_absent():
    assert expected_ids(Item(id="i", expect={}), "doc_ids") == []


def test_expected_ids_coerces_and_deduplicates_preserving_order():
    item = Item(id="i", expect={"doc_ids": ["b", 7, "b", "a"]})
    assert expected_ids(item, "doc_ids") == ["b", "7", "a"]


def test_expected_ids_can_skip_deduplication():
    item = Item(id="i", expect={"doc_ids": ["b", "b"]})
    assert expected_ids(item, "doc_ids", dedupe=False) == ["b", "b"]


def test_expected_ids_rejects_a_bare_string():
    """`doc_ids: policy-42` without brackets would otherwise grade per character."""
    item = Item(id="i", expect={"doc_ids": "policy-42"})
    with pytest.raises(OnusConfigError, match="must be a list of ids, got str"):
        expected_ids(item, "doc_ids")


def test_expected_ids_rejects_a_mapping():
    item = Item(id="i", expect={"doc_ids": {"a": 1}})
    with pytest.raises(OnusConfigError, match="must be a list of ids, got dict"):
        expected_ids(item, "doc_ids")


def test_observed_ids_coerces_without_deduplicating():
    obs = Observation(item_id="i", data={"retrieved_ids": ["a", 7, "a"]})
    assert observed_ids(obs, "g", "retrieved_ids") == ["a", "7", "a"]


def test_observed_ids_accepts_an_empty_list():
    obs = Observation(item_id="i", data={"retrieved_ids": []})
    assert observed_ids(obs, "g", "retrieved_ids") == []


def test_observed_ids_raises_when_the_key_is_absent():
    with pytest.raises(Unevaluable):
        observed_ids(Observation(item_id="i", data={}), "g", "retrieved_ids")


def test_observed_ids_rejects_a_bare_string():
    obs = Observation(item_id="i", data={"retrieved_ids": "policy-42"})
    with pytest.raises(Unevaluable, match="must be a list of ids, got str"):
        observed_ids(obs, "g", "retrieved_ids")


def test_observed_ids_error_carries_the_item_and_grader():
    """The command line's error reporting will read these fields."""
    obs = Observation(item_id="G-001", data={"retrieved_ids": "policy-42"})
    with pytest.raises(Unevaluable) as exc:
        observed_ids(obs, "retrieval_recall_at_k", "retrieved_ids")
    assert exc.value.item_id == "G-001"
    assert exc.value.grader == "retrieval_recall_at_k"
    assert exc.value.missing == "retrieved_ids"


def test_applies_is_false_when_the_key_is_absent():
    assert applies(Item(id="i", expect={}), "g", "grounded") is False


def test_applies_reads_a_boolean():
    assert applies(Item(id="i", expect={"grounded": True}), "g", "grounded") is True
    assert applies(Item(id="i", expect={"grounded": False}), "g", "grounded") is False


def test_applies_rejects_a_non_boolean():
    with pytest.raises(OnusConfigError, match="must be true or false, got int"):
        applies(Item(id="i", expect={"grounded": 1}), "g", "grounded")
