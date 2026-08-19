import dataclasses
from dataclasses import dataclass
from typing import ClassVar

import pytest

from onus.types import (
    EmptyMetric,
    Grader,
    Item,
    Observation,
    OnusConfigError,
    OnusError,
    Unevaluable,
    Verdict,
)


def test_item_defaults_to_no_tags():
    item = Item(id="G-001", expect={"route": "abstained"})
    assert item.tags == ()


def test_observation_require_returns_present_value():
    obs = Observation(item_id="G-001", data={"retrieved_ids": ["a", "b"]})
    assert obs.require("retrieved_ids", "some_grader") == ["a", "b"]


def test_observation_require_raises_unevaluable_when_key_absent():
    obs = Observation(item_id="G-001", data={})
    with pytest.raises(Unevaluable) as exc:
        obs.require("retrieved_ids", "retrieval_recall_at_k")
    assert exc.value.item_id == "G-001"
    assert exc.value.grader == "retrieval_recall_at_k"
    assert exc.value.missing == "retrieved_ids"
    assert "retrieved_ids" in str(exc.value)


def test_observation_require_treats_none_as_absent():
    obs = Observation(item_id="G-001", data={"retrieved_ids": None})
    with pytest.raises(Unevaluable):
        obs.require("retrieved_ids", "retrieval_recall_at_k")


def test_observation_require_accepts_empty_list_as_present():
    obs = Observation(item_id="G-001", data={"retrieved_ids": []})
    assert obs.require("retrieved_ids", "retrieval_recall_at_k") == []


def test_verdict_status_is_derived_from_score():
    assert Verdict("g", "i", 1.0, "ok").status == "pass"
    assert Verdict("g", "i", 0.4, "partial").status == "fail"
    assert Verdict("g", "i", 0.0, "no").status == "fail"
    assert Verdict("g", "i", None, "n/a").status == "skip"


def test_verdict_skipped_flag():
    assert Verdict("g", "i", None, "n/a").skipped is True
    assert Verdict("g", "i", 0.0, "no").skipped is False


def test_verdict_rejects_score_outside_unit_interval():
    with pytest.raises(ValueError):
        Verdict("g", "i", 1.5, "bad")
    with pytest.raises(ValueError):
        Verdict("g", "i", -0.1, "bad")


def test_malformed_trace_carries_only_a_message():
    exc = Unevaluable.malformed_trace("t.jsonl: line 2 has no 'item_id'")
    assert str(exc) == "t.jsonl: line 2 has no 'item_id'"
    assert exc.item_id is None
    assert exc.grader is None
    assert exc.missing is None


def test_errors_are_distinct_exception_types():
    assert not issubclass(Unevaluable, OnusConfigError)
    assert not issubclass(EmptyMetric, OnusConfigError)


def test_all_errors_share_the_onus_error_base():
    for cls in (OnusConfigError, Unevaluable, EmptyMetric):
        assert issubclass(cls, OnusError)


def test_frozen_dataclass_with_classvar_fields_satisfies_grader_protocol():
    """Every concrete grader in later tasks has this shape. Pin the behaviour."""

    @dataclass(frozen=True)
    class FakeGrader:
        k: int = 3
        name: ClassVar[str] = "fake"
        reads: ClassVar[tuple[str, ...]] = ("answer_text",)
        deterministic: ClassVar[bool] = True

        def __call__(self, item: Item, obs: Observation) -> Verdict:
            return Verdict(self.name, item.id, 1.0, "ok")

    assert isinstance(FakeGrader(), Grader)


def test_verdict_is_frozen():
    verdict = Verdict("g", "i", 1.0, "ok")
    with pytest.raises(dataclasses.FrozenInstanceError):
        verdict.score = 0.0  # type: ignore[misc]


def test_each_verdict_gets_its_own_labels_dict():
    assert Verdict("g", "i", 1.0, "ok").labels is not Verdict("g", "j", 1.0, "ok").labels
