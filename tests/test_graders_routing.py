import pytest

from onus.graders.routing import ExpectLabel, ExpectRoute
from onus.types import Item, Observation, OnusConfigError, Unevaluable


def test_route_match_records_predicted_and_expected_labels():
    item = Item(id="i", expect={"route": "abstained"})
    obs = Observation(item_id="i", data={"route": "abstained"})
    v = ExpectRoute()(item, obs)
    assert v.score == 1.0
    assert v.labels == {"predicted": "abstained", "expected": "abstained"}


def test_route_mismatch_scores_zero_and_names_both_values():
    item = Item(id="i", expect={"route": "abstained"})
    obs = Observation(item_id="i", data={"route": "auto_answered"})
    v = ExpectRoute()(item, obs)
    assert v.score == 0.0
    assert v.labels == {"predicted": "auto_answered", "expected": "abstained"}
    assert "abstained" in v.detail and "auto_answered" in v.detail


def test_route_skips_item_with_no_route_expectation():
    item = Item(id="i", expect={})
    obs = Observation(item_id="i", data={"route": "auto_answered"})
    assert ExpectRoute()(item, obs).skipped is True


def test_route_raises_unevaluable_when_trace_omits_route():
    item = Item(id="i", expect={"route": "abstained"})
    with pytest.raises(Unevaluable):
        ExpectRoute()(item, Observation(item_id="i", data={}))


def test_expect_label_reads_a_named_label():
    item = Item(id="i", expect={"risk": "high"})
    obs = Observation(item_id="i", data={"labels": {"risk": "high", "satisfaction": "neutral"}})
    v = ExpectLabel(label="risk")(item, obs)
    assert v.score == 1.0
    assert v.labels == {"predicted": "high", "expected": "high"}


def test_expect_label_mismatch():
    item = Item(id="i", expect={"risk": "high"})
    obs = Observation(item_id="i", data={"labels": {"risk": "low"}})
    assert ExpectLabel(label="risk")(item, obs).score == 0.0


def test_expect_label_skips_when_item_has_no_expectation_for_that_label():
    item = Item(id="i", expect={"satisfaction": "frustrated"})
    obs = Observation(item_id="i", data={"labels": {"risk": "low"}})
    assert ExpectLabel(label="risk")(item, obs).skipped is True


def test_expect_label_unevaluable_when_labels_present_but_key_absent():
    item = Item(id="i", expect={"risk": "high"})
    obs = Observation(item_id="i", data={"labels": {"satisfaction": "neutral"}})
    with pytest.raises(Unevaluable) as exc:
        ExpectLabel(label="risk")(item, obs)
    assert exc.value.missing == "labels.risk"


def test_expect_label_unevaluable_when_the_labels_key_is_absent_entirely():
    """Distinct from a missing single label: the trace recorded no labels at all."""
    item = Item(id="i", expect={"risk": "high"})
    with pytest.raises(Unevaluable) as exc:
        ExpectLabel(label="risk")(item, Observation(item_id="i", data={}))
    assert exc.value.missing == "labels"


def test_expect_label_rejects_an_explicitly_empty_label():
    with pytest.raises(OnusConfigError, match="non-empty 'label'"):
        ExpectLabel(label="")


def test_expect_label_omitted_entirely_is_a_config_error():
    """Omission is caught by build_grader's required-parameter check."""
    from onus.registry import build_grader

    with pytest.raises(OnusConfigError, match="missing required parameter"):
        build_grader({"grader": "expect_label"})


def test_route_uses_expect_key_override():
    item = Item(id="i", expect={"expected_route": "abstained"})
    obs = Observation(item_id="i", data={"route": "abstained"})
    assert ExpectRoute(expect_key="expected_route")(item, obs).score == 1.0


def test_route_coerces_both_sides_to_string():
    """YAML gives an int, a JSON trace gives a string. Same value, not a regression."""
    item = Item(id="i", expect={"route": 1})
    obs = Observation(item_id="i", data={"route": "1"})
    assert ExpectRoute()(item, obs).score == 1.0


def test_expect_label_uses_expect_key_override():
    item = Item(id="i", expect={"expected_risk": "high"})
    obs = Observation(item_id="i", data={"labels": {"risk": "high"}})
    v = ExpectLabel(label="risk", expect_key="expected_risk")(item, obs)
    assert v.score == 1.0


def test_expect_label_unevaluable_when_the_label_value_is_null():
    """The system recorded the key but produced no value — an integration gap.

    Scoring this as a mismatch would quietly corrupt the precision and recall
    counts these verdicts feed.
    """
    item = Item(id="i", expect={"risk": "high"})
    obs = Observation(item_id="i", data={"labels": {"risk": None}})
    with pytest.raises(Unevaluable) as exc:
        ExpectLabel(label="risk")(item, obs)
    assert exc.value.missing == "labels.risk"
