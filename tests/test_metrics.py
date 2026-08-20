import pytest

from onus.metrics import AGGREGATIONS, aggregate
from onus.types import EmptyMetric, OnusConfigError, Verdict


def _v(score, predicted=None, expected=None, value=None):
    labels = {}
    if predicted is not None:
        labels["predicted"] = predicted
    if expected is not None:
        labels["expected"] = expected
    return Verdict("g", "i", score, "d", labels=labels, value=value)


def test_mean_ignores_skipped_verdicts():
    assert aggregate("m", "mean", [_v(1.0), _v(0.5), _v(None)]) == pytest.approx(0.75)


def test_rate_counts_only_full_scores():
    assert aggregate("m", "rate", [_v(1.0), _v(0.99), _v(0.0)]) == pytest.approx(1 / 3)


def test_precision_over_predicted_positives():
    verdicts = [
        _v(1.0, predicted="abstained", expected="abstained"),
        _v(0.0, predicted="abstained", expected="auto"),
        _v(1.0, predicted="auto", expected="auto"),
    ]
    assert aggregate("m", "precision", verdicts, positive="abstained") == pytest.approx(0.5)


def test_recall_over_expected_positives():
    verdicts = [
        _v(1.0, predicted="abstained", expected="abstained"),
        _v(0.0, predicted="auto", expected="abstained"),
        _v(1.0, predicted="auto", expected="auto"),
    ]
    assert aggregate("m", "recall", verdicts, positive="abstained") == pytest.approx(0.5)


def test_sum_adds_raw_values():
    assert aggregate("m", "sum", [_v(0.0, value=3.0), _v(1.0, value=0.0)]) == 3.0


def test_empty_verdict_list_is_an_error_not_a_score():
    with pytest.raises(EmptyMetric, match="no verdicts"):
        aggregate("recall_at_5", "mean", [])


def test_all_skipped_is_an_error_not_a_score():
    with pytest.raises(EmptyMetric, match="every verdict was skipped"):
        aggregate("recall_at_5", "mean", [_v(None), _v(None)])


def test_precision_with_no_predicted_positives_is_an_error():
    """A system that never abstains must not score 1.0 for abstention precision."""
    verdicts = [_v(1.0, predicted="auto", expected="auto")]
    with pytest.raises(EmptyMetric, match="no verdict predicted 'abstained'"):
        aggregate("abstention_precision", "precision", verdicts, positive="abstained")


def test_recall_with_no_expected_positives_is_an_error():
    verdicts = [_v(1.0, predicted="auto", expected="auto")]
    with pytest.raises(EmptyMetric, match="no verdict expected 'abstained'"):
        aggregate("abstention_recall", "recall", verdicts, positive="abstained")


def test_precision_requires_a_positive_class():
    """A misconfigured metric, not an empty denominator."""
    with pytest.raises(OnusConfigError, match="requires a 'positive'"):
        aggregate("m", "precision", [_v(1.0, predicted="a", expected="a")])


def test_sum_requires_values():
    with pytest.raises(EmptyMetric, match="no verdict carried a value"):
        aggregate("m", "sum", [_v(1.0)])


def test_unknown_aggregation_is_a_config_error():
    with pytest.raises(OnusConfigError, match="unknown aggregation"):
        aggregate("m", "median", [_v(1.0)])


def test_registered_aggregation_names():
    assert set(AGGREGATIONS) == {"mean", "rate", "precision", "recall", "sum"}


def test_every_declared_aggregation_has_an_implementation():
    """AGGREGATIONS is derived from the dispatch table, so drift cannot be expressed.

    A name in the tuple with no implementation would pass the config layer's
    membership check and then fall through to whichever branch was last, returning a
    number computed as the wrong metric.
    """
    from onus.metrics import _AGGREGATORS

    assert set(AGGREGATIONS) == set(_AGGREGATORS)
    assert all(callable(fn) for fn in _AGGREGATORS.values())


def test_recall_can_collapse_to_zero_without_being_empty():
    """The scenario the library was built around: a system that stopped abstaining.

    Distinct from an empty denominator — some verdict did expect the positive class,
    so recall is a real 0.0 and the gate should fail on the number, not error.
    """
    verdicts = [
        _v(0.0, predicted="auto", expected="abstained"),
        _v(1.0, predicted="auto", expected="auto"),
    ]
    assert aggregate("m", "recall", verdicts, positive="abstained") == 0.0
