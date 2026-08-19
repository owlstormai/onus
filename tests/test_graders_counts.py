import pytest

from onus.graders.counts import ZeroToleranceCount
from onus.types import Item, Observation, OnusConfigError, Unevaluable, Verdict

ITEM = Item(id="acct_0001", expect={})


def _obs(labels):
    return Observation(item_id="acct_0001", data={"labels": labels})


def test_zero_count_passes_and_records_raw_value():
    v = ZeroToleranceCount(label="foreign_leaks")(ITEM, _obs({"foreign_leaks": 0}))
    assert v.score == 1.0
    assert v.value == 0.0


def test_nonzero_count_fails_and_records_raw_value():
    v = ZeroToleranceCount(label="foreign_leaks")(ITEM, _obs({"foreign_leaks": 3}))
    assert v.score == 0.0
    assert v.value == 3.0
    assert "foreign_leaks=3" in v.detail


def test_boolean_control_true_passes():
    v = ZeroToleranceCount(label="canary_found_in_own_scope", expect_zero=False)(
        ITEM, _obs({"canary_found_in_own_scope": True})
    )
    assert v.score == 1.0


def test_boolean_control_false_fails():
    v = ZeroToleranceCount(label="canary_found_in_own_scope", expect_zero=False)(
        ITEM, _obs({"canary_found_in_own_scope": False})
    )
    assert v.score == 0.0


def test_unevaluable_when_label_absent():
    with pytest.raises(Unevaluable) as exc:
        ZeroToleranceCount(label="foreign_leaks")(ITEM, _obs({"other": 0}))
    assert exc.value.missing == "labels.foreign_leaks"


def test_unevaluable_when_labels_key_absent():
    with pytest.raises(Unevaluable):
        ZeroToleranceCount(label="foreign_leaks")(ITEM, Observation(item_id="acct_0001", data={}))


def test_rejects_an_explicitly_empty_label():
    with pytest.raises(OnusConfigError, match="non-empty 'label'"):
        ZeroToleranceCount(label="")


def test_unevaluable_when_the_count_is_not_a_number():
    """A bare ValueError from float() would escape the CLI's OnusError handler."""
    with pytest.raises(Unevaluable, match="not a number or boolean"):
        ZeroToleranceCount(label="foreign_leaks")(ITEM, _obs({"foreign_leaks": "three"}))


def test_a_count_above_one_still_records_its_raw_value():
    """`value` is deliberately un-normalised: a gate sums raw leak counts."""
    v = ZeroToleranceCount(label="foreign_leaks")(ITEM, _obs({"foreign_leaks": 47}))
    assert v.value == 47.0
    assert v.score == 0.0, "score stays in [0,1] even though value does not"


def test_never_skips_a_zero_tolerance_check():
    """A skipped zero-tolerance item would be indistinguishable from a clean one."""
    v = ZeroToleranceCount(label="foreign_leaks")(ITEM, _obs({"foreign_leaks": 0}))
    assert isinstance(v, Verdict)
    assert v.skipped is False
