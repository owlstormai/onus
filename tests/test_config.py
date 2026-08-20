import pytest

import onus.graders  # noqa: F401  - registers shipped graders
from onus.config import load_config
from onus.types import OnusConfigError

BASE = """
loader: yaml
loader_args:
  path: data/golden/items.yaml

graders:
  - name: doc_recall
    grader: retrieval_recall_at_k
    k: 5
  - name: route_match
    grader: expect_route

metrics:
  recall_at_5: {from: doc_recall, aggregate: mean}
  abstention_recall: {from: route_match, aggregate: recall, positive: abstained}

gates:
  recall_at_5: {floor: 0.85}
"""


def _write(tmp_path, text):
    path = tmp_path / "onus.yaml"
    path.write_text(text)
    return path


def test_loads_a_valid_config(tmp_path):
    cfg = load_config(_write(tmp_path, BASE))
    assert cfg.loader == "yaml"
    assert cfg.loader_args == {"path": "data/golden/items.yaml"}
    assert set(cfg.graders) == {"doc_recall", "route_match"}
    assert cfg.graders["doc_recall"].k == 5
    assert [m.name for m in cfg.metrics] == ["recall_at_5", "abstention_recall"]
    assert [g.metric for g in cfg.gates] == ["recall_at_5"]
    assert cfg.gates[0].floor == 0.85


def test_gated_grader_labels_names_only_graders_backing_a_gate(tmp_path):
    """`recall_at_5` is gated and reads from `doc_recall`; `abstention_recall`

    reads from `route_match` but has no gate. The report needs exactly this
    distinction to prioritise gate-relevant failing rows over merely-reported
    ones (Fix 3).
    """
    cfg = load_config(_write(tmp_path, BASE))
    assert cfg.gated_grader_labels == {"doc_recall"}


def test_gated_grader_labels_includes_a_zero_tolerance_positive_control(tmp_path):
    text = """
loader: yaml
loader_args:
  path: data/golden/items.yaml

graders:
  - name: leaks
    grader: zero_tolerance_count
    label: foreign_leaks
  - name: control
    grader: zero_tolerance_count
    label: canary_ok
    expect_zero: false

metrics:
  isolation_leaks: {from: leaks, aggregate: sum}
  canary_control_rate: {from: control, aggregate: rate}

gates:
  isolation_leaks:
    zero_tolerance: true
    positive_control: canary_control_rate
"""
    cfg = load_config(_write(tmp_path, text))
    assert cfg.gated_grader_labels == {"leaks", "control"}


def test_gate_on_unknown_metric_is_rejected(tmp_path):
    text = BASE + "  mrr: {floor: 0.7}\n"
    with pytest.raises(OnusConfigError, match="gate 'mrr' names no configured metric"):
        load_config(_write(tmp_path, text))


def test_metric_from_unknown_grader_is_rejected(tmp_path):
    text = BASE.replace("{from: doc_recall, aggregate: mean}", "{from: nope, aggregate: mean}")
    with pytest.raises(OnusConfigError, match="metric 'recall_at_5' reads from unknown grader 'nope'"):
        load_config(_write(tmp_path, text))


def test_duplicate_grader_label_is_rejected(tmp_path):
    text = BASE.replace(
        "  - name: route_match\n    grader: expect_route\n",
        "  - name: doc_recall\n    grader: expect_route\n",
    )
    with pytest.raises(OnusConfigError, match="duplicate grader label 'doc_recall'"):
        load_config(_write(tmp_path, text))


def test_gate_needs_exactly_one_of_floor_or_zero_tolerance(tmp_path):
    text = BASE.replace("  recall_at_5: {floor: 0.85}", "  recall_at_5: {}")
    with pytest.raises(OnusConfigError, match="exactly one of 'floor', 'zero_tolerance', or 'drop'"):
        load_config(_write(tmp_path, text))


# --- invariant 3.1: a zero-tolerance gate must declare a positive control ---

ISOLATION = """
loader: yaml
loader_args: {path: data/golden/items.yaml}

graders:
  - name: leaks
    grader: zero_tolerance_count
    label: foreign_leaks
  - name: canary_control
    grader: zero_tolerance_count
    label: canary_found_in_own_scope
    expect_zero: false

metrics:
  isolation_leaks: {from: leaks, aggregate: sum}
  canary_control_rate: {from: canary_control, aggregate: rate}

gates:
  isolation_leaks:
    zero_tolerance: true
    positive_control: canary_control_rate
"""


def test_zero_tolerance_gate_with_positive_control_loads(tmp_path):
    cfg = load_config(_write(tmp_path, ISOLATION))
    gate = cfg.gates[0]
    assert gate.zero_tolerance is True
    assert gate.positive_control == "canary_control_rate"


def test_zero_tolerance_gate_without_positive_control_is_rejected(tmp_path):
    text = ISOLATION.replace("    positive_control: canary_control_rate\n", "")
    with pytest.raises(OnusConfigError, match="must name a 'positive_control'"):
        load_config(_write(tmp_path, text))


def test_positive_control_must_name_a_configured_metric(tmp_path):
    text = ISOLATION.replace("positive_control: canary_control_rate", "positive_control: nope")
    with pytest.raises(OnusConfigError, match="positive_control 'nope' names no configured metric"):
        load_config(_write(tmp_path, text))


def test_positive_control_may_not_be_the_gated_metric_itself(tmp_path):
    text = ISOLATION.replace("positive_control: canary_control_rate", "positive_control: isolation_leaks")
    with pytest.raises(OnusConfigError, match="cannot be its own positive_control"):
        load_config(_write(tmp_path, text))


def test_a_non_numeric_floor_is_rejected(tmp_path):
    """A bare ValueError from float() would escape the CLI's OnusError handler."""
    text = BASE.replace("{floor: 0.85}", "{floor: high}")
    with pytest.raises(OnusConfigError, match="is not a number"):
        load_config(_write(tmp_path, text))


def test_a_nan_floor_is_rejected(tmp_path):
    """YAML 1.1 parses `.nan` as a real float, so float() alone never raises here.

    A NaN floor would make `value < floor` False for every value -- the gate
    could never fail no matter how far the metric collapsed. Same shape as the
    NaN `drop` gap above, fixed the same way.
    """
    text = BASE.replace("{floor: 0.85}", "{floor: .nan}")
    with pytest.raises(OnusConfigError, match="not a finite number"):
        load_config(_write(tmp_path, text))


def test_an_infinite_floor_is_rejected(tmp_path):
    text = BASE.replace("{floor: 0.85}", "{floor: .inf}")
    with pytest.raises(OnusConfigError, match="not a finite number"):
        load_config(_write(tmp_path, text))


def test_a_positive_control_on_a_floor_gate_is_rejected(tmp_path):
    """Silently ignoring it would leave the author believing they had a control."""
    text = BASE.replace(
        "  recall_at_5: {floor: 0.85}",
        "  recall_at_5: {floor: 0.85, positive_control: abstention_recall}",
    )
    with pytest.raises(OnusConfigError, match="not a zero-tolerance gate"):
        load_config(_write(tmp_path, text))


# --- invariant 3.2: only a deterministic grader may hold a blocking gate ---


def test_gate_on_a_nondeterministic_grader_is_rejected(tmp_path, monkeypatch):
    from dataclasses import dataclass
    from typing import ClassVar

    from onus.registry import GRADERS
    from onus.types import Item, Observation, Verdict

    @dataclass(frozen=True)
    class Judge:
        name: ClassVar[str] = "model_judge"
        reads: ClassVar[tuple[str, ...]] = ("answer_text",)
        deterministic: ClassVar[bool] = False

        def __call__(self, item: Item, obs: Observation) -> Verdict:
            return Verdict(self.name, item.id, 1.0, "vibes")

    monkeypatch.setitem(GRADERS, "model_judge", Judge)
    text = """
loader: yaml
loader_args: {path: x.yaml}
graders:
  - name: judged
    grader: model_judge
metrics:
  judged_quality: {from: judged, aggregate: mean}
gates:
  judged_quality: {floor: 0.8}
"""
    with pytest.raises(OnusConfigError, match="grader 'model_judge' is not deterministic"):
        load_config(_write(tmp_path, text))


def test_nondeterministic_grader_may_be_reported_without_a_gate(tmp_path, monkeypatch):
    from dataclasses import dataclass
    from typing import ClassVar

    from onus.registry import GRADERS
    from onus.types import Item, Observation, Verdict

    @dataclass(frozen=True)
    class Judge:
        name: ClassVar[str] = "model_judge"
        reads: ClassVar[tuple[str, ...]] = ("answer_text",)
        deterministic: ClassVar[bool] = False

        def __call__(self, item: Item, obs: Observation) -> Verdict:
            return Verdict(self.name, item.id, 1.0, "vibes")

    monkeypatch.setitem(GRADERS, "model_judge", Judge)
    text = """
loader: yaml
loader_args: {path: x.yaml}
graders:
  - name: judged
    grader: model_judge
  - name: doc_recall
    grader: retrieval_recall_at_k
metrics:
  judged_quality: {from: judged, aggregate: mean}
  recall_at_5: {from: doc_recall, aggregate: mean}
gates:
  recall_at_5: {floor: 0.85}
"""
    cfg = load_config(_write(tmp_path, text))
    assert "judged_quality" in {m.name for m in cfg.metrics}
    assert [g.metric for g in cfg.gates] == ["recall_at_5"]


def test_a_nondeterministic_positive_control_is_rejected(tmp_path, monkeypatch):
    """A control held by a non-deterministic grader cannot prove the gate it guards."""
    from dataclasses import dataclass
    from typing import ClassVar

    from onus.registry import GRADERS
    from onus.types import Item, Observation, Verdict

    @dataclass(frozen=True)
    class Judge:
        name: ClassVar[str] = "model_judge"
        reads: ClassVar[tuple[str, ...]] = ("answer_text",)
        deterministic: ClassVar[bool] = False

        def __call__(self, item: Item, obs: Observation) -> Verdict:
            return Verdict(self.name, item.id, 1.0, "vibes")

    monkeypatch.setitem(GRADERS, "model_judge", Judge)
    text = """
loader: yaml
loader_args: {path: x.yaml}
graders:
  - name: leaks
    grader: zero_tolerance_count
    label: foreign_leaks
  - name: judged_control
    grader: model_judge
metrics:
  isolation_leaks: {from: leaks, aggregate: sum}
  control_rate: {from: judged_control, aggregate: rate}
gates:
  isolation_leaks:
    zero_tolerance: true
    positive_control: control_rate
"""
    with pytest.raises(OnusConfigError, match="is not deterministic"):
        load_config(_write(tmp_path, text))


def test_precision_metric_without_positive_is_rejected(tmp_path):
    text = BASE.replace(", positive: abstained", "")
    with pytest.raises(OnusConfigError, match="requires a 'positive'"):
        load_config(_write(tmp_path, text))


# --- Fix 6: a typo in the `gates:` block yields a permanently green build ----


def test_unknown_top_level_key_is_rejected(tmp_path):
    """`gate:` (singular) is a typo for `gates:` -- without this check there is no
    `gates` key at all, nothing can fail, and the build is permanently green."""
    text = BASE.replace("gates:\n  recall_at_5: {floor: 0.85}\n", "gate:\n  recall_at_5: {floor: 0.85}\n")
    with pytest.raises(OnusConfigError, match="gate"):
        load_config(_write(tmp_path, text))


def test_unknown_key_in_metric_body_is_rejected(tmp_path):
    """`floor:` belongs in a gate body, not a metric body; landing here it was
    silently ignored instead of rejected."""
    text = BASE.replace(
        "recall_at_5: {from: doc_recall, aggregate: mean}",
        "recall_at_5: {from: doc_recall, aggregate: mean, floor: 0.9}",
    )
    with pytest.raises(OnusConfigError, match="floor"):
        load_config(_write(tmp_path, text))


def test_unknown_key_in_gate_body_is_rejected(tmp_path):
    text = BASE.replace(
        "recall_at_5: {floor: 0.85}",
        "recall_at_5: {floor: 0.85, bogus: 1}",
    )
    with pytest.raises(OnusConfigError, match="bogus"):
        load_config(_write(tmp_path, text))


# --- Fix 7: `positive:` silently ignored on mean/rate/sum --------------------


def test_positive_on_a_rate_aggregate_is_rejected(tmp_path):
    """{aggregate: rate, positive: abstained} reports overall route accuracy while
    the author believes they gated the abstained class. Only precision/recall
    consume `positive`."""
    text = BASE.replace(
        "abstention_recall: {from: route_match, aggregate: recall, positive: abstained}\n",
        "abstention_recall: {from: route_match, aggregate: recall, positive: abstained}\n"
        "  route_accuracy: {from: route_match, aggregate: rate, positive: abstained}\n",
    )
    with pytest.raises(OnusConfigError, match="positive"):
        load_config(_write(tmp_path, text))


# --- drop gates: a third gate kind, comparing against a recorded baseline ----

DROP_BASE = BASE.replace("gates:\n  recall_at_5: {floor: 0.85}\n", "gates:\n  recall_at_5: {drop: 0.02}\n")


def test_drop_gate_loads(tmp_path):
    cfg = load_config(_write(tmp_path, DROP_BASE))
    gate = cfg.gates[0]
    assert gate.floor is None
    assert gate.zero_tolerance is False
    assert gate.drop == 0.02


def test_drop_gate_metrics_property_lists_only_drop_gates(tmp_path):
    cfg = load_config(_write(tmp_path, DROP_BASE))
    assert cfg.drop_gate_metrics == ("recall_at_5",)


def test_drop_gate_metrics_property_is_empty_without_any_drop_gates(tmp_path):
    cfg = load_config(_write(tmp_path, BASE))
    assert cfg.drop_gate_metrics == ()


def test_a_gate_cannot_combine_floor_and_drop(tmp_path):
    text = BASE.replace("  recall_at_5: {floor: 0.85}", "  recall_at_5: {floor: 0.85, drop: 0.02}")
    with pytest.raises(OnusConfigError, match="exactly one of"):
        load_config(_write(tmp_path, text))


def test_a_gate_cannot_combine_zero_tolerance_and_drop(tmp_path):
    text = ISOLATION.replace(
        "  isolation_leaks:\n    zero_tolerance: true\n    positive_control: canary_control_rate\n",
        "  isolation_leaks:\n    zero_tolerance: true\n    positive_control: canary_control_rate\n"
        "    drop: 0.02\n",
    )
    with pytest.raises(OnusConfigError, match="exactly one of"):
        load_config(_write(tmp_path, text))


def test_a_non_numeric_drop_is_rejected(tmp_path):
    """A bare ValueError from float() would escape the CLI's OnusError handler,
    the same reason `floor` is guarded."""
    text = DROP_BASE.replace("{drop: 0.02}", "{drop: lots}")
    with pytest.raises(OnusConfigError, match="is not a number"):
        load_config(_write(tmp_path, text))


def test_a_negative_drop_is_rejected(tmp_path):
    """A negative allowance would silently never fire."""
    text = DROP_BASE.replace("{drop: 0.02}", "{drop: -0.02}")
    with pytest.raises(OnusConfigError, match="negative"):
        load_config(_write(tmp_path, text))


def test_a_nan_drop_is_rejected(tmp_path):
    """YAML 1.1 parses `.nan` as a real float, so float() alone never raises here.

    A NaN drop would make `value < baseline - drop` False for every value --
    the gate could never fail no matter how far the metric collapsed. Found by
    deliberately trying to make a drop gate pass vacuously.
    """
    text = DROP_BASE.replace("{drop: 0.02}", "{drop: .nan}")
    with pytest.raises(OnusConfigError, match="not a finite number"):
        load_config(_write(tmp_path, text))


def test_an_infinite_drop_is_rejected(tmp_path):
    text = DROP_BASE.replace("{drop: 0.02}", "{drop: .inf}")
    with pytest.raises(OnusConfigError, match="not a finite number"):
        load_config(_write(tmp_path, text))


def test_a_positive_control_on_a_drop_gate_is_rejected(tmp_path):
    text = DROP_BASE.replace(
        "  recall_at_5: {drop: 0.02}",
        "  recall_at_5: {drop: 0.02, positive_control: abstention_recall}",
    )
    with pytest.raises(OnusConfigError, match="not a zero-tolerance gate"):
        load_config(_write(tmp_path, text))
