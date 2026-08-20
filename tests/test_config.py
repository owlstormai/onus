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
    with pytest.raises(OnusConfigError, match="exactly one of 'floor' or 'zero_tolerance'"):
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
