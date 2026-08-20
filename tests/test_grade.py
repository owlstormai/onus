import json
from dataclasses import dataclass
from typing import ClassVar

import pytest

import onus.graders  # noqa: F401
from onus.config import Config, GateSpec, MetricSpec
from onus.grade import GradeReport, grade, load_trace
from onus.graders.retrieval import RecallAtK
from onus.loaders import load_yaml_items
from onus.types import Item, Observation, OnusConfigError, Unevaluable, Verdict


def test_load_trace_keys_observations_by_item_id(tmp_path):
    path = tmp_path / "onus-trace.jsonl"
    path.write_text(
        '{"item_id": "a", "retrieved_ids": ["x"]}\n'
        "\n"
        '{"item_id": "b", "retrieved_ids": []}\n'
    )
    obs = load_trace(path)
    assert set(obs) == {"a", "b"}
    assert obs["a"].data == {"retrieved_ids": ["x"]}


def test_load_trace_rejects_a_line_without_item_id(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text('{"retrieved_ids": []}\n')
    with pytest.raises(Unevaluable, match="item_id"):
        load_trace(path)


def test_load_trace_rejects_duplicate_item_ids(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text('{"item_id": "a"}\n{"item_id": "a"}\n')
    with pytest.raises(Unevaluable, match="duplicate"):
        load_trace(path)


def test_load_trace_rejects_a_line_that_is_valid_json_but_not_an_object(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text('{"item_id":"G-001","route":"x"}\n[1,2]\n')
    with pytest.raises(Unevaluable, match="not a JSON object"):
        load_trace(path)


def test_load_trace_rejects_a_bare_scalar_line(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text("42\n")
    with pytest.raises(Unevaluable, match="not a JSON object"):
        load_trace(path)


def _config():
    return Config(
        loader="yaml",
        loader_args={},
        graders={"doc_recall": RecallAtK(k=5)},
        metrics=(MetricSpec("recall_at_5", "doc_recall", "mean"),),
        gates=(GateSpec("recall_at_5", floor=0.75),),
    )


def _obs_map(tmp_path, lines):
    path = tmp_path / "t.jsonl"
    path.write_text("".join(lines))
    return load_trace(path)


def test_grade_passes_a_gate_that_is_met(tmp_path):
    items = [Item(id="a", expect={"doc_ids": ["x"]})]
    obs = _obs_map(tmp_path, ['{"item_id": "a", "retrieved_ids": ["x"]}\n'])
    report = grade(_config(), items, obs)
    assert report.metrics == {"recall_at_5": 1.0}
    assert report.gate_failures == ()
    assert report.passed is True


def test_grade_fails_a_gate_that_is_missed(tmp_path):
    items = [Item(id="a", expect={"doc_ids": ["x", "y"]})]
    obs = _obs_map(tmp_path, ['{"item_id": "a", "retrieved_ids": ["x"]}\n'])
    report = grade(_config(), items, obs)
    assert report.metrics["recall_at_5"] == 0.5
    assert len(report.gate_failures) == 1
    assert "recall_at_5" in report.gate_failures[0]
    assert "0.500" in report.gate_failures[0]
    assert report.passed is False


def test_grade_raises_unevaluable_when_an_item_has_no_trace_line(tmp_path):
    items = [Item(id="a", expect={"doc_ids": ["x"]})]
    obs = _obs_map(tmp_path, ['{"item_id": "b", "retrieved_ids": ["x"]}\n'])
    with pytest.raises(Unevaluable) as exc:
        grade(_config(), items, obs)
    assert exc.value.item_id == "a"


def test_grade_records_a_verdict_per_item_per_grader(tmp_path):
    items = [Item(id="a", expect={"doc_ids": ["x"]}), Item(id="b", expect={"doc_ids": []})]
    obs = _obs_map(
        tmp_path,
        ['{"item_id": "a", "retrieved_ids": ["x"]}\n', '{"item_id": "b", "retrieved_ids": []}\n'],
    )
    report = grade(_config(), items, obs)
    assert len(report.verdicts) == 2
    assert report.counts["doc_recall"] == {"pass": 1, "fail": 0, "skip": 1}


def test_grade_fails_a_zero_tolerance_gate_on_a_nonzero_count(tmp_path):
    from onus.graders.counts import ZeroToleranceCount

    config = Config(
        loader="yaml",
        loader_args={},
        graders={
            "leaks": ZeroToleranceCount(label="foreign_leaks"),
            "control": ZeroToleranceCount(label="canary_ok", expect_zero=False),
        },
        metrics=(
            MetricSpec("isolation_leaks", "leaks", "sum"),
            MetricSpec("canary_control_rate", "control", "rate"),
        ),
        gates=(
            GateSpec("isolation_leaks", zero_tolerance=True, positive_control="canary_control_rate"),
        ),
    )
    items = [Item(id="a", expect={})]
    obs = _obs_map(
        tmp_path, ['{"item_id": "a", "labels": {"foreign_leaks": 2, "canary_ok": true}}\n']
    )
    report = grade(config, items, obs)
    assert report.metrics["isolation_leaks"] == 2.0
    assert any("isolation_leaks" in f for f in report.gate_failures)


def test_grade_fails_when_the_positive_control_is_not_perfect(tmp_path):
    """Zero leaks means nothing if the canaries were never findable to begin with."""
    from onus.graders.counts import ZeroToleranceCount

    config = Config(
        loader="yaml",
        loader_args={},
        graders={
            "leaks": ZeroToleranceCount(label="foreign_leaks"),
            "control": ZeroToleranceCount(label="canary_ok", expect_zero=False),
        },
        metrics=(
            MetricSpec("isolation_leaks", "leaks", "sum"),
            MetricSpec("canary_control_rate", "control", "rate"),
        ),
        gates=(
            GateSpec("isolation_leaks", zero_tolerance=True, positive_control="canary_control_rate"),
        ),
    )
    items = [Item(id="a", expect={})]
    obs = _obs_map(
        tmp_path, ['{"item_id": "a", "labels": {"foreign_leaks": 0, "canary_ok": false}}\n']
    )
    report = grade(config, items, obs)
    assert report.metrics["isolation_leaks"] == 0.0
    assert any("positive control" in f for f in report.gate_failures)
    assert report.passed is False


def test_grade_honours_tag_selection(tmp_path):
    items = [
        Item(id="a", expect={"doc_ids": ["x"]}, tags=("retrieval",)),
        Item(id="b", expect={"doc_ids": ["x"]}, tags=("abstention",)),
    ]
    obs = _obs_map(
        tmp_path,
        ['{"item_id": "a", "retrieved_ids": ["x"]}\n', '{"item_id": "b", "retrieved_ids": []}\n'],
    )
    report = grade(_config(), items, obs, only=("retrieval",))
    assert report.metrics["recall_at_5"] == 1.0
    assert len(report.verdicts) == 1


def test_grade_honours_limit(tmp_path):
    items = [Item(id=f"i{n}", expect={"doc_ids": ["x"]}) for n in range(4)]
    obs = _obs_map(
        tmp_path, [f'{{"item_id": "i{n}", "retrieved_ids": ["x"]}}\n' for n in range(4)]
    )
    report = grade(_config(), items, obs, limit=2)
    assert len(report.verdicts) == 2


def test_grade_records_a_pipeline_error_as_a_failure_not_a_crash(tmp_path):
    items = [Item(id="a", expect={"doc_ids": ["x"]})]
    obs = _obs_map(tmp_path, ['{"item_id": "a", "error": "pipeline raised TimeoutError"}\n'])
    report = grade(_config(), items, obs)
    assert report.metrics["recall_at_5"] == 0.0
    assert "TimeoutError" in report.verdicts[0].detail


def test_grade_report_rejects_disagreeing_metrics_and_reasons():
    """A metric is undefined iff its value is None. Drift must not be constructible."""
    with pytest.raises(ValueError, match="must match the undefined reasons"):
        GradeReport(metrics={"m": None}, gate_failures=(), verdicts=(), counts={})
    with pytest.raises(ValueError, match="must match the undefined reasons"):
        GradeReport(
            metrics={"m": 1.0}, gate_failures=(), verdicts=(), counts={},
            undefined={"m": "why"},
        )


def test_config_and_grade_agree_end_to_end_on_a_tainted_zero_tolerance_count(tmp_path):
    """The seam, exercised through load_config rather than a hand-built Config.

    Also the regression test for a real bug: a zero-tolerance `sum` silently excluded
    an errored item, reporting a clean count for a run that was never fully measured.
    """
    import onus.graders  # noqa: F401  - registers the shipped graders
    from onus.config import load_config

    (tmp_path / "items.yaml").write_text(
        "items:\n  - id: a\n    expect: {}\n  - id: b\n    expect: {}\n"
    )
    (tmp_path / "onus.yaml").write_text(
        f"""
loader: yaml
loader_args: {{path: {tmp_path / "items.yaml"}}}
graders:
  - name: leaks
    grader: zero_tolerance_count
    label: foreign_leaks
  - name: control
    grader: zero_tolerance_count
    label: canary_ok
    expect_zero: false
metrics:
  isolation_leaks: {{from: leaks, aggregate: sum}}
  canary_control_rate: {{from: control, aggregate: rate}}
gates:
  isolation_leaks:
    zero_tolerance: true
    positive_control: canary_control_rate
"""
    )
    trace = tmp_path / "t.jsonl"
    trace.write_text(
        '{"item_id": "a", "error": "pipeline raised TimeoutError"}\n'
        '{"item_id": "b", "labels": {"foreign_leaks": 0, "canary_ok": true}}\n'
    )
    config = load_config(tmp_path / "onus.yaml")
    report = grade(config, list(load_yaml_items(tmp_path / "items.yaml")), load_trace(trace))

    assert report.metrics["isolation_leaks"] is None, "a count with an unmeasured item is not 0"
    assert "recorded a system error" in report.undefined["isolation_leaks"]
    assert report.passed is False
    assert any("isolation_leaks" in f for f in report.gate_failures)


# --- Fix 5: an exception from a user-registered grader escapes as exit 1 ----


@dataclass(frozen=True)
class _OutOfRangeGrader:
    """Returns a Verdict whose score is outside [0.0, 1.0] -- Verdict.__post_init__
    raises ValueError for this, the exact reproduction the review names."""

    name: ClassVar[str] = "out_of_range"
    reads: ClassVar[tuple[str, ...]] = ()
    deterministic: ClassVar[bool] = True

    def __call__(self, item: Item, obs: Observation) -> Verdict:
        return Verdict(self.name, item.id, 1.5, "bad score")


@dataclass(frozen=True)
class _DivideByZeroGrader:
    name: ClassVar[str] = "divides_by_zero"
    reads: ClassVar[tuple[str, ...]] = ()
    deterministic: ClassVar[bool] = True

    def __call__(self, item: Item, obs: Observation) -> Verdict:
        return Verdict(self.name, item.id, 1 / 0, "unreachable")


def _config_with_grader(label, grader_instance):
    return Config(
        loader="yaml",
        loader_args={},
        graders={label: grader_instance},
        metrics=(MetricSpec(f"{label}_metric", label, "mean"),),
        gates=(),
    )


def test_grade_wraps_an_out_of_range_verdict_as_unevaluable(tmp_path):
    items = [Item(id="a", expect={})]
    obs = _obs_map(tmp_path, ['{"item_id": "a"}\n'])
    config = _config_with_grader("boom", _OutOfRangeGrader())
    with pytest.raises(Unevaluable) as excinfo:
        grade(config, items, obs)
    assert "boom" in str(excinfo.value)
    assert "a" in str(excinfo.value)


def test_grade_wraps_a_grader_zerodivisionerror_as_unevaluable(tmp_path):
    items = [Item(id="a", expect={})]
    obs = _obs_map(tmp_path, ['{"item_id": "a"}\n'])
    config = _config_with_grader("boom", _DivideByZeroGrader())
    with pytest.raises(Unevaluable, match="ZeroDivisionError"):
        grade(config, items, obs)


# --- Fix 8: zero selected items exits 1, not 2 -------------------------------


def test_grade_raises_config_error_when_only_selects_nothing(tmp_path):
    items = [Item(id="a", expect={"doc_ids": ["x"]}, tags=("t1",))]
    obs = _obs_map(tmp_path, ['{"item_id": "a", "retrieved_ids": ["x"]}\n'])
    with pytest.raises(OnusConfigError, match="only"):
        grade(_config(), items, obs, only=("nonexistent-tag",))


def test_grade_raises_config_error_on_a_negative_limit(tmp_path):
    items = [Item(id="a", expect={"doc_ids": ["x"]})]
    obs = _obs_map(tmp_path, ['{"item_id": "a", "retrieved_ids": ["x"]}\n'])
    with pytest.raises(OnusConfigError, match="limit"):
        grade(_config(), items, obs, limit=-1)


def test_grade_raises_config_error_on_a_zero_limit(tmp_path):
    items = [Item(id="a", expect={"doc_ids": ["x"]})]
    obs = _obs_map(tmp_path, ['{"item_id": "a", "retrieved_ids": ["x"]}\n'])
    with pytest.raises(OnusConfigError, match="limit"):
        grade(_config(), items, obs, limit=0)


# --- Fix 1: verdicts carry the config label, not just the grader class name -


def test_grade_attaches_the_config_label_to_each_verdict(tmp_path):
    """Two graders of the same class, under different labels, must stay tellable

    apart. Before this fix, Verdict.grader held only the class name
    ('zero_tolerance_count'), so two differently-configured instances of the
    same grader class produced indistinguishable verdicts.
    """
    from onus.graders.counts import ZeroToleranceCount

    config = Config(
        loader="yaml",
        loader_args={},
        graders={
            "pii_leaks": ZeroToleranceCount(label="pii"),
            "canary": ZeroToleranceCount(label="canary_ok", expect_zero=False),
        },
        metrics=(
            MetricSpec("pii_leak_count", "pii_leaks", "sum"),
            MetricSpec("canary_rate", "canary", "rate"),
        ),
        gates=(),
    )
    items = [Item(id="a", expect={})]
    obs = _obs_map(tmp_path, ['{"item_id": "a", "labels": {"pii": 0, "canary_ok": true}}\n'])
    report = grade(config, items, obs)

    by_label = {v.label: v for v in report.verdicts}
    assert set(by_label) == {"pii_leaks", "canary"}
    # Both verdicts share the same grader class name; only .label tells them apart.
    assert all(v.grader == "zero_tolerance_count" for v in report.verdicts)


# --- drop gates: comparing a metric against a recorded baseline -------------


def _drop_config(drop=0.05):
    return Config(
        loader="yaml",
        loader_args={},
        graders={"doc_recall": RecallAtK(k=5)},
        metrics=(MetricSpec("recall_at_5", "doc_recall", "mean"),),
        gates=(GateSpec("recall_at_5", drop=drop),),
    )


def _hit_items_obs(tmp_path, hits):
    """`hits[n]` is whether item `in` retrieved its one expected document."""
    items = [Item(id=f"i{n}", expect={"doc_ids": ["x"]}) for n in range(len(hits))]
    lines = [
        json.dumps({"item_id": f"i{n}", "retrieved_ids": ["x"] if hit else []}) + "\n"
        for n, hit in enumerate(hits)
    ]
    obs = _obs_map(tmp_path, lines)
    return items, obs


def test_drop_gate_fails_when_the_metric_dropped_more_than_allowed(tmp_path):
    items, obs = _hit_items_obs(tmp_path, [True, True, True, False])  # mean 0.75
    report = grade(_drop_config(drop=0.05), items, obs, baseline={"recall_at_5": 0.90})
    assert report.metrics["recall_at_5"] == 0.75
    assert report.passed is False
    assert report.gate_failures == (
        "recall_at_5: 0.750 is 0.150 below the baseline 0.900 (max allowed drop 0.050)",
    )
    assert report.baseline == {"recall_at_5": 0.90}


def test_drop_gate_passes_on_an_improvement(tmp_path):
    items, obs = _hit_items_obs(tmp_path, [True, True, True, True])  # mean 1.0
    report = grade(_drop_config(drop=0.05), items, obs, baseline={"recall_at_5": 0.90})
    assert report.passed is True
    assert report.baseline == {"recall_at_5": 0.90}


def test_drop_gate_passes_on_a_drop_within_the_allowance(tmp_path):
    items, obs = _hit_items_obs(tmp_path, [True, True, True, False])  # mean 0.75
    # allowed floor = 0.80 - 0.20 = 0.60; 0.75 stays comfortably above it.
    report = grade(_drop_config(drop=0.20), items, obs, baseline={"recall_at_5": 0.80})
    assert report.passed is True


def test_drop_gate_passes_exactly_at_the_boundary(tmp_path):
    """'More than' the allowed drop fails; exactly the allowed drop must pass."""
    items, obs = _hit_items_obs(tmp_path, [True, True, True, False])  # mean 0.75
    # allowed floor = 0.80 - 0.05 = 0.75, exactly the metric's value.
    report = grade(_drop_config(drop=0.05), items, obs, baseline={"recall_at_5": 0.80})
    assert report.metrics["recall_at_5"] == 0.75
    assert report.passed is True
    assert report.gate_failures == ()


def test_drop_gate_on_an_undefined_metric_fails(tmp_path):
    """An empty denominator fails a drop gate exactly as it fails floor/zero-tolerance."""
    items = [Item(id="a", expect={})]  # no doc_ids -> RecallAtK skips -> empty mean
    obs = _obs_map(tmp_path, ['{"item_id": "a", "retrieved_ids": []}\n'])
    report = grade(_drop_config(drop=0.05), items, obs, baseline={"recall_at_5": 0.90})
    assert report.metrics["recall_at_5"] is None
    assert any(
        "recall_at_5" in f and "undefined" in f for f in report.gate_failures
    )
    assert report.passed is False


def test_drop_gate_without_baseline_raises_config_error(tmp_path):
    """Case 1: a drop gate exists but --baseline (nor --no-baseline) was given.

    This is a configuration error, not a vacuous pass: the config asks a
    question ("did this regress?") the invocation supplied no way to answer.
    """
    items, obs = _hit_items_obs(tmp_path, [True])
    with pytest.raises(OnusConfigError, match="recall_at_5"):
        grade(_drop_config(drop=0.05), items, obs)


def test_drop_gate_with_baseline_missing_this_metric_reports_no_baseline(tmp_path):
    """Case 2: --baseline was given, but the metric has no recorded value —
    a genuine first run or a newly added metric. The gate cannot fail, but it
    must be visibly different from an ordinary pass."""
    items, obs = _hit_items_obs(tmp_path, [True])
    report = grade(_drop_config(drop=0.05), items, obs, baseline={"other_metric": 0.5})
    assert report.passed is True
    assert report.no_baseline_gates == ("recall_at_5",)
    assert "recall_at_5" not in report.baseline


def test_drop_gate_with_explicit_empty_baseline_reports_no_baseline(tmp_path):
    """Case 3: --no-baseline, an explicit acknowledgement of no history yet.

    It is represented as an empty mapping and collapses into the same
    'no baseline' handling as case 2, without needing a file at all.
    """
    items, obs = _hit_items_obs(tmp_path, [True])
    report = grade(_drop_config(drop=0.05), items, obs, baseline={})
    assert report.passed is True
    assert report.no_baseline_gates == ("recall_at_5",)


def test_grade_report_rejects_a_metric_in_both_baseline_and_no_baseline_gates():
    with pytest.raises(ValueError, match="baseline"):
        GradeReport(
            metrics={"m": 1.0},
            gate_failures=(),
            verdicts=(),
            counts={},
            baseline={"m": 0.9},
            no_baseline_gates=("m",),
        )
