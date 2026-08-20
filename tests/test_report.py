import json
from pathlib import Path

import pytest

from onus.config import Config, GateSpec, MetricSpec
from onus.grade import GradeReport
from onus.report import (
    MAX_SUMMARY_FAILURES,
    append_history,
    badge_payload,
    gate_badge_payload,
    read_baseline,
    write_all,
)
from onus.types import OnusConfigError, Verdict


def _config():
    return Config(
        loader="yaml",
        loader_args={},
        graders={},
        metrics=(MetricSpec("recall_at_5", "doc_recall", "mean"),),
        gates=(GateSpec("recall_at_5", floor=0.85),),
    )


def _config_with_ungated_metric():
    """A gated grader ('doc_recall') alongside an ungated, reported-only one

    ('claim_support') — the shape Fix 3 needs to tell a real gate failure apart
    from a partial score nobody gates.
    """
    return Config(
        loader="yaml",
        loader_args={},
        graders={},
        metrics=(
            MetricSpec("recall_at_5", "doc_recall", "mean"),
            MetricSpec("claim_support_mean", "claim_support", "mean"),
        ),
        gates=(GateSpec("recall_at_5", floor=0.85),),
    )


def _report(metrics=None, failures=(), verdicts=()):
    return GradeReport(
        metrics=metrics or {"recall_at_5": 0.5},
        gate_failures=tuple(failures),
        verdicts=tuple(verdicts),
        counts={"doc_recall": {"pass": 1, "fail": 1, "skip": 0}},
        n_items=2,
    )


def test_badge_green_at_or_above_threshold():
    assert badge_payload("recall_at_5", 0.9, 0.85)["color"] == "brightgreen"


def test_badge_orange_just_below_threshold():
    assert badge_payload("recall_at_5", 0.81, 0.85)["color"] == "orange"


def test_badge_red_well_below_threshold():
    assert badge_payload("recall_at_5", 0.4, 0.85)["color"] == "red"


def test_badge_payload_shape():
    payload = badge_payload("recall_at_5", 0.9, 0.85)
    assert payload["schemaVersion"] == 1
    assert payload["label"] == "onus: recall_at_5"
    assert payload["message"] == "90%"


def test_zero_tolerance_badge_is_a_count_not_a_percentage():
    payload = badge_payload("isolation_leaks", 3.0, None, zero_tolerance=True)
    assert payload["message"] == "3"
    assert payload["color"] == "red"
    assert badge_payload("isolation_leaks", 0.0, None, zero_tolerance=True)["color"] == "brightgreen"


def test_write_all_produces_every_artifact(tmp_path):
    write_all(_report(), _config(), tmp_path)
    results = json.loads((tmp_path / "results.json").read_text())
    assert results["metrics"]["recall_at_5"] == 0.5
    assert results["passed"] is False or results["passed"] is True
    assert (tmp_path / "summary.md").exists()
    assert (tmp_path / "badges" / "recall_at_5.json").exists()
    assert (tmp_path / "history.jsonl").exists()


def test_summary_names_each_gate_and_its_floor(tmp_path):
    write_all(_report(failures=["recall_at_5: 0.500 below floor 0.850"]), _config(), tmp_path)
    text = (tmp_path / "summary.md").read_text()
    assert "recall_at_5" in text
    assert "0.850" in text or "85%" in text
    assert "below floor" in text


def test_summary_lists_failing_items_with_reasons(tmp_path):
    verdicts = [Verdict("doc_recall", "G-007", 0.0, "0/1 expected docs in top-5; missing ['enc-policy']")]
    write_all(_report(verdicts=verdicts), _config(), tmp_path)
    text = (tmp_path / "summary.md").read_text()
    assert "G-007" in text
    assert "enc-policy" in text


def test_summary_caps_the_failing_item_table(tmp_path):
    verdicts = [Verdict("doc_recall", f"G-{n:03d}", 0.0, "missed") for n in range(MAX_SUMMARY_FAILURES + 5)]
    write_all(_report(verdicts=verdicts), _config(), tmp_path)
    text = (tmp_path / "summary.md").read_text()
    assert "5 more in results.json" in text


def test_summary_escapes_pipes_so_the_table_survives(tmp_path):
    verdicts = [Verdict("doc_recall", "G-001", 0.0, "found a|b|c")]
    write_all(_report(verdicts=verdicts), _config(), tmp_path)
    assert r"a\|b\|c" in (tmp_path / "summary.md").read_text()


def test_summary_omits_the_failing_table_when_everything_passed(tmp_path):
    verdicts = [Verdict("doc_recall", "G-001", 1.0, "ok")]
    write_all(_report(metrics={"recall_at_5": 1.0}, verdicts=verdicts), _config(), tmp_path)
    assert "Failing items" not in (tmp_path / "summary.md").read_text()


def test_summary_renders_an_undefined_metric_as_a_word_not_a_number(tmp_path):
    """Formatting None with :.3f would raise; printing 0.000 would be a lie."""
    report = GradeReport(
        metrics={"recall_at_5": None},
        gate_failures=("recall_at_5: undefined — no verdict predicted 'abstained'",),
        verdicts=(),
        counts={},
        n_items=2,
        undefined={"recall_at_5": "no verdict predicted 'abstained'"},
    )
    write_all(report, _config(), tmp_path)
    text = (tmp_path / "summary.md").read_text()
    assert "undefined" in text
    assert "no verdict predicted" in text
    badge = json.loads((tmp_path / "badges" / "recall_at_5.json").read_text())
    assert badge["message"] == "undefined"
    assert badge["color"] == "red"
    assert json.loads((tmp_path / "results.json").read_text())["metrics"]["recall_at_5"] is None


def test_history_appends_rather_than_overwrites(tmp_path):
    append_history(_report(), tmp_path, ran_at="2026-08-19T00:00:00+00:00")
    append_history(_report(), tmp_path, ran_at="2026-08-19T01:00:00+00:00")
    lines = (tmp_path / "history.jsonl").read_text().strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["ran_at"] == "2026-08-19T00:00:00+00:00"
    assert json.loads(lines[1])["metrics"]["recall_at_5"] == 0.5


# --- Fix 3: a crashed item floods the failing-items table with one row per --
# --- grader, and an ungated partial score reads as a real failure -----------


def test_summary_collapses_a_crashed_items_repeated_grader_rows_into_one(tmp_path):
    """One crashed item graded by three graders currently produces three

    identical 'system error' rows in the table. It must produce exactly one.
    """
    detail = "system error: TimeoutError: upstream retriever did not respond in 30s"
    verdicts = [
        Verdict("doc_recall", "G-004", 0.0, detail),
        Verdict("route_match", "G-004", 0.0, detail),
        Verdict("claim_support", "G-004", 0.0, detail),
    ]
    report = GradeReport(
        metrics={"recall_at_5": 0.5},
        gate_failures=("recall_at_5: 0.500 below floor 0.850",),
        verdicts=tuple(verdicts),
        counts={},
        n_items=1,
        errors=("G-004",),
    )
    write_all(report, _config(), tmp_path)
    text = (tmp_path / "summary.md").read_text()
    table_rows = [line for line in text.splitlines() if line.startswith("| — | G-004")]
    assert len(table_rows) == 1
    assert "no grader ran" in text
    assert "TimeoutError" in text


def test_summary_prefers_gated_failures_over_ungated_ones_when_truncating(tmp_path):
    gated = [
        Verdict("doc_recall", f"G-{n:03d}", 0.0, "missed", label="doc_recall")
        for n in range(MAX_SUMMARY_FAILURES)
    ]
    # Ungated appears first in verdict order, but must still be the one dropped
    # once the table is full — it explains nothing a gate cares about.
    ungated = [Verdict("claim_support", "G-999", 0.9, "mean support 0.9000", label="claim_support")]
    report = GradeReport(
        metrics={"recall_at_5": 0.0, "claim_support_mean": 0.9},
        gate_failures=("recall_at_5: 0.000 below floor 0.850",),
        verdicts=tuple(ungated + gated),
        counts={},
        n_items=MAX_SUMMARY_FAILURES + 1,
    )
    write_all(report, _config_with_ungated_metric(), tmp_path)
    text = (tmp_path / "summary.md").read_text()
    assert "G-999" not in text
    assert "G-000" in text


def test_summary_marks_an_ungated_partial_score_instead_of_calling_it_failing(tmp_path):
    """0.9 mean support on a metric with no gate is not a real failure; the

    table must say so rather than presenting it next to genuine gate failures.
    """
    verdicts = [Verdict("claim_support", "G-001", 0.9, "mean support 0.9000", label="claim_support")]
    report = GradeReport(
        metrics={"recall_at_5": 1.0, "claim_support_mean": 0.9},
        gate_failures=(),
        verdicts=tuple(verdicts),
        counts={},
        n_items=1,
    )
    write_all(report, _config_with_ungated_metric(), tmp_path)
    text = (tmp_path / "summary.md").read_text()
    assert "G-001" in text
    assert "ungated" in text.lower()


# --- Fix 4: "all green" must not contradict undefined metrics or errors -----


def test_summary_says_all_green_only_when_truly_clean(tmp_path):
    report = GradeReport(
        metrics={"recall_at_5": 1.0},
        gate_failures=(),
        verdicts=(),
        counts={},
        n_items=1,
    )
    write_all(report, _config(), tmp_path)
    text = (tmp_path / "summary.md").read_text()
    assert "all green" in text
    assert "with reservations" not in text


def test_summary_flags_reservations_when_gates_pass_but_errors_occurred(tmp_path):
    report = GradeReport(
        metrics={"recall_at_5": 1.0},
        gate_failures=(),
        verdicts=(),
        counts={},
        n_items=1,
        errors=("G-004",),
    )
    write_all(report, _config(), tmp_path)
    text = (tmp_path / "summary.md").read_text()
    assert "all gates passed, with reservations" in text
    assert "**Gates:** all green" not in text


def test_summary_flags_reservations_when_gates_pass_but_a_metric_is_undefined(tmp_path):
    report = GradeReport(
        metrics={"recall_at_5": 1.0, "abstention_recall": None},
        gate_failures=(),
        verdicts=(),
        counts={},
        n_items=1,
        undefined={"abstention_recall": "no verdict expected 'abstained'"},
    )
    config = Config(
        loader="yaml",
        loader_args={},
        graders={},
        metrics=(
            MetricSpec("recall_at_5", "doc_recall", "mean"),
            MetricSpec("abstention_recall", "route_match", "recall", positive="abstained"),
        ),
        gates=(GateSpec("recall_at_5", floor=0.85),),
    )
    write_all(report, config, tmp_path)
    text = (tmp_path / "summary.md").read_text()
    assert "all gates passed, with reservations" in text


# --- Fix 7: a multi-line detail must not split the markdown table -----------


def test_summary_collapses_whitespace_in_a_detail_cell(tmp_path):
    detail = "Traceback (most recent call last):\n  File \"x.py\", line 1\nValueError: boom"
    verdicts = [Verdict("doc_recall", "G-001", 0.0, detail)]
    write_all(_report(verdicts=verdicts), _config(), tmp_path)
    text = (tmp_path / "summary.md").read_text()
    assert "\n  File" not in text
    assert 'Traceback (most recent call last): File "x.py", line 1 ValueError: boom' in text


# --- Fix 4: extracted per-gate badge payload, shared with the CLI -----------


def test_gate_badge_payload_handles_an_undefined_metric():
    gate = GateSpec("recall_at_5", floor=0.85)
    payload = gate_badge_payload(gate, None)
    assert payload["message"] == "undefined"
    assert payload["color"] == "red"


def test_gate_badge_payload_matches_badge_payload_for_a_defined_metric():
    gate = GateSpec("recall_at_5", floor=0.85)
    assert gate_badge_payload(gate, 0.9) == badge_payload("recall_at_5", 0.9, 0.85)


# --- Fix 1: verdicts show the config label, not just the grader class name --


def test_summary_and_results_distinguish_two_graders_of_the_same_class(tmp_path):
    """Two `zero_tolerance_count` graders under different labels must produce

    distinguishable rows in both summary.md and results.json — not two rows
    that both read 'zero_tolerance_count'.
    """
    verdicts = [
        Verdict("zero_tolerance_count", "G-001", 0.0, "pii=2 (wanted 0)", label="pii_leaks"),
        Verdict("zero_tolerance_count", "G-002", 0.0, "canary=0 (wanted non-zero)", label="canary"),
    ]
    write_all(_report(verdicts=verdicts), _config(), tmp_path)

    summary = (tmp_path / "summary.md").read_text()
    assert "pii_leaks" in summary
    assert "canary" in summary

    results = json.loads((tmp_path / "results.json").read_text())
    shown = {v["grader"] for v in results["verdicts"]}
    assert shown == {"pii_leaks", "canary"}


def test_results_json_falls_back_to_the_grader_name_when_no_label_is_set(tmp_path):
    """A verdict built without going through grade() (no config label) must

    still render with something readable, not a blank cell.
    """
    verdicts = [Verdict("doc_recall", "G-001", 0.0, "missed")]
    from onus.report import write_results

    write_results(_report(verdicts=verdicts), tmp_path)
    results = json.loads((tmp_path / "results.json").read_text())
    assert results["verdicts"][0]["grader"] == "doc_recall"


# --- Fix 9: no encoding="utf-8" anywhere --------------------------------------


def test_write_all_uses_utf8_encoding_for_every_write(tmp_path, monkeypatch):
    write_text_calls = []
    open_calls = []
    real_write_text = Path.write_text
    real_open = Path.open

    def spy_write_text(self, *args, **kwargs):
        write_text_calls.append((args, kwargs))
        return real_write_text(self, *args, **kwargs)

    def spy_open(self, *args, **kwargs):
        open_calls.append((args, kwargs))
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", spy_write_text)
    monkeypatch.setattr(Path, "open", spy_open)

    write_all(_report(), _config(), tmp_path)

    assert write_text_calls, "expected write_text to be used by write_all"
    assert all(kwargs.get("encoding") == "utf-8" for _, kwargs in write_text_calls)

    # append_history opens history.jsonl in "a" mode, positionally or by keyword.
    append_opens = [
        (args, kwargs)
        for args, kwargs in open_calls
        if (args and args[0] == "a") or kwargs.get("mode") == "a"
    ]
    assert append_opens, "expected append_history to open history.jsonl in append mode"
    assert all(kwargs.get("encoding") == "utf-8" for _, kwargs in append_opens)


# --- drop gates: reading a baseline back out of history.jsonl, and showing it -


def _write_history(tmp_path, rows):
    path = tmp_path / "history.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_read_baseline_returns_the_last_recorded_value_per_metric(tmp_path):
    path = _write_history(
        tmp_path,
        [{"metrics": {"recall_at_5": 0.80}}, {"metrics": {"recall_at_5": 0.87}}],
    )
    assert read_baseline(path) == {"recall_at_5": 0.87}


def test_read_baseline_skips_a_null_and_uses_the_earlier_defined_value(tmp_path):
    """A metric can be undefined in the most recent run and defined earlier --
    comparing a drop gate against 'undefined' would be meaningless."""
    path = _write_history(
        tmp_path,
        [{"metrics": {"recall_at_5": 0.80}}, {"metrics": {"recall_at_5": None}}],
    )
    assert read_baseline(path) == {"recall_at_5": 0.80}


def test_read_baseline_reads_every_metric_independently(tmp_path):
    path = _write_history(
        tmp_path,
        [
            {"metrics": {"recall_at_5": 0.80, "route_accuracy": 0.90}},
            {"metrics": {"recall_at_5": 0.87}},
        ],
    )
    assert read_baseline(path) == {"recall_at_5": 0.87, "route_accuracy": 0.90}


def test_read_baseline_tolerates_a_malformed_json_line(tmp_path):
    path = tmp_path / "history.jsonl"
    path.write_text('{"metrics": {"recall_at_5": 0.8}}\nnot json\n', encoding="utf-8")
    with pytest.raises(OnusConfigError, match="not valid JSON"):
        read_baseline(path)


def test_read_baseline_tolerates_a_non_object_line(tmp_path):
    path = tmp_path / "history.jsonl"
    path.write_text('[1, 2, 3]\n', encoding="utf-8")
    with pytest.raises(OnusConfigError, match="not a JSON object"):
        read_baseline(path)


def test_read_baseline_raises_config_error_on_a_missing_file(tmp_path):
    with pytest.raises(OnusConfigError):
        read_baseline(tmp_path / "nope.jsonl")


def test_read_baseline_rejects_a_non_finite_metric_value(tmp_path):
    """`json.loads` parses NaN/Infinity by default, so a tampered or buggy
    history.jsonl could otherwise smuggle in a baseline that makes a drop gate
    unfailable (value < baseline - drop is False for every value when baseline
    is NaN). Found by deliberately trying to make a drop gate pass vacuously.
    """
    path = tmp_path / "history.jsonl"
    path.write_text('{"metrics": {"recall_at_5": NaN}}\n', encoding="utf-8")
    with pytest.raises(OnusConfigError, match="not finite"):
        read_baseline(path)


def test_read_baseline_skips_a_row_with_no_metrics_key(tmp_path):
    """A partial or hand-edited history line should not sink every metric."""
    path = tmp_path / "history.jsonl"
    path.write_text(
        '{"ran_at": "x"}\n{"metrics": {"recall_at_5": 0.8}}\n', encoding="utf-8"
    )
    assert read_baseline(path) == {"recall_at_5": 0.8}


def test_summary_shows_baseline_and_delta_for_a_failing_drop_gate(tmp_path):
    config = Config(
        loader="yaml",
        loader_args={},
        graders={},
        metrics=(MetricSpec("recall_at_5", "doc_recall", "mean"),),
        gates=(GateSpec("recall_at_5", drop=0.05),),
    )
    report = GradeReport(
        metrics={"recall_at_5": 0.75},
        gate_failures=(
            "recall_at_5: 0.750 is 0.150 below the baseline 0.900 (max allowed drop 0.050)",
        ),
        verdicts=(),
        counts={},
        n_items=4,
        baseline={"recall_at_5": 0.90},
    )
    write_all(report, config, tmp_path)
    text = (tmp_path / "summary.md").read_text()
    assert "0.900" in text
    assert "-0.150" in text
    assert "below the baseline" in text
    results = json.loads((tmp_path / "results.json").read_text())
    assert results["baseline"]["recall_at_5"] == 0.90


def test_summary_marks_a_no_baseline_gate_distinctly_from_a_pass(tmp_path):
    config = Config(
        loader="yaml",
        loader_args={},
        graders={},
        metrics=(MetricSpec("recall_at_5", "doc_recall", "mean"),),
        gates=(GateSpec("recall_at_5", drop=0.05),),
    )
    report = GradeReport(
        metrics={"recall_at_5": 0.95},
        gate_failures=(),
        verdicts=(),
        counts={},
        n_items=4,
        no_baseline_gates=("recall_at_5",),
    )
    write_all(report, config, tmp_path)
    text = (tmp_path / "summary.md").read_text()
    assert "no baseline" in text.lower()
    assert "**Gates:** all gates passed, with reservations" in text
    results = json.loads((tmp_path / "results.json").read_text())
    assert results["no_baseline_gates"] == ["recall_at_5"]


def test_gate_badge_payload_for_a_drop_gate_with_no_baseline():
    gate = GateSpec("recall_at_5", drop=0.05)
    payload = gate_badge_payload(gate, 0.9, None)
    assert payload["message"] == "no baseline"
    assert payload["color"] != "red"


def test_gate_badge_payload_for_a_drop_gate_with_a_baseline():
    gate = GateSpec("recall_at_5", drop=0.05)
    failing = gate_badge_payload(gate, 0.75, 0.90)  # allowed floor 0.85
    assert failing["color"] == "red"
    passing = gate_badge_payload(gate, 0.90, 0.90)
    assert passing["color"] == "brightgreen"


def test_write_badges_handles_a_drop_gate_without_crashing(tmp_path):
    config = Config(
        loader="yaml",
        loader_args={},
        graders={},
        metrics=(MetricSpec("recall_at_5", "doc_recall", "mean"),),
        gates=(GateSpec("recall_at_5", drop=0.05),),
    )
    report = GradeReport(
        metrics={"recall_at_5": 0.75},
        gate_failures=(),
        verdicts=(),
        counts={},
        n_items=1,
        baseline={"recall_at_5": 0.90},
    )
    write_all(report, config, tmp_path)
    badge = json.loads((tmp_path / "badges" / "recall_at_5.json").read_text())
    assert badge["color"] == "red"
