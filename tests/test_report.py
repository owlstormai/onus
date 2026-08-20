import json
from pathlib import Path

from onus.config import Config, GateSpec, MetricSpec
from onus.grade import GradeReport
from onus.report import (
    MAX_SUMMARY_FAILURES,
    append_history,
    badge_payload,
    gate_badge_payload,
    write_all,
)
from onus.types import Verdict


def _config():
    return Config(
        loader="yaml",
        loader_args={},
        graders={},
        metrics=(MetricSpec("recall_at_5", "doc_recall", "mean"),),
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


# --- Fix 4: extracted per-gate badge payload, shared with the CLI -----------


def test_gate_badge_payload_handles_an_undefined_metric():
    gate = GateSpec("recall_at_5", floor=0.85)
    payload = gate_badge_payload(gate, None)
    assert payload["message"] == "undefined"
    assert payload["color"] == "red"


def test_gate_badge_payload_matches_badge_payload_for_a_defined_metric():
    gate = GateSpec("recall_at_5", floor=0.85)
    assert gate_badge_payload(gate, 0.9) == badge_payload("recall_at_5", 0.9, 0.85)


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
