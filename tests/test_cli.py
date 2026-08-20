import json
from pathlib import Path

import pytest

from onus.cli import main

FIXTURES = Path("tests/fixtures")


def _args(tmp_path, *extra):
    return [
        "grade",
        "--config", str(FIXTURES / "onus.yaml"),
        "--trace", str(FIXTURES / "trace.jsonl"),
        "--out", str(tmp_path),
        *extra,
    ]


def test_grade_exits_zero_when_all_gates_pass(tmp_path, capsys):
    assert main(_args(tmp_path)) == 0
    assert "all green" in capsys.readouterr().out


def test_grade_writes_all_artifacts(tmp_path):
    main(_args(tmp_path))
    assert json.loads((tmp_path / "results.json").read_text())["passed"] is True
    assert (tmp_path / "summary.md").exists()
    assert (tmp_path / "badges" / "recall_at_5.json").exists()
    assert (tmp_path / "history.jsonl").exists()


def test_grade_exits_one_on_a_gate_failure(tmp_path):
    bad_trace = tmp_path / "bad.jsonl"
    bad_trace.write_text(
        '{"item_id": "G-001", "retrieved_ids": [], "route": "auto_answered"}\n'
        '{"item_id": "G-002", "retrieved_ids": [], "route": "abstained"}\n'
    )
    code = main([
        "grade",
        "--config", str(FIXTURES / "onus.yaml"),
        "--trace", str(bad_trace),
        "--out", str(tmp_path / "out"),
    ])
    assert code == 1


def test_grade_exits_two_on_a_bad_loader_arg(tmp_path):
    """A typo'd loader_args key is a TypeError from the call, not an OnusError."""
    cfg = tmp_path / "typo.yaml"
    cfg.write_text(
        (FIXTURES / "onus.yaml").read_text().replace(
            "  path: tests/fixtures/items.yaml", "  pathh: tests/fixtures/items.yaml"
        )
    )
    code = main([
        "grade",
        "--config", str(cfg),
        "--trace", str(FIXTURES / "trace.jsonl"),
        "--out", str(tmp_path / "out"),
    ])
    assert code == 2


def test_grade_exits_two_on_a_config_error(tmp_path):
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text("loader: yaml\nloader_args: {}\ngraders: []\nmetrics: {}\ngates: {}\n")
    code = main([
        "grade",
        "--config", str(bad_cfg),
        "--trace", str(FIXTURES / "trace.jsonl"),
        "--out", str(tmp_path / "out"),
    ])
    assert code == 2


def test_grade_exits_two_when_the_trace_omits_a_required_key(tmp_path, capsys):
    thin = tmp_path / "thin.jsonl"
    thin.write_text('{"item_id": "G-001", "route": "auto_answered"}\n{"item_id": "G-002", "route": "abstained"}\n')
    code = main([
        "grade",
        "--config", str(FIXTURES / "onus.yaml"),
        "--trace", str(thin),
        "--out", str(tmp_path / "out"),
    ])
    assert code == 2
    assert "retrieved_ids" in capsys.readouterr().err


def test_no_gates_flag_reports_without_enforcing(tmp_path):
    bad_trace = tmp_path / "bad.jsonl"
    bad_trace.write_text(
        '{"item_id": "G-001", "retrieved_ids": [], "route": "auto_answered"}\n'
        '{"item_id": "G-002", "retrieved_ids": [], "route": "abstained"}\n'
    )
    code = main([
        "grade",
        "--config", str(FIXTURES / "onus.yaml"),
        "--trace", str(bad_trace),
        "--out", str(tmp_path / "out"),
        "--no-gates",
    ])
    assert code == 0


def test_only_and_limit_flags_narrow_the_run(tmp_path):
    main(_args(tmp_path, "--only", "retrieval"))
    results = json.loads((tmp_path / "results.json").read_text())
    assert results["n_items"] == 1


def test_explain_prints_one_item_with_its_reasons(tmp_path, capsys):
    code = main([
        "explain", "G-001",
        "--config", str(FIXTURES / "onus.yaml"),
        "--trace", str(FIXTURES / "trace.jsonl"),
    ])
    out = capsys.readouterr().out
    assert code == 0
    assert "G-001" in out
    assert "doc_recall" in out
    assert "enc-policy" in out


def test_explain_unknown_item_exits_two(tmp_path, capsys):
    code = main([
        "explain", "NOPE",
        "--config", str(FIXTURES / "onus.yaml"),
        "--trace", str(FIXTURES / "trace.jsonl"),
    ])
    assert code == 2
    assert "NOPE" in capsys.readouterr().err


def test_badges_subcommand_rewrites_badges_from_results(tmp_path):
    main(_args(tmp_path))
    (tmp_path / "badges" / "recall_at_5.json").unlink()
    code = main([
        "badges",
        "--config", str(FIXTURES / "onus.yaml"),
        "--results", str(tmp_path / "results.json"),
        "--out", str(tmp_path),
    ])
    assert code == 0
    assert (tmp_path / "badges" / "recall_at_5.json").exists()


def test_run_drives_the_system_then_grades_it(tmp_path):
    trace = tmp_path / "onus-trace.jsonl"
    code = main([
        "run",
        "--config", str(FIXTURES / "onus.yaml"),
        "--answer-fn", "tests.fixtures.fake_system:answer",
        "--trace", str(trace),
        "--out", str(tmp_path),
    ])
    assert code == 0
    assert trace.exists()
    assert json.loads((tmp_path / "results.json").read_text())["metrics"]["recall_at_5"] == 1.0


def test_run_rejects_a_malformed_answer_fn_path(tmp_path):
    code = main([
        "run",
        "--config", str(FIXTURES / "onus.yaml"),
        "--answer-fn", "no_colon_here",
        "--trace", str(tmp_path / "t.jsonl"),
        "--out", str(tmp_path),
    ])
    assert code == 2


def test_run_rejects_an_unimportable_answer_fn(tmp_path, capsys):
    code = main([
        "run",
        "--config", str(FIXTURES / "onus.yaml"),
        "--answer-fn", "tests.fixtures.fake_system:nope",
        "--trace", str(tmp_path / "t.jsonl"),
        "--out", str(tmp_path),
    ])
    assert code == 2
    assert "nope" in capsys.readouterr().err
