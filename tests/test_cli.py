import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import pytest

from onus import registry as onus_registry
from onus.cli import _resolve_answer_fn, _run_badges, main
from onus.types import Item, Observation, OnusConfigError, Verdict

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


def test_explain_short_circuits_on_a_crashed_item(tmp_path, capsys):
    """explain must mirror grade's short-circuit on a recorded `error`.

    Before this fix, explain re-ran every grader against a row holding only
    item_id and error, and the first grader to read a missing observation key
    raised Unevaluable — reporting a phantom "missing key" integration bug and
    exiting 2, on exactly the item most likely to have caused a red build.
    """
    trace = tmp_path / "t.jsonl"
    trace.write_text(
        '{"item_id": "G-001", "error": "TimeoutError: upstream retriever did not respond in 30s"}\n'
    )
    code = main([
        "explain", "G-001",
        "--config", str(FIXTURES / "onus.yaml"),
        "--trace", str(trace),
    ])
    out = capsys.readouterr().out
    assert code == 0
    assert "G-001" in out
    assert "TimeoutError" in out
    assert "no grader ran" in out.lower()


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


# --- Fix 5: --answer-fn must import from the working directory, not just ----
# --- from whatever pytest happened to already put on sys.path ---------------


def test_resolve_answer_fn_imports_from_the_working_directory(tmp_path, monkeypatch):
    """Eval harnesses live in the repo under test (evals/answer.py), not in an

    installed package. In-process, pytest already put its rootdir on sys.path,
    which is exactly why the test suite could not catch this bug before: it
    masked the same failure a real `onus run` hits from a plain shell. This
    test reproduces the real failure by pointing the working directory at a
    tmp_path that was never added to sys.path.
    """
    module_dir = tmp_path / "evals_fix5"
    module_dir.mkdir()
    (module_dir / "__init__.py").write_text("")
    (module_dir / "answer.py").write_text(
        "from onus.drive import AnswerRecord\n"
        "def answer(item):\n    return AnswerRecord(answer_text='ok')\n"
    )
    monkeypatch.chdir(tmp_path)
    assert str(tmp_path) not in sys.path
    original_path = list(sys.path)
    try:
        fn = _resolve_answer_fn("evals_fix5.answer:answer")
        assert callable(fn)
    finally:
        sys.path[:] = original_path
        sys.modules.pop("evals_fix5", None)
        sys.modules.pop("evals_fix5.answer", None)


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


# --- Fix 1: a bare `except Exception` floor in main() -----------------------


@dataclass(frozen=True)
class _ExplodingGrader:
    """A registered grader that raises something other than OnusError.

    `explain` calls a grader directly with no try/except around it (unlike
    `grade`'s loop, which Fix 5 hardens separately), so this is the cleanest
    reproduction of "some unforeseen exception must still exit 2".
    """

    name: ClassVar[str] = "exploding_grader"
    reads: ClassVar[tuple[str, ...]] = ()
    deterministic: ClassVar[bool] = True

    def __call__(self, item: Item, obs: Observation) -> Verdict:
        raise ZeroDivisionError("boom")


@pytest.fixture
def _registered_exploding_grader():
    onus_registry.register_grader(_ExplodingGrader)
    try:
        yield "exploding_grader"
    finally:
        del onus_registry.GRADERS["exploding_grader"]


def test_main_converts_an_unexpected_exception_to_exit_two(tmp_path, _registered_exploding_grader, capsys):
    cfg = tmp_path / "onus.yaml"
    cfg.write_text(
        "loader: yaml\n"
        "loader_args:\n"
        "  path: tests/fixtures/items.yaml\n"
        "graders:\n"
        "  - name: boom\n"
        "    grader: exploding_grader\n"
        "metrics:\n"
        "  boom_metric: {from: boom, aggregate: mean}\n"
    )
    code = main([
        "explain", "G-001",
        "--config", str(cfg),
        "--trace", str(FIXTURES / "trace.jsonl"),
    ])
    assert code == 2
    err = capsys.readouterr().err
    assert "ZeroDivisionError" in err


# --- Fix 4: `onus badges` crashes on any red run with an undefined metric ---


def _badges_args(config, results, out):
    return argparse.Namespace(config=config, results=results, out=out)


def test_run_badges_raises_config_error_when_results_missing_metrics_key(tmp_path):
    bad_results = tmp_path / "results.json"
    bad_results.write_text(json.dumps({"passed": True}))
    with pytest.raises(OnusConfigError, match="metrics"):
        _run_badges(_badges_args(FIXTURES / "onus.yaml", bad_results, tmp_path / "out"))


def test_run_badges_rejects_a_wrong_shaped_results_json(tmp_path):
    bad_results = tmp_path / "results.json"
    bad_results.write_text(json.dumps([1, 2, 3]))
    with pytest.raises(OnusConfigError):
        _run_badges(_badges_args(FIXTURES / "onus.yaml", bad_results, tmp_path / "out"))


def test_run_badges_handles_an_undefined_metric_without_crashing(tmp_path):
    results = tmp_path / "results.json"
    results.write_text(json.dumps({"metrics": {"recall_at_5": None, "abstention_recall": None}}))
    code = _run_badges(_badges_args(FIXTURES / "onus.yaml", results, tmp_path / "out"))
    assert code == 0
    payload = json.loads((tmp_path / "out" / "badges" / "recall_at_5.json").read_text())
    assert payload["message"] == "undefined"
    assert payload["color"] == "red"


def test_badges_command_exits_two_on_missing_metrics_key(tmp_path):
    """End-to-end confirmation through main(), not just the unit-level check above."""
    bad_results = tmp_path / "results.json"
    bad_results.write_text(json.dumps({"passed": True}))
    code = main([
        "badges",
        "--config", str(FIXTURES / "onus.yaml"),
        "--results", str(bad_results),
        "--out", str(tmp_path / "out"),
    ])
    assert code == 2


# --- drop gates: --baseline / --no-baseline end-to-end through main() -------


def _drop_args(tmp_path, trace, *extra):
    return [
        "grade",
        "--config", str(FIXTURES / "onus_drop.yaml"),
        "--trace", str(trace),
        "--out", str(tmp_path),
        *extra,
    ]


def test_grade_exits_two_when_a_drop_gate_has_no_baseline_flag_at_all(tmp_path, capsys):
    """Case 1, through load_config and the real command line: a config with a
    `drop` gate but no --baseline/--no-baseline is a configuration error, not a
    vacuous pass."""
    code = main(_drop_args(tmp_path, FIXTURES / "trace.jsonl"))
    assert code == 2
    err = capsys.readouterr().err
    assert "recall_at_5" in err
    assert "--baseline" in err


def test_grade_passes_a_drop_gate_against_a_recorded_baseline(tmp_path):
    code = main(_drop_args(
        tmp_path, FIXTURES / "trace.jsonl", "--baseline", str(FIXTURES / "history.jsonl"),
    ))
    assert code == 0
    results = json.loads((tmp_path / "results.json").read_text())
    assert results["baseline"]["recall_at_5"] == 0.95


def test_grade_fails_a_drop_gate_when_the_metric_regressed(tmp_path):
    bad_trace = tmp_path / "bad.jsonl"
    bad_trace.write_text(
        '{"item_id": "G-001", "retrieved_ids": [], "route": "auto_answered"}\n'
        '{"item_id": "G-002", "retrieved_ids": [], "route": "abstained"}\n'
    )
    code = main(_drop_args(
        tmp_path, bad_trace, "--baseline", str(FIXTURES / "history.jsonl"),
    ))
    assert code == 1
    text = (tmp_path / "summary.md").read_text()
    assert "below the baseline" in text


def test_grade_no_baseline_flag_reports_no_baseline_and_still_passes(tmp_path):
    code = main(_drop_args(tmp_path, FIXTURES / "trace.jsonl", "--no-baseline"))
    assert code == 0
    text = (tmp_path / "summary.md").read_text()
    assert "no baseline" in text.lower()
    assert "with reservations" in text


def test_grade_baseline_flag_on_a_missing_file_exits_two(tmp_path):
    code = main(_drop_args(
        tmp_path, FIXTURES / "trace.jsonl", "--baseline", str(tmp_path / "nope.jsonl"),
    ))
    assert code == 2


def test_baseline_and_no_baseline_are_mutually_exclusive(tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        main(_drop_args(
            tmp_path, FIXTURES / "trace.jsonl",
            "--baseline", str(FIXTURES / "history.jsonl"), "--no-baseline",
        ))
    assert excinfo.value.code == 2


def test_run_command_accepts_the_baseline_flag_too(tmp_path):
    trace = tmp_path / "onus-trace.jsonl"
    code = main([
        "run",
        "--config", str(FIXTURES / "onus_drop.yaml"),
        "--answer-fn", "tests.fixtures.fake_system:answer",
        "--trace", str(trace),
        "--out", str(tmp_path),
        "--baseline", str(FIXTURES / "history.jsonl"),
    ])
    assert code == 0
