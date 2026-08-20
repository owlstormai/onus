"""Command line. Exit codes are part of the contract:

    0  every gate passed
    1  a gate failed — a quality regression
    2  a configuration or evaluability error — the harness could not judge

CI must be able to tell "your change made it worse" apart from "the harness is
misconfigured", so those never share an exit code.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Mapping

import onus.graders  # noqa: F401  - registers shipped graders and the tokenizer
import onus.loaders  # noqa: F401  - registers shipped loaders
from onus.config import Config, load_config
from onus.drive import AnswerFn, drive
from onus.files import ensure_dir, read_text
from onus.grade import GradeReport, grade, load_trace
from onus.registry import get_loader
from onus.report import gate_badge_payload, read_baseline, write_all
from onus.types import Item, OnusConfigError, OnusError

EXIT_OK, EXIT_GATE_FAILED, EXIT_BROKEN = 0, 1, 2


def _load_items(config: Config) -> list[Item]:
    loader = get_loader(config.loader)
    try:
        return list(loader(**config.loader_args))
    except TypeError as exc:
        # A typo'd key in `loader_args` — `pathh` for `path` — is a TypeError from
        # the call itself, which `except OnusError` would not catch. Note this
        # cannot mask a TypeError raised *inside* a loader, because both shipped
        # loaders raise OnusConfigError for every malformed-input case.
        raise OnusConfigError(
            f"loader {config.loader!r} rejected loader_args "
            f"{sorted(config.loader_args)}: {exc}"
        ) from exc


def _resolve_answer_fn(path: str) -> AnswerFn:
    """Import a `module:callable` path, the shape gunicorn and pytest plugins use."""
    if ":" not in path:
        raise OnusConfigError(
            f"--answer-fn {path!r} must be 'module:callable', e.g. 'medsec.evals:answer'"
        )
    # Eval harnesses live in the repo under test (e.g. `evals/answer.py`), not in
    # an installed package, so plain `import_module` fails from a fresh
    # interpreter with no PYTHONPATH set. Put the working directory on sys.path
    # first, the same fix pytest's rootdir insertion and gunicorn's
    # chdir-then-import already rely on for the identical problem.
    cwd = str(Path.cwd())
    if cwd not in sys.path:
        sys.path.insert(0, cwd)
    module_name, _, attr = path.partition(":")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise OnusConfigError(f"--answer-fn {path!r}: cannot import {module_name!r}: {exc}") from exc
    fn = getattr(module, attr, None)
    if not callable(fn):
        raise OnusConfigError(f"--answer-fn {path!r}: {module_name!r} has no callable {attr!r}")
    return fn


def _add_baseline_flags(p: argparse.ArgumentParser) -> None:
    """`--baseline` and `--no-baseline`, mutually exclusive, shared by `grade`
    and `run` — both are the entry points that call `grade()`, which is where a
    `drop` gate with neither supplied raises (case 1 in grade.grade)."""
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--baseline", type=Path, default=None,
        help="history.jsonl to read drop-gate baselines from",
    )
    group.add_argument(
        "--no-baseline", action="store_true",
        help="acknowledge there is no baseline yet; every drop gate reports 'no baseline'",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="onus", description="The burden of proof is on the answer.")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", type=Path, default=Path("onus.yaml"))
        p.add_argument("--trace", type=Path, default=Path("onus-trace.jsonl"))

    g = sub.add_parser("grade", help="grade a trace against the golden set and enforce gates")
    add_common(g)
    g.add_argument("--out", type=Path, default=Path("onus-out"))
    g.add_argument("--only", type=str, default=None, help="comma-separated item tags")
    g.add_argument("--limit", type=int, default=None, help="max items (smoke runs)")
    g.add_argument("--no-gates", action="store_true", help="report without enforcing; always exit 0")
    _add_baseline_flags(g)

    r = sub.add_parser("run", help="drive the system to produce a trace, then grade it")
    add_common(r)
    r.add_argument("--answer-fn", required=True, help="module:callable taking an Item")
    r.add_argument("--out", type=Path, default=Path("onus-out"))
    r.add_argument("--only", type=str, default=None, help="comma-separated item tags")
    r.add_argument("--limit", type=int, default=None, help="max items (smoke runs)")
    r.add_argument("--no-gates", action="store_true", help="report without enforcing; always exit 0")
    _add_baseline_flags(r)

    e = sub.add_parser("explain", help="print one item's verdicts and the values behind them")
    add_common(e)
    e.add_argument("item_id")

    b = sub.add_parser("badges", help="rewrite badges from an existing results.json")
    b.add_argument("--config", type=Path, default=Path("onus.yaml"))
    b.add_argument("--results", type=Path, default=Path("onus-out/results.json"))
    b.add_argument("--out", type=Path, default=Path("onus-out"))

    return parser


def _resolve_baseline(args: argparse.Namespace) -> Mapping[str, float] | None:
    """The `baseline` argument `grade()` expects, from `--baseline`/`--no-baseline`.

    `None` (neither flag given) reaches `grade()` as "no baseline was passed" —
    case 1, an OnusConfigError if any gate needs it. `--no-baseline` becomes an
    explicit empty mapping — case 3, collapsing into "no baseline recorded" for
    every drop gate without requiring a file. `--baseline PATH` reads
    `history.jsonl` back with `read_baseline`, which itself raises
    OnusConfigError for a missing or malformed file.
    """
    if args.no_baseline:
        return {}
    if args.baseline is not None:
        return read_baseline(args.baseline)
    return None


def _run_grade(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    items = _load_items(config)
    observations = load_trace(args.trace)
    only = tuple(args.only.split(",")) if args.only else None
    baseline = _resolve_baseline(args)
    report: GradeReport = grade(
        config, items, observations, only=only, limit=args.limit, baseline=baseline
    )
    write_all(report, config, args.out)
    print((Path(args.out) / "summary.md").read_text())
    if args.no_gates:
        return EXIT_OK
    return EXIT_GATE_FAILED if report.gate_failures else EXIT_OK


def _run_run(args: argparse.Namespace) -> int:
    """Drive, then grade. The only command that imports the system under test."""
    config = load_config(args.config)
    answer_fn = _resolve_answer_fn(args.answer_fn)
    items = _load_items(config)
    only = tuple(args.only.split(",")) if args.only else None
    selected = [i for i in items if not only or set(i.tags) & set(only)]
    if args.limit is not None:
        selected = selected[: args.limit]
    written = drive(selected, answer_fn, args.trace)
    print(f"onus: wrote {written} trace lines to {args.trace}")
    return _run_grade(args)


def _run_explain(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    items = {i.id: i for i in _load_items(config)}
    if args.item_id not in items:
        print(f"onus: no item {args.item_id!r} in the golden set", file=sys.stderr)
        return EXIT_BROKEN
    observations = load_trace(args.trace)
    obs = observations.get(args.item_id)
    if obs is None:
        print(f"onus: no trace line for item {args.item_id!r}", file=sys.stderr)
        return EXIT_BROKEN
    item = items[args.item_id]
    print(f"item {item.id}  tags={list(item.tags)}")
    print(f"  expect: {json.dumps(dict(item.expect), sort_keys=True)}")
    recorded_error = obs.data.get("error")
    if recorded_error:
        # Mirror grade's short-circuit (see grade.grade): a crashed pipeline's
        # trace line holds only item_id and error, none of the keys any grader
        # reads. Running graders against it anyway raises Unevaluable on the
        # first missing key and reports a phantom integration bug — on exactly
        # the item most likely to have caused the red build. Explaining a crash
        # is not judging one, so report it and stop.
        print(f"  error: {recorded_error}")
        print("  no grader ran: the trace recorded a system error for this item")
        return EXIT_OK
    for label, grader in config.graders.items():
        verdict = grader(item, obs)
        score = "skip" if verdict.score is None else f"{verdict.score:.3f}"
        print(f"  {label:<24} {verdict.status:<5} {score:>6}  {verdict.detail}")
    return EXIT_OK


def _run_badges(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    raw = read_text(args.results, "results.json")
    try:
        results = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise OnusConfigError(f"{args.results}: not valid JSON: {exc}") from exc
    if not isinstance(results, dict) or not isinstance(results.get("metrics"), dict):
        # A wrong-shaped results.json — not an object, or with no 'metrics' object —
        # must not reach dict indexing and raise KeyError/TypeError past the command
        # line's OnusError handling.
        raise OnusConfigError(f"{args.results}: missing or malformed 'metrics' object")
    metrics = results["metrics"]
    badge_dir = ensure_dir(Path(args.out) / "badges", "badge directory")
    for gate in config.gates:
        # Reuse write_badges' undefined-metric branch via gate_badge_payload rather
        # than reimplementing it — that reimplementation is exactly what dropped the
        # None case here in the first place.
        payload = gate_badge_payload(gate, metrics.get(gate.metric))
        (badge_dir / f"{gate.metric}.json").write_text(json.dumps(payload) + "\n")
    print(f"onus: wrote {len(config.gates)} badges to {badge_dir}")
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    handlers = {
        "grade": _run_grade,
        "run": _run_run,
        "explain": _run_explain,
        "badges": _run_badges,
    }
    try:
        return handlers[args.command](args)
    except OnusError as exc:
        # One base covers configuration errors, unevaluable items, and empty
        # metrics. A tuple here would go stale the first time a fourth is added.
        print(f"onus: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_BROKEN
    except Exception as exc:  # noqa: BLE001 - a floor under the exit-code contract
        # Every known failure mode raises OnusError and is handled above. This exists
        # so an unforeseen one still exits 2 rather than 1: Python's default for an
        # unhandled exception is 1, which collides with "a gate failed" and would have
        # continuous integration report a config typo as a quality regression.
        print(f"onus: unexpected {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_BROKEN


if __name__ == "__main__":
    raise SystemExit(main())
