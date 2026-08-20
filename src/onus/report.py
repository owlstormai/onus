"""Report artifacts: results.json, a CI summary, shields.io badges, and history.

Badge colours are computed from the same thresholds the gates use, so a badge can
never disagree with the build it accompanies.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

from onus.config import Config, GateSpec
from onus.files import ensure_dir, read_text
from onus.grade import GradeReport
from onus.types import OnusConfigError

MAX_SUMMARY_FAILURES = 25
_ORANGE_BAND = 0.05


def _display_grader(verdict) -> str:
    """The config label a verdict's row should be identified by.

    Two graders of the same class configured under different labels — two
    `zero_tolerance_count` gates, or two `retrieval_recall_at_k` at different k —
    would otherwise both show `verdict.grader` (the class name) and be
    indistinguishable in a report. Falls back to the class name for a verdict
    built without going through `grade()`, which never got a label attached.
    """
    return verdict.label or verdict.grader


def badge_payload(
    name: str, value: float, threshold: float | None, zero_tolerance: bool = False
) -> dict:
    if zero_tolerance:
        return {
            "schemaVersion": 1,
            "label": f"onus: {name}",
            "message": f"{value:g}",
            "color": "brightgreen" if value == 0.0 else "red",
        }
    assert threshold is not None, "a non-zero-tolerance badge needs a threshold"
    if value >= threshold:
        color = "brightgreen"
    elif value >= threshold - _ORANGE_BAND:
        color = "orange"
    else:
        color = "red"
    return {
        "schemaVersion": 1,
        "label": f"onus: {name}",
        "message": f"{round(value * 100)}%",
        "color": color,
    }


def gate_badge_payload(gate: GateSpec, value: float | None, baseline: float | None = None) -> dict:
    """The badge payload for one gate, honouring an undefined (None) metric.

    Shared by `write_badges` (fed a live GradeReport, where undefined metrics are
    already `None`) and the `onus badges` CLI command (fed a persisted
    results.json), so the undefined-metric branch is implemented exactly once
    rather than reimplemented and forgotten in one of the two call sites.

    `baseline` is only consulted for a `drop` gate — the recorded value it was
    compared against, or `None` when there was none to compare against (case 2/3
    in grade.grade: a genuine first run, or an explicit --no-baseline). That
    state gets its own message rather than colouring the badge red, because it
    is not a failure.
    """
    if value is None:
        return {
            "schemaVersion": 1,
            "label": f"onus: {gate.metric}",
            "message": "undefined",
            "color": "red",
        }
    if gate.drop is not None:
        if baseline is None:
            return {
                "schemaVersion": 1,
                "label": f"onus: {gate.metric}",
                "message": "no baseline",
                "color": "grey",
            }
        return badge_payload(gate.metric, value, baseline - gate.drop, zero_tolerance=False)
    return badge_payload(gate.metric, value, gate.floor, zero_tolerance=gate.zero_tolerance)


def write_results(report: GradeReport, out_dir: Path) -> Path:
    ensure_dir(out_dir, "output directory")
    path = out_dir / "results.json"
    path.write_text(
        json.dumps(
            {
                "passed": report.passed,
                "n_items": report.n_items,
                "metrics": dict(report.metrics),
                "undefined": dict(report.undefined),
                "baseline": dict(report.baseline),
                "no_baseline_gates": list(report.no_baseline_gates),
                "gate_failures": list(report.gate_failures),
                "counts": {k: dict(v) for k, v in report.counts.items()},
                "system_errors": list(report.errors),
                "verdicts": [
                    {
                        "grader": _display_grader(v),
                        "item_id": v.item_id,
                        "status": v.status,
                        "score": v.score,
                        "value": v.value,
                        "detail": v.detail,
                        "labels": dict(v.labels),
                    }
                    for v in report.verdicts
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def _detail_cell(detail: str) -> str:
    """Flatten a verdict detail so it always renders as exactly one table row.

    A trace's `error` can hold a multi-line traceback. An unescaped `|` splits
    the row into extra bogus columns; an unescaped newline splits it into extra
    bogus rows entirely — collapsing all whitespace to single spaces fixes both.
    """
    return " ".join(detail.split()).replace("|", "\\|")


def _failing_rows(report: GradeReport, config: Config) -> list[tuple[str, str, str]]:
    """One (grader, item, detail) row per crashed item or real quality failure.

    A crashed item is collapsed to a single row — grade() records the same
    "system error" verdict once per configured grader, and a red run with a few
    crashed items and a dozen graders otherwise floods the table with rows that
    all say the same thing. A verdict on a metric nobody gates is marked as such
    rather than presented as an indistinguishable failure: `claim_support_mean`
    reading 0.9 is fine to report, not a reason the build is red.

    Gated rows (crashed items and real gate-relevant failures) are returned
    ahead of ungated ones, so truncating the table for length drops the rows
    that explain the least first.
    """
    gated_labels = config.gated_grader_labels
    errored_items = set(report.errors)
    seen_errored: set[str] = set()
    gated_rows: list[tuple[str, str, str]] = []
    ungated_rows: list[tuple[str, str, str]] = []
    for v in report.verdicts:
        if v.item_id in errored_items:
            if v.item_id in seen_errored:
                continue
            seen_errored.add(v.item_id)
            detail = v.detail if "(no grader ran)" in v.detail else f"{v.detail} (no grader ran)"
            gated_rows.append(("—", v.item_id, detail))
            continue
        if v.status != "fail":
            continue
        display = _display_grader(v)
        if display in gated_labels:
            gated_rows.append((display, v.item_id, v.detail))
        else:
            ungated_rows.append((display, v.item_id, f"{v.detail} (ungated — reported only)"))
    return gated_rows + ungated_rows


def write_summary(report: GradeReport, config: Config, out_dir: Path) -> Path:
    ensure_dir(out_dir, "output directory")
    gates = {g.metric: g for g in config.gates}
    # A `Baseline` column, not a bare `Δ` one: `Δ` alone cannot distinguish "no
    # baseline recorded" from a coincidental delta near zero, and the whole point
    # of case 2/3 is that "no baseline" must never look like an ordinary result.
    # Showing the baseline value keeps the delta legible in context too.
    lines = ["# Onus results", "", "| Metric | Value | Gate | Baseline |", "|---|---|---|---|"]
    for spec in config.metrics:
        value = report.metrics[spec.name]
        gate = gates.get(spec.name)
        if gate is None:
            gate_text = "reported only"
        elif gate.zero_tolerance:
            gate_text = "must be 0"
        elif gate.floor is not None:
            gate_text = f"floor {gate.floor:.3f}"
        else:
            gate_text = f"max drop {gate.drop:.3f}"
        # An undefined metric renders as a word, not a number. Formatting None with
        # `:.3f` would raise, and printing 0.000 would be a lie about what happened.
        shown = "undefined" if value is None else f"{value:.3f}"
        if gate is None or gate.drop is None:
            baseline_cell = "—"
        elif spec.name in report.no_baseline_gates:
            baseline_cell = "no baseline"
        else:
            base_value = report.baseline[spec.name]
            if value is None:
                baseline_cell = f"{base_value:.3f}"
            else:
                baseline_cell = f"{base_value:.3f} (Δ {value - base_value:+.3f})"
        lines.append(f"| {spec.name} | {shown} | {gate_text} | {baseline_cell} |")

    # "All green" must not sit next to a caveat. A run with undefined metrics,
    # system errors, or a drop gate that could not compare against anything did
    # not fail any gate, but it did not run clean either — a reader who only
    # reads the headline must not come away believing it did.
    has_reservations = bool(report.undefined) or bool(report.errors) or bool(report.no_baseline_gates)
    if not report.passed:
        gate_line = "FAILED"
    elif has_reservations:
        gate_line = "all gates passed, with reservations"
    else:
        gate_line = "all green"
    lines += ["", "**Gates:** " + gate_line, ""]
    if report.gate_failures:
        lines += [f"- {f}" for f in report.gate_failures] + [""]
    if report.undefined:
        lines += ["**Undefined metrics:**"] + [
            f"- {name}: {reason}" for name, reason in sorted(report.undefined.items())
        ] + [""]
    if report.no_baseline_gates:
        lines += ["**No baseline recorded (drop gate cannot fail):**"] + [
            f"- {name}" for name in sorted(report.no_baseline_gates)
        ] + [""]
    if report.errors:
        lines += [f"**System errors on {len(report.errors)} item(s):** "
                  + ", ".join(report.errors[:10]), ""]

    failing = _failing_rows(report, config)
    if failing:
        shown = failing[:MAX_SUMMARY_FAILURES]
        lines += [f"## Failing items ({len(failing)})", "", "| Grader | Item | Detail |", "|---|---|---|"]
        lines += [f"| {grader} | {item_id} | {_detail_cell(detail)} |" for grader, item_id, detail in shown]
        if len(failing) > len(shown):
            lines.append(f"| … | _{len(failing) - len(shown)} more in results.json_ | |")
        lines.append("")

    path = out_dir / "summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_badges(report: GradeReport, config: Config, out_dir: Path) -> list[Path]:
    badge_dir = ensure_dir(out_dir / "badges", "badge directory")
    written: list[Path] = []
    for gate in config.gates:
        baseline_value = report.baseline.get(gate.metric) if gate.drop is not None else None
        payload = gate_badge_payload(gate, report.metrics[gate.metric], baseline_value)
        path = badge_dir / f"{gate.metric}.json"
        path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
        written.append(path)
    return written


def read_baseline(path: str | Path) -> dict[str, float]:
    """Read `history.jsonl` and return, per metric, the value from the last row
    that recorded a defined (non-null) value for it.

    Not simply the last line: a metric can be undefined in the most recent run
    (an empty denominator, a crashed item) and defined in an earlier one, and
    comparing a `drop` gate against "undefined" is meaningless. Rows are read
    oldest-first (the order `append_history` writes them in), so a later row's
    value for a metric always overwrites an earlier one, leaving the last
    *recorded* value per metric behind.

    Tolerates a partial file — a row with no `metrics` key, or a metric holding
    `null` — by skipping just that piece, since a hand-edited or older-format
    history line is not a reason to refuse every metric it might still answer
    for. A genuinely malformed line (invalid JSON, wrong shape) raises
    `OnusConfigError` rather than an unguarded crash, the same contract every
    other file `onus` reads carries.
    """
    path = Path(path)
    text = read_text(path, "baseline history")
    out: dict[str, float] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise OnusConfigError(f"{path}: line {lineno} is not valid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise OnusConfigError(
                f"{path}: line {lineno} is not a JSON object, got {type(row).__name__}"
            )
        metrics = row.get("metrics")
        if metrics is None:
            continue
        if not isinstance(metrics, dict):
            raise OnusConfigError(
                f"{path}: line {lineno}'s 'metrics' is not an object, got "
                f"{type(metrics).__name__}"
            )
        for name, value in metrics.items():
            if value is None:
                continue
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise OnusConfigError(
                    f"{path}: line {lineno} metric {name!r} is {value!r}, not a number"
                )
            value = float(value)
            if not math.isfinite(value):
                # `json.loads` parses the literals NaN/Infinity/-Infinity by default
                # (a non-standard extension), so a tampered or buggy writer can put
                # one in history.jsonl without this line ever raising on its own. A
                # NaN baseline makes `value < baseline - drop` False for every
                # value, so the drop gate it feeds could never fail — the same
                # vacuous-pass shape config.py guards against for `drop` itself.
                raise OnusConfigError(
                    f"{path}: line {lineno} metric {name!r} is {value!r}, not finite"
                )
            out[name] = value
    return out


def append_history(report: GradeReport, out_dir: Path, ran_at: str | None = None) -> Path:
    ensure_dir(out_dir, "output directory")
    path = out_dir / "history.jsonl"
    row = {
        "ran_at": ran_at or datetime.now(UTC).isoformat(timespec="seconds"),
        "passed": report.passed,
        "n_items": report.n_items,
        "metrics": dict(report.metrics),
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
    return path


def write_all(report: GradeReport, config: Config, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    write_results(report, out_dir)
    write_summary(report, config, out_dir)
    write_badges(report, config, out_dir)
    append_history(report, out_dir)
