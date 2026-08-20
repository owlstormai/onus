"""Report artifacts: results.json, a CI summary, shields.io badges, and history.

Badge colours are computed from the same thresholds the gates use, so a badge can
never disagree with the build it accompanies.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from onus.config import Config, GateSpec
from onus.files import ensure_dir
from onus.grade import GradeReport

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


def gate_badge_payload(gate: GateSpec, value: float | None) -> dict:
    """The badge payload for one gate, honouring an undefined (None) metric.

    Shared by `write_badges` (fed a live GradeReport, where undefined metrics are
    already `None`) and the `onus badges` CLI command (fed a persisted
    results.json), so the undefined-metric branch is implemented exactly once
    rather than reimplemented and forgotten in one of the two call sites.
    """
    if value is None:
        return {
            "schemaVersion": 1,
            "label": f"onus: {gate.metric}",
            "message": "undefined",
            "color": "red",
        }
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
    lines = ["# Onus results", "", "| Metric | Value | Gate |", "|---|---|---|"]
    for spec in config.metrics:
        value = report.metrics[spec.name]
        gate = gates.get(spec.name)
        if gate is None:
            gate_text = "reported only"
        elif gate.zero_tolerance:
            gate_text = "must be 0"
        else:
            gate_text = f"floor {gate.floor:.3f}"
        # An undefined metric renders as a word, not a number. Formatting None with
        # `:.3f` would raise, and printing 0.000 would be a lie about what happened.
        shown = "undefined" if value is None else f"{value:.3f}"
        lines.append(f"| {spec.name} | {shown} | {gate_text} |")

    # "All green" must not sit next to a caveat. A run with undefined metrics or
    # system errors did not fail any gate, but it did not run clean either — a
    # reader who only reads the headline must not come away believing it did.
    has_reservations = bool(report.undefined) or bool(report.errors)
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
        payload = gate_badge_payload(gate, report.metrics[gate.metric])
        path = badge_dir / f"{gate.metric}.json"
        path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
        written.append(path)
    return written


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
