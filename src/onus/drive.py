"""Optional Python driver: run a callable over the items and write the trace.

Nothing in onus.grade or onus.report imports this module. It exists so a Python
consumer need not hand-roll the loop; a consumer in any other language writes
onus-trace.jsonl itself and never touches this file.

The callable receives an Item, not a question string — a VitalPoint item is an
account and has no question text.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from onus.files import ensure_dir
from onus.types import Item, OnusConfigError


@dataclass(frozen=True)
class AnswerRecord:
    """What a system recorded for one item. Unset fields are omitted from the trace."""

    answer_text: str | None = None
    retrieved_ids: Sequence[str] | None = None
    citations: Sequence[Mapping[str, Any]] | None = None
    route: str | None = None
    labels: Mapping[str, Any] | None = None
    trace_path: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    def to_row(self, item_id: str) -> dict[str, Any]:
        row: dict[str, Any] = {"item_id": item_id}
        for key in ("answer_text", "retrieved_ids", "citations", "route", "labels", "trace_path"):
            value = getattr(self, key)
            if value is not None:
                row[key] = list(value) if key == "retrieved_ids" else value
        row.update(self.extra)
        return row


AnswerFn = Callable[[Item], AnswerRecord]


def drive(items: Iterable[Item], answer_fn: AnswerFn, trace_path: str | Path) -> int:
    """Write one trace line per item. Returns the number of lines written.

    An exception from `answer_fn` is recorded as that item's `error` and the run
    continues: one broken item must not cost the whole report.
    """
    path = Path(trace_path)
    ensure_dir(path.parent, "trace directory")
    written = 0
    try:
        handle = path.open("w")
    except OSError as exc:
        raise OnusConfigError(f"{path}: cannot write trace file: {exc}") from exc
    with handle as fh:
        for item in items:
            try:
                row = answer_fn(item).to_row(item.id)
            except Exception as exc:  # noqa: BLE001 - a system failure is data, not a crash
                row = {"item_id": item.id, "error": f"{type(exc).__name__}: {exc}"}
            fh.write(json.dumps(row) + "\n")
            written += 1
    return written
