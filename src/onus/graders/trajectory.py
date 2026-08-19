"""Agent trajectory budgets read from a JSON Lines trace the system wrote.

A correct answer reached by flailing through twenty tool calls is a latent outage.
This grader bounds tool calls and errored results and insists the run finished.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from onus.graders._shared import applies
from onus.registry import register_grader
from onus.types import Item, Observation, Verdict


@register_grader
@dataclass(frozen=True)
class TrajectoryBudget:
    """Tool-call and error budgets, plus a required final event."""

    max_tool_calls: int = 8
    max_error_results: int = 2
    event_key: str = "event"
    tool_call_event: str = "tool_call"
    tool_result_event: str = "tool_result"
    final_event: str = "final"
    applies_when: str = "check_trajectory"

    name: ClassVar[str] = "trajectory_budget"
    reads: ClassVar[tuple[str, ...]] = ("trace_path",)
    deterministic: ClassVar[bool] = True

    def __call__(self, item: Item, obs: Observation) -> Verdict:
        if not applies(item, self.name, self.applies_when):
            return Verdict(self.name, item.id, None, "item does not ask for trajectory checking")
        path = Path(str(obs.require("trace_path", self.name)))
        try:
            raw = path.read_text()
        except OSError as exc:
            # Missing, a directory, or unreadable. A grader judges what the system
            # did, so an unusable trace is a failed verdict rather than a raised
            # error — `path.exists()` alone would let a directory through to a crash.
            return Verdict(self.name, item.id, 0.0, f"no trajectory file at {path}: {exc}")
        events: list[dict[str, Any]] = []
        for lineno, line in enumerate(raw.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                return Verdict(self.name, item.id, 0.0, f"{path}: line {lineno} is not valid JSON")

        tool_calls = [e for e in events if e.get(self.event_key) == self.tool_call_event]
        errors = [
            e
            for e in events
            if e.get(self.event_key) == self.tool_result_event
            and isinstance(e.get("result"), dict)
            and "error" in e["result"]
        ]
        problems: list[str] = []
        if len(tool_calls) > self.max_tool_calls:
            problems.append(
                f"{len(tool_calls)} tool calls exceed budget of {self.max_tool_calls}"
            )
        if len(errors) > self.max_error_results:
            problems.append(
                f"{len(errors)} errored tool results exceed budget of {self.max_error_results}"
            )
        if not any(e.get(self.event_key) == self.final_event for e in events):
            problems.append(f"no {self.final_event!r} event in trace")
        if problems:
            return Verdict(self.name, item.id, 0.0, "; ".join(problems))
        return Verdict(
            self.name,
            item.id,
            1.0,
            f"{len(tool_calls)} tool calls, {len(errors)} errored results",
        )
