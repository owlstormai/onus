import json

import pytest

from onus.graders.trajectory import TrajectoryBudget
from onus.types import Item, Observation, Unevaluable


def _trace(tmp_path, events, name="t.jsonl"):
    path = tmp_path / name
    path.write_text("\n".join(json.dumps(e) for e in events) + "\n")
    return path


def _obs(path):
    return Observation(item_id="i", data={"trace_path": str(path)})


ITEM = Item(id="i", expect={"check_trajectory": True})


def test_within_budget_passes(tmp_path):
    path = _trace(tmp_path, [{"event": "tool_call"}, {"event": "final"}])
    v = TrajectoryBudget(max_tool_calls=8)(ITEM, _obs(path))
    assert v.score == 1.0


def test_over_tool_call_budget_fails(tmp_path):
    path = _trace(tmp_path, [{"event": "tool_call"}] * 9 + [{"event": "final"}])
    v = TrajectoryBudget(max_tool_calls=8)(ITEM, _obs(path))
    assert v.score == 0.0
    assert "9 tool calls" in v.detail


def test_over_error_budget_fails(tmp_path):
    events = [{"event": "tool_result", "result": {"error": "boom"}}] * 3 + [{"event": "final"}]
    v = TrajectoryBudget(max_error_results=2)(ITEM, _obs(_trace(tmp_path, events)))
    assert v.score == 0.0
    assert "3 errored" in v.detail


def test_missing_final_event_fails(tmp_path):
    path = _trace(tmp_path, [{"event": "tool_call"}])
    v = TrajectoryBudget()(ITEM, _obs(path))
    assert v.score == 0.0
    assert "final" in v.detail


def test_invalid_json_line_fails_with_line_number(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text('{"event": "final"}\nnot json\n')
    v = TrajectoryBudget()(ITEM, _obs(path))
    assert v.score == 0.0
    assert "line 2" in v.detail


def test_nonexistent_trace_file_fails_rather_than_skipping(tmp_path):
    v = TrajectoryBudget()(ITEM, _obs(tmp_path / "absent.jsonl"))
    assert v.score == 0.0
    assert "no trajectory file" in v.detail


def test_skips_items_that_do_not_ask_for_trajectory_checking(tmp_path):
    path = _trace(tmp_path, [{"event": "final"}])
    item = Item(id="i", expect={})
    assert TrajectoryBudget()(item, _obs(path)).skipped is True


def test_unevaluable_when_trace_path_key_absent():
    with pytest.raises(Unevaluable):
        TrajectoryBudget()(ITEM, Observation(item_id="i", data={}))


def test_a_valid_json_non_object_line_fails_rather_than_crashing(tmp_path):
    """`42` is valid JSON. Reaching .get() on it raises AttributeError, which is not
    an OnusError and would escape the command line's handler."""
    path = tmp_path / "t.jsonl"
    path.write_text('{"event": "final"}\n42\n')
    v = TrajectoryBudget()(ITEM, _obs(path))
    assert v.score == 0.0
    assert "not a JSON object, got int" in v.detail


def test_a_json_array_line_also_fails(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text('[1, 2, 3]\n')
    v = TrajectoryBudget()(ITEM, _obs(path))
    assert v.score == 0.0
    assert "not a JSON object, got list" in v.detail


def test_a_directory_trace_path_fails_rather_than_crashing(tmp_path):
    """`path.exists()` is true for a directory, which then raises on read."""
    v = TrajectoryBudget()(ITEM, _obs(tmp_path))
    assert v.score == 0.0
    assert "no trajectory file" in v.detail


def test_the_documented_schema_detects_errors(tmp_path):
    """Pins the fixed schema. A consumer whose trace differs normalises on emit."""
    events = [{"event": "tool_result", "result": {"error": "boom"}}] * 3 + [{"event": "final"}]
    v = TrajectoryBudget(max_error_results=2)(ITEM, _obs(_trace(tmp_path, events)))
    assert v.score == 0.0
    assert "3 errored" in v.detail
