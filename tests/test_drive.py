import json

from onus.drive import AnswerRecord, drive
from onus.types import Item


def test_drive_writes_one_trace_line_per_item(tmp_path):
    items = [Item(id="a", expect={}), Item(id="b", expect={})]

    def answer(item: Item) -> AnswerRecord:
        return AnswerRecord(answer_text=f"answer for {item.id}", retrieved_ids=["x"])

    path = tmp_path / "onus-trace.jsonl"
    n = drive(items, answer, path)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert n == 2
    assert [r["item_id"] for r in rows] == ["a", "b"]
    assert rows[0]["answer_text"] == "answer for a"
    assert rows[0]["retrieved_ids"] == ["x"]


def test_drive_omits_unset_fields_rather_than_writing_nulls(tmp_path):
    def answer(item: Item) -> AnswerRecord:
        return AnswerRecord(answer_text="x")

    path = tmp_path / "t.jsonl"
    drive([Item(id="a", expect={})], answer, path)
    row = json.loads(path.read_text().strip())
    assert row == {"item_id": "a", "answer_text": "x"}


def test_drive_records_an_exception_as_an_error_field(tmp_path):
    def answer(item: Item) -> AnswerRecord:
        raise TimeoutError("upstream timed out")

    path = tmp_path / "t.jsonl"
    drive([Item(id="a", expect={})], answer, path)
    row = json.loads(path.read_text().strip())
    assert row["item_id"] == "a"
    assert "TimeoutError" in row["error"]
    assert "upstream timed out" in row["error"]


def test_drive_continues_past_a_failing_item(tmp_path):
    def answer(item: Item) -> AnswerRecord:
        if item.id == "a":
            raise ValueError("boom")
        return AnswerRecord(answer_text="fine")

    path = tmp_path / "t.jsonl"
    n = drive([Item(id="a", expect={}), Item(id="b", expect={})], answer, path)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert n == 2
    assert "error" in rows[0]
    assert rows[1]["answer_text"] == "fine"


def test_drive_overwrites_a_previous_trace(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text('{"item_id": "stale"}\n')

    def answer(item: Item) -> AnswerRecord:
        return AnswerRecord(answer_text="fresh")

    drive([Item(id="a", expect={})], answer, path)
    assert "stale" not in path.read_text()
