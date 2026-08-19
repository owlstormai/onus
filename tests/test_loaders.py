import pytest

from onus.loaders import load_jsonl_items, load_yaml_items
from onus.types import OnusConfigError


def test_load_yaml_items_reads_root_list(tmp_path):
    path = tmp_path / "items.yaml"
    path.write_text(
        "items:\n"
        "  - id: G-001\n"
        "    tags: [abstention]\n"
        "    expect:\n"
        "      route: abstained\n"
        "  - id: G-002\n"
        "    expect:\n"
        "      doc_ids: [enc-policy]\n"
    )
    items = list(load_yaml_items(path))
    assert [i.id for i in items] == ["G-001", "G-002"]
    assert items[0].tags == ("abstention",)
    assert items[0].expect == {"route": "abstained"}
    assert items[1].tags == ()


def test_load_yaml_items_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "items.yaml"
    path.write_text(
        "items:\n"
        "  - id: G-001\n    expect: {}\n"
        "  - id: G-001\n    expect: {}\n"
    )
    with pytest.raises(OnusConfigError, match="duplicate item id 'G-001'"):
        list(load_yaml_items(path))


def test_load_yaml_items_rejects_missing_id(tmp_path):
    path = tmp_path / "items.yaml"
    path.write_text("items:\n  - expect: {}\n")
    with pytest.raises(OnusConfigError, match="non-empty 'id'"):
        list(load_yaml_items(path))


def test_load_yaml_items_rejects_an_absent_root_key(tmp_path):
    path = tmp_path / "items.yaml"
    path.write_text("questions: []\n")
    with pytest.raises(OnusConfigError, match="expected a list under 'items', got nothing"):
        list(load_yaml_items(path))


def test_load_yaml_items_rejects_a_root_key_that_is_not_a_list(tmp_path):
    path = tmp_path / "items.yaml"
    path.write_text("items: 5\n")
    with pytest.raises(OnusConfigError, match="expected a list under 'items', got int"):
        list(load_yaml_items(path))


def test_load_yaml_items_rejects_a_non_mapping_top_level(tmp_path):
    path = tmp_path / "items.yaml"
    path.write_text("- just a list\n")
    with pytest.raises(OnusConfigError, match="expected a mapping at the top level, got list"):
        list(load_yaml_items(path))


def test_load_yaml_items_rejects_an_empty_file(tmp_path):
    path = tmp_path / "items.yaml"
    path.write_text("")
    with pytest.raises(OnusConfigError, match="expected a mapping at the top level, got NoneType"):
        list(load_yaml_items(path))


def test_load_yaml_items_accepts_custom_root_key(tmp_path):
    path = tmp_path / "items.yaml"
    path.write_text("questions:\n  - id: G-001\n    expect: {}\n")
    items = list(load_yaml_items(path, root="questions"))
    assert [i.id for i in items] == ["G-001"]


def test_load_yaml_items_rejects_non_mapping_expect(tmp_path):
    path = tmp_path / "items.yaml"
    path.write_text("items:\n  - id: G-001\n    expect: [not, a, mapping]\n")
    with pytest.raises(OnusConfigError, match="'expect' must be a mapping") as exc:
        list(load_yaml_items(path))
    assert "items.yaml" in str(exc.value), "the error must name the file, not just the id"
    assert "G-001" in str(exc.value)


def test_load_yaml_items_rejects_non_string_tags(tmp_path):
    path = tmp_path / "items.yaml"
    path.write_text("items:\n  - id: G-001\n    tags: [1, 2]\n    expect: {}\n")
    with pytest.raises(OnusConfigError, match="'tags' must be a list of strings"):
        list(load_yaml_items(path))


def test_load_yaml_items_rejects_a_non_mapping_entry(tmp_path):
    path = tmp_path / "items.yaml"
    path.write_text("items:\n  - just a string\n")
    with pytest.raises(OnusConfigError, match="must be a mapping, got str"):
        list(load_yaml_items(path))


def test_load_jsonl_items(tmp_path):
    path = tmp_path / "items.jsonl"
    path.write_text(
        '{"id": "a", "expect": {"route": "abstained"}}\n'
        "\n"
        '{"id": "b", "tags": ["retrieval"], "expect": {}}\n'
    )
    items = list(load_jsonl_items(path))
    assert [i.id for i in items] == ["a", "b"]
    assert items[1].tags == ("retrieval",)


def test_load_jsonl_items_reports_line_number_on_bad_json(tmp_path):
    path = tmp_path / "items.jsonl"
    path.write_text('{"id": "a", "expect": {}}\nnot json\n')
    with pytest.raises(OnusConfigError, match="line 2"):
        list(load_jsonl_items(path))


def test_load_yaml_items_missing_file_is_a_config_error(tmp_path):
    with pytest.raises(OnusConfigError, match="cannot read golden set"):
        list(load_yaml_items(tmp_path / "absent.yaml"))


def test_load_yaml_items_malformed_yaml_is_a_config_error(tmp_path):
    path = tmp_path / "items.yaml"
    path.write_text("items: [unclosed\n")
    with pytest.raises(OnusConfigError, match="invalid YAML"):
        list(load_yaml_items(path))


def test_load_jsonl_items_missing_file_is_a_config_error(tmp_path):
    with pytest.raises(OnusConfigError, match="cannot read golden set"):
        list(load_jsonl_items(tmp_path / "absent.jsonl"))
