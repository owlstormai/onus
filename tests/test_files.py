import pytest

from onus.files import read_text, read_yaml
from onus.types import OnusConfigError


def test_read_text_returns_contents(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("hello")
    assert read_text(path, "thing") == "hello"


def test_read_text_missing_file_is_a_config_error(tmp_path):
    with pytest.raises(OnusConfigError, match="cannot read thing"):
        read_text(tmp_path / "absent.txt", "thing")


def test_read_text_directory_is_a_config_error(tmp_path):
    with pytest.raises(OnusConfigError, match="cannot read thing"):
        read_text(tmp_path, "thing")


def test_read_yaml_parses(tmp_path):
    path = tmp_path / "a.yaml"
    path.write_text("k: 1\n")
    assert read_yaml(path, "thing") == {"k": 1}


def test_read_yaml_malformed_is_a_config_error(tmp_path):
    path = tmp_path / "a.yaml"
    path.write_text("k: [unclosed\n")
    with pytest.raises(OnusConfigError, match="invalid YAML in thing"):
        read_yaml(path, "thing")
