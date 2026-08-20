from pathlib import Path

import pytest

from onus.files import ensure_dir, read_text, read_yaml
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


def test_ensure_dir_creates_nested_directories(tmp_path):
    created = ensure_dir(tmp_path / "a" / "b", "out dir")
    assert created.is_dir()


def test_ensure_dir_is_idempotent(tmp_path):
    ensure_dir(tmp_path / "a", "out dir")
    assert ensure_dir(tmp_path / "a", "out dir").is_dir()


def test_ensure_dir_on_an_existing_file_is_a_config_error(tmp_path):
    clash = tmp_path / "a"
    clash.write_text("i am a file")
    with pytest.raises(OnusConfigError, match="cannot create out dir"):
        ensure_dir(clash, "out dir")


# --- Fix 9: no encoding="utf-8" anywhere --------------------------------------


def test_read_text_passes_utf8_encoding_explicitly(tmp_path, monkeypatch):
    """`UnsetLANG`/`LC_ALL=C` CI containers change Path.read_text()'s default
    encoding. Pin it explicitly rather than trusting the environment."""
    seen_kwargs = {}
    real_read_text = Path.read_text

    def spy(self, *args, **kwargs):
        seen_kwargs.update(kwargs)
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", spy)
    path = tmp_path / "a.txt"
    path.write_text("hello", encoding="utf-8")
    read_text(path, "thing")
    assert seen_kwargs.get("encoding") == "utf-8"


def test_read_text_converts_a_unicode_decode_error_to_a_config_error(tmp_path):
    """A non-ASCII trace under an encoding that can't decode it raises
    UnicodeDecodeError, a ValueError -- not an OSError -- so the existing `except
    OSError` handler misses it and it escapes as an uncaught exception."""
    path = tmp_path / "a.txt"
    path.write_bytes(b"\xff\xfe not valid utf-8")
    with pytest.raises(OnusConfigError, match="cannot read thing"):
        read_text(path, "thing")
