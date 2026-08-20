"""File reading that respects the OnusError contract.

Every path Onus reads comes from a config file or a command line flag, so a missing
file, a directory where a file was expected, or malformed syntax are all ordinary
user errors — not bugs. They must surface as OnusConfigError so the command line
exits cleanly with a readable message instead of a traceback.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from onus.types import OnusConfigError


def read_text(path: str | Path, what: str) -> str:
    """Read a file, or raise OnusConfigError naming what was being read."""
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise OnusConfigError(f"{path}: cannot read {what}: {exc}") from exc
    except UnicodeDecodeError as exc:
        # A non-ASCII trace under LC_ALL=C or an unset LANG raises this — a
        # ValueError, not an OSError, so the handler above misses it and it would
        # otherwise escape as an uncaught exception.
        raise OnusConfigError(f"{path}: cannot read {what}: {exc}") from exc


def read_yaml(path: str | Path, what: str) -> Any:
    """Parse a YAML file, or raise OnusConfigError. Returns whatever YAML yields."""
    text = read_text(path, what)
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise OnusConfigError(f"{path}: invalid YAML in {what}: {exc}") from exc


def ensure_dir(path: str | Path, what: str) -> Path:
    """Create a directory if needed, or raise OnusConfigError. Returns the path."""
    path = Path(path)
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise OnusConfigError(f"{path}: cannot create {what}: {exc}") from exc
    return path
