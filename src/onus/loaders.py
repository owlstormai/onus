"""Default golden-set loaders.

These read Onus's own plain shapes. A consumer whose golden set has a different
shape registers a short loader of its own rather than editing the golden set — see
`register_loader`.

Both loaders are generators because the shape is simpler, not for memory
efficiency — `read_text` already loads the whole file. The fail-fast property, that
a bad golden set fails before any metric is computed, depends on every caller
materialising with `list(...)`; the loader does not enforce it on its own.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator, Mapping

from onus.files import read_text, read_yaml
from onus.registry import register_loader
from onus.types import Item, OnusConfigError


def _item_from_mapping(raw: Any, where: str, seen: set[str]) -> Item:
    if not isinstance(raw, Mapping):
        raise OnusConfigError(f"{where}: must be a mapping, got {type(raw).__name__}")
    item_id = raw.get("id")
    if not isinstance(item_id, str) or not item_id:
        raise OnusConfigError(f"{where}: needs a non-empty 'id'")
    if item_id in seen:
        raise OnusConfigError(f"{where}: duplicate item id {item_id!r}")
    seen.add(item_id)
    expect = raw.get("expect", {})
    if not isinstance(expect, Mapping):
        raise OnusConfigError(f"{where} (id {item_id!r}): 'expect' must be a mapping")
    tags = raw.get("tags", [])
    if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
        raise OnusConfigError(f"{where} (id {item_id!r}): 'tags' must be a list of strings")
    return Item(id=item_id, expect=dict(expect), tags=tuple(tags))


@register_loader("yaml")
def load_yaml_items(path: str | Path, root: str = "items") -> Iterator[Item]:
    path = Path(path)
    raw = read_yaml(path, "golden set")
    if not isinstance(raw, Mapping):
        raise OnusConfigError(
            f"{path}: expected a mapping at the top level, got {type(raw).__name__}"
        )
    entries = raw.get(root)
    if not isinstance(entries, list):
        found = type(entries).__name__ if root in raw else "nothing"
        raise OnusConfigError(f"{path}: expected a list under {root!r}, got {found}")
    seen: set[str] = set()
    for i, entry in enumerate(entries):
        yield _item_from_mapping(entry, f"{path}: {root}[{i}]", seen)


@register_loader("jsonl")
def load_jsonl_items(path: str | Path) -> Iterator[Item]:
    path = Path(path)
    seen: set[str] = set()
    for lineno, line in enumerate(read_text(path, "golden set").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as exc:
            raise OnusConfigError(f"{path}: line {lineno} is not valid JSON: {exc}") from exc
        yield _item_from_mapping(entry, f"{path}: line {lineno}", seen)
