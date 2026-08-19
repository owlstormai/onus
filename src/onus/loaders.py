"""Default golden-set loaders.

These read Onus's own plain shapes. A consumer whose golden set has a different
shape registers a short loader of its own rather than editing the golden set — see
`register_loader`.

Both loaders are generators, so validation errors surface during iteration rather
than at call time. Every caller materializes with `list(...)` before grading starts,
so a bad golden set still fails before any metric is computed — which is the
property that matters. Streaming keeps a 300-item set from being built twice.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator, Mapping

import yaml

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
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, Mapping) or not isinstance(raw.get(root), list):
        raise OnusConfigError(
            f"{path}: expected a mapping with a list under {root!r}"
        )
    seen: set[str] = set()
    for i, entry in enumerate(raw[root]):
        yield _item_from_mapping(entry, f"{path}:{root}[{i}]", seen)


@register_loader("jsonl")
def load_jsonl_items(path: str | Path) -> Iterator[Item]:
    path = Path(path)
    seen: set[str] = set()
    for lineno, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as exc:
            raise OnusConfigError(f"{path}: line {lineno} is not valid JSON: {exc}") from exc
        yield _item_from_mapping(entry, f"{path}: line {lineno}", seen)
