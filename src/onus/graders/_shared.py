"""Shared input handling for graders that read lists of document ids.

Validating the shape in one place matters more than it looks. YAML makes
`doc_ids: policy-42` an easy slip, and because strings are iterable that would
otherwise grade per character — reporting a perfect retrieval as
"0/9 expected docs; missing ['p','o','l','i','c','y','-','4','2']" instead of
raising. Silently miscomputing is the one thing this library must never do.
"""

from __future__ import annotations

from onus.types import Item, Observation, OnusConfigError, Unevaluable


def expected_ids(item: Item, key: str, dedupe: bool = True) -> list[str]:
    """Ids the item expects, coerced to str and deduplicated. Empty means no expectation.

    Ids are coerced because a golden set is YAML and a trace is JSON, so the same
    document can arrive as `7` from one and `"7"` from the other. Deduplication
    preserves order via `dict.fromkeys`, so the caller's "missing [...]" message is
    stable across runs rather than depending on set iteration order.
    """
    raw = item.expect.get(key)
    if raw is None:
        return []
    # A str is iterable, so this check is what stops per-character grading.
    if not isinstance(raw, (list, tuple)):
        raise OnusConfigError(
            f"item {item.id!r}: expect[{key!r}] must be a list of ids, "
            f"got {type(raw).__name__} {raw!r}"
        )
    ids = [str(d) for d in raw]
    return list(dict.fromkeys(ids)) if dedupe else ids


def observed_ids(obs: Observation, grader: str, key: str) -> list[str]:
    """Ids the trace recorded, coerced to str. Raises if absent or not a list."""
    raw = obs.require(key, grader)
    if not isinstance(raw, (list, tuple)):
        raise Unevaluable(
            obs.item_id, grader, key,
            message=(
                f"item {obs.item_id!r}: grader {grader!r}: {key!r} must be a list "
                f"of ids, got {type(raw).__name__} {raw!r}"
            ),
        )
    return [str(d) for d in raw]


def applies(item: Item, grader: str, key: str) -> bool:
    """Whether an opt-in grader applies to this item, per a boolean flag.

    Distinct from `expect_key`, which names where an expected *value* lives. This
    names a switch: its value is never compared against anything, it only decides
    whether the grader runs at all. Non-booleans are rejected rather than coerced,
    because `grounded: 0.8` and `verify_excerpts: "no"` are both truthy and would
    silently turn a grader on — the second one while looking like it turned it off.
    """
    raw = item.expect.get(key)
    if raw is None:
        return False
    if not isinstance(raw, bool):
        raise OnusConfigError(
            f"item {item.id!r}: expect[{key!r}] switches {grader!r} on or off and must "
            f"be true or false, got {type(raw).__name__} {raw!r}"
        )
    return raw
