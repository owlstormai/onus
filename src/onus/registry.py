"""Name-keyed registries for graders, loaders, and tokenizers.

Anything domain-shaped belongs in the consumer repository, registered by name and
referenced from onus.yaml. Onus wires names; it does not absorb every consumer's
edge cases.
"""

from __future__ import annotations

import dataclasses
import inspect
import typing
from typing import Any, Callable, Iterable, Mapping

from onus.types import Grader, Item, OnusConfigError

GRADERS: dict[str, type] = {}
LOADERS: dict[str, Callable[..., Iterable[Item]]] = {}
TOKENIZERS: dict[str, Callable[[str], set[str]]] = {}


def register_grader(cls: type) -> type:
    """Class decorator. Keys on the class's `name` attribute."""
    name = getattr(cls, "name", None)
    if not isinstance(name, str) or not name:
        raise OnusConfigError(f"grader {cls!r} must define a non-empty str `name`")
    if name in GRADERS:
        raise OnusConfigError(f"grader {name!r} is already registered")
    if not isinstance(getattr(cls, "deterministic", None), bool):
        raise OnusConfigError(f"grader {name!r} must declare `deterministic: bool`")
    GRADERS[name] = cls
    return cls


def register_loader(name: str) -> Callable[[Callable[..., Iterable[Item]]], Callable[..., Iterable[Item]]]:
    def wrap(fn: Callable[..., Iterable[Item]]) -> Callable[..., Iterable[Item]]:
        if name in LOADERS:
            raise OnusConfigError(f"loader {name!r} is already registered")
        LOADERS[name] = fn
        return fn

    return wrap


def register_tokenizer(name: str) -> Callable[[Callable[[str], set[str]]], Callable[[str], set[str]]]:
    def wrap(fn: Callable[[str], set[str]]) -> Callable[[str], set[str]]:
        if name in TOKENIZERS:
            raise OnusConfigError(f"tokenizer {name!r} is already registered")
        TOKENIZERS[name] = fn
        return fn

    return wrap


def get_loader(name: str) -> Callable[..., Iterable[Item]]:
    if name not in LOADERS:
        raise OnusConfigError(f"unknown loader {name!r}; registered: {sorted(LOADERS)}")
    return LOADERS[name]


def get_tokenizer(name: str) -> Callable[[str], set[str]]:
    if name not in TOKENIZERS:
        raise OnusConfigError(f"unknown tokenizer {name!r}; registered: {sorted(TOKENIZERS)}")
    return TOKENIZERS[name]


def _describe(expected: Any) -> str:
    origin = typing.get_origin(expected)
    if origin in (tuple, list):
        return "a list of strings"
    return getattr(expected, "__name__", str(expected))


def _matches(value: Any, expected: Any) -> bool:
    """Whether a config value satisfies a declared field annotation.

    Deliberately narrow: it covers the shapes the shipped graders declare, and the
    mistakes a hand-written YAML file actually makes. A bare string where a sequence
    is declared is the important one — a str is iterable, so it would be consumed
    per character rather than rejected.
    """
    origin = typing.get_origin(expected)
    if origin in (tuple, list):
        return isinstance(value, (list, tuple)) and all(isinstance(v, str) for v in value)
    if expected is int:
        # bool is a subclass of int; `k: true` must not silently mean k=1.
        return isinstance(value, int) and not isinstance(value, bool)
    if expected is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected is bool:
        return isinstance(value, bool)
    if expected is str:
        return isinstance(value, str)
    return True  # unions, Optionals and anything else are left to the grader


def build_grader(spec: Mapping[str, Any]) -> Grader:
    """Instantiate a grader from an onus.yaml entry.

    `spec` carries `grader` (the registered name) plus that grader's parameters.
    Unknown parameters are a configuration error, not a silent no-op — a typo in a
    threshold parameter must not quietly grade with the default.
    """
    name = spec.get("grader")
    if not isinstance(name, str) or not name:
        raise OnusConfigError(f"grader spec needs a 'grader' name: {dict(spec)!r}")
    if name not in GRADERS:
        raise OnusConfigError(f"unknown grader {name!r}; registered: {sorted(GRADERS)}")
    cls = GRADERS[name]
    params = {k: v for k, v in spec.items() if k not in ("grader", "name")}
    # `fields()` includes init=False fields, which __init__ then rejects. Filtering
    # here keeps a bad config an OnusConfigError rather than a bare TypeError that
    # escapes the command line's error handling.
    accepted = (
        {f.name for f in dataclasses.fields(cls) if f.init}
        if dataclasses.is_dataclass(cls)
        else set(inspect.signature(cls).parameters)
    )
    unknown = sorted(set(params) - accepted)
    if unknown:
        raise OnusConfigError(
            f"grader {name!r} does not accept parameter(s) {unknown}; accepts {sorted(accepted)}"
        )
    if dataclasses.is_dataclass(cls):
        hints = typing.get_type_hints(cls)
        for key, value in params.items():
            expected = hints.get(key)
            if expected is None:
                continue
            if not _matches(value, expected):
                raise OnusConfigError(
                    f"grader {name!r}: parameter {key!r} must be {_describe(expected)}, "
                    f"got {type(value).__name__} {value!r}"
                )
    # Check for omitted required parameters rather than catching TypeError from the
    # call. Catching would also wrap __post_init__, so a genuine TypeError from a
    # grader's own validation would be mislabelled as the user's config being wrong.
    if dataclasses.is_dataclass(cls):
        required = {
            f.name
            for f in dataclasses.fields(cls)
            if f.init
            and f.default is dataclasses.MISSING
            and f.default_factory is dataclasses.MISSING
        }
    else:
        required = {
            p.name
            for p in inspect.signature(cls).parameters.values()
            if p.default is inspect.Parameter.empty
        }
    omitted = sorted(required - set(params))
    if omitted:
        raise OnusConfigError(
            f"grader {name!r} is missing required parameter(s) {omitted}"
        )
    return cls(**params)
