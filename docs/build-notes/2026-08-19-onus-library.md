# Onus Library Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the `onus` Python library and command-line tool that grades a retrieval-augmented generation (RAG) system against a golden set from a trace file and fails a build when quality regresses.

**Architecture:** Three layers that never cycle. `onus.core` is pure grading — it reads a golden set and an `onus-trace.jsonl` and never imports the system under test. `onus.report` turns a graded run into `results.json`, a CI summary, shields.io badges, and an appended history line. `onus.drive` is an optional Python convenience that runs a callable over the items and writes the trace. Graders, loaders, and tokenizers all live in name-keyed registries, so anything domain-shaped stays in the consumer repository.

**Tech Stack:** Python 3.12, `uv`, `pytest`, `pyyaml` as the only runtime dependency, `hatchling` build backend, MIT licence.

**Spec:** `docs/superpowers/specs/2026-08-19-onus-design.md`

**Scope:** The library, its shipped graders, its command line, and its test suite. The GitHub Action and the medsec / VitalPoint / ZKicks retrofits are separate follow-on plans.

---

## Three refinements to the spec, decided while planning

These deviate from the spec's §4.4 sketch. They are improvements, not drift, and later tasks depend on them.

1. **`Verdict.status` becomes a derived property, not a stored field.** Storing both `status` and `score` lets them disagree. `score` is the single source of truth: `None` means skipped, otherwise a float in `[0.0, 1.0]`, and `status` is computed (`skip` / `pass` at 1.0 / `fail` below it). The spec's three-status vocabulary survives in reports.
2. **`Verdict` gains `labels` and `value`.** Precision and recall need each item's predicted and expected class, which a bare score cannot carry — that goes in `labels`. Zero-tolerance gates need a raw un-normalized number (a leak count), which does not fit in `[0.0, 1.0]` — that goes in `value`.
3. **The `count` aggregation is named `sum`.** "Count" reads as "number of items"; the operation is actually a sum of raw `value` fields.

Also: the spec quotes ZKicks' existing seam as `AnswerFn = Callable[[str], AnswerRecord]`. Onus's driver takes an `Item`, not a question string, because a VitalPoint item is an account and has no question text.

---

## File Structure

**Created by this plan:**

| path | responsibility |
|---|---|
| `pyproject.toml` | package metadata, dependencies, pytest configuration |
| `README.md` | what Onus is, the three invariants, quickstart |
| `LICENSE` | MIT |
| `src/onus/__init__.py` | public exports |
| `src/onus/types.py` | `Item`, `Observation`, `Verdict`, `Unevaluable`, `OnusConfigError`, `EmptyMetric` |
| `src/onus/registry.py` | grader / loader / tokenizer registries and `build_grader` |
| `src/onus/loaders.py` | default YAML and JSONL golden-set loaders |
| `src/onus/tokenize.py` | default `simple` tokenizer |
| `src/onus/graders/retrieval.py` | `retrieval_recall_at_k`, `retrieval_mrr` |
| `src/onus/graders/routing.py` | `expect_route`, `expect_label` |
| `src/onus/graders/citation.py` | `citation_subset`, `excerpt_verbatim`, `claim_support_mean`, `lexical_containment` |
| `src/onus/graders/abstention.py` | `abstention_declines` |
| `srcys/onus/graders/trajectory.py` | `trajectory_budget` |
| `src/onus/graders/counts.py` | `zero_tolerance_count` |
| `src/onus/graders/__init__.py` | imports every grader module so registration happens on `import onus` |
| `src/onus/metrics.py` | `mean`, `rate`, `precision`, `recall`, `sum` aggregations |
| `src/onus/config.py` | `onus.yaml` parsing and the three invariant checks |
| `src/onus/grade.py` | orchestration: trace loading, grading, aggregation, gating |
| `src/onus/report.py` | `results.json`, `summary.md`, badges, `history.jsonl` |
| `src/onus/drive.py` | optional Python driver |
| `src/onus/cli.py` | `grade` / `run` / `badges` / `explain` subcommands and exit codes |
| `tests/…` | one test module per source module, plus `tests/fixtures/` |

**Dependency direction:** `cli` → `report` → `grade` → `config` → `metrics` → `registry` → `types`. `graders/*` depend only on `types` and `registry`. `drive` depends on `types` only. Nothing depends on `drive`.

---

## Task 1: Project scaffold

**Files:**
- Create: `pyproject.toml`, `LICENSE`, `README.md` (stub), `src/onus/__init__.py`, `tests/test_package.py`

- [ ] **Step 1: Write the failing test**

`tests/test_package.py`:

```python
def test_package_exposes_version():
    import onus

    assert isinstance(onus.__version__, str)
    assert onus.__version__
```

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/test_package.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'onus'`

- [ ] **Step 3: Write `pyproject.toml`**

```toml
[project]
name = "onus"
version = "0.1.0"
description = "The burden of proof is on the answer: a RAG eval and citation-faithfulness harness with CI regression gates."
readme = "README.md"
requires-python = ">=3.12"
license = { text = "MIT" }
dependencies = ["pyyaml>=6.0"]

[project.scripts]
onus = "onus.cli:main"

[dependency-groups]
dev = ["pytest>=8.0"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/onus"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q"
```

- [ ] **Step 4: Write `src/onus/__init__.py`**

```python
"""Onus — the burden of proof is on the answer."""

__version__ = "0.1.0"
```

- [ ] **Step 5: Write `LICENSE`**

```
MIT License

Copyright (c) 2026 Owlstorm AI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

- [ ] **Step 6: Write a `README.md` stub**

`pyproject.toml` points `readme` at this file, so the package cannot build without
it. Task 18 replaces it with the real thing.

```markdown
# Onus

**The burden of proof is on the answer.**

A retrieval-augmented generation eval harness with continuous-integration
regression gates. Under construction.
```

- [ ] **Step 7: Run the test to verify it passes**

Run: `uv run pytest tests/test_package.py -v`
Expected: PASS

- [ ] **Step 8: Commit**

```bash
git add pyproject.toml LICENSE README.md src/onus/__init__.py tests/test_package.py
git commit -m "feat: project scaffold"
```

---

## Task 2: Core types

**Files:**
- Create: `src/onus/types.py`
- Test: `tests/test_types.py`

> **Amended after code review.** The shipped module differs from the code blocks
> below in three accepted ways: (a) a shared `OnusError` base that the three error
> types inherit from, so the command line catches one name rather than a tuple that
> can go stale; (b) `Unevaluable`'s `item_id` / `grader` / `missing` are `str | None`
> plus a `malformed_trace(message)` named constructor, replacing the `"<trace>"`
> string sentinels; (c) an expanded `status` docstring stating that partial credit
> reads as `"fail"` per item and that gating must use `score`. Four regression tests
> were added covering the `OnusError` base, the `Protocol` / `ClassVar` interaction
> that every later grader relies on, `Verdict`'s frozen-ness, and the `labels`
> default factory. Read `src/onus/types.py` for the authoritative version.

- [ ] **Step 1: Write the failing tests**

`tests/test_types.py`:

```python
import pytest

from onus.types import EmptyMetric, Item, Observation, OnusConfigError, Unevaluable, Verdict


def test_item_defaults_to_no_tags():
    item = Item(id="G-001", expect={"route": "abstained"})
    assert item.tags == ()


def test_observation_require_returns_present_value():
    obs = Observation(item_id="G-001", data={"retrieved_ids": ["a", "b"]})
    assert obs.require("retrieved_ids", "some_grader") == ["a", "b"]


def test_observation_require_raises_unevaluable_when_key_absent():
    obs = Observation(item_id="G-001", data={})
    with pytest.raises(Unevaluable) as exc:
        obs.require("retrieved_ids", "retrieval_recall_at_k")
    assert exc.value.item_id == "G-001"
    assert exc.value.grader == "retrieval_recall_at_k"
    assert exc.value.missing == "retrieved_ids"
    assert "retrieved_ids" in str(exc.value)


def test_observation_require_treats_none_as_absent():
    obs = Observation(item_id="G-001", data={"retrieved_ids": None})
    with pytest.raises(Unevaluable):
        obs.require("retrieved_ids", "retrieval_recall_at_k")


def test_observation_require_accepts_empty_list_as_present():
    obs = Observation(item_id="G-001", data={"retrieved_ids": []})
    assert obs.require("retrieved_ids", "retrieval_recall_at_k") == []


def test_verdict_status_is_derived_from_score():
    assert Verdict("g", "i", 1.0, "ok").status == "pass"
    assert Verdict("g", "i", 0.4, "partial").status == "fail"
    assert Verdict("g", "i", 0.0, "no").status == "fail"
    assert Verdict("g", "i", None, "n/a").status == "skip"


def test_verdict_skipped_flag():
    assert Verdict("g", "i", None, "n/a").skipped is True
    assert Verdict("g", "i", 0.0, "no").skipped is False


def test_verdict_rejects_score_outside_unit_interval():
    with pytest.raises(ValueError):
        Verdict("g", "i", 1.5, "bad")
    with pytest.raises(ValueError):
        Verdict("g", "i", -0.1, "bad")


def test_unevaluable_message_can_be_overridden():
    exc = Unevaluable("<trace>", "load_trace", "item_id", message="t.jsonl: line 2 has no 'item_id'")
    assert str(exc) == "t.jsonl: line 2 has no 'item_id'"
    assert exc.item_id == "<trace>"


def test_errors_are_distinct_exception_types():
    assert not issubclass(Unevaluable, OnusConfigError)
    assert not issubclass(EmptyMetric, OnusConfigError)
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run pytest tests/test_types.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'onus.types'`

- [ ] **Step 3: Write `src/onus/types.py`**

```python
"""Core value types. Nothing in this module does I/O."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Protocol, runtime_checkable

Status = Literal["pass", "fail", "skip"]


class OnusConfigError(Exception):
    """The configuration is invalid. Raised at load time; exits 2."""


class Unevaluable(Exception):
    """An item expects something the trace did not record. An integration bug; exits 2.

    `message` overrides the composed sentence, for structural trace problems where
    "needs observation key" would read as nonsense.
    """

    def __init__(self, item_id: str, grader: str, missing: str, message: str | None = None) -> None:
        super().__init__(
            message
            or (
                f"item {item_id!r}: grader {grader!r} needs observation key {missing!r}, "
                "which the trace did not record"
            )
        )
        self.item_id = item_id
        self.grader = grader
        self.missing = missing


class EmptyMetric(Exception):
    """A metric had nothing to aggregate. An empty denominator is never a score; exits 2."""

    def __init__(self, metric: str, reason: str) -> None:
        super().__init__(f"metric {metric!r} has an empty denominator: {reason}")
        self.metric = metric
        self.reason = reason


@dataclass(frozen=True)
class Item:
    """One row of the golden set. Generic on purpose: a question or an account."""

    id: str
    expect: Mapping[str, Any]
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class Observation:
    """What the system under test recorded for one item, from the trace file."""

    item_id: str
    data: Mapping[str, Any]

    def require(self, key: str, grader: str) -> Any:
        """Fetch an observation key or raise Unevaluable.

        An empty list is present; a missing key or an explicit null is not. That
        distinction is what separates a system that retrieved nothing (a real,
        gradeable result) from a trace that forgot to record retrieval at all.
        """
        if key not in self.data or self.data[key] is None:
            raise Unevaluable(self.item_id, grader, key)
        return self.data[key]


@dataclass(frozen=True)
class Verdict:
    """One grader's judgement of one item.

    `score` is the single source of truth: None means the grader did not apply to
    this item, otherwise a float in [0.0, 1.0]. `status` is derived so the two can
    never disagree.
    """

    grader: str
    item_id: str
    score: float | None
    detail: str
    labels: Mapping[str, str] = field(default_factory=dict)
    value: float | None = None

    def __post_init__(self) -> None:
        if self.score is not None and not 0.0 <= self.score <= 1.0:
            raise ValueError(
                f"verdict score must be in [0.0, 1.0] or None, got {self.score!r}"
            )

    @property
    def skipped(self) -> bool:
        return self.score is None

    @property
    def status(self) -> Status:
        if self.score is None:
            return "skip"
        return "pass" if self.score >= 1.0 else "fail"


@runtime_checkable
class Grader(Protocol):
    """A callable that judges one item. Instances carry their parameters."""

    name: str
    reads: tuple[str, ...]
    deterministic: bool

    def __call__(self, item: Item, obs: Observation) -> Verdict: ...
```

- [ ] **Step 4: Run to verify it passes**

Run: `uv run pytest tests/test_types.py -v`
Expected: PASS, 10 tests

- [ ] **Step 5: Commit**

```bash
git add src/onus/types.py tests/test_types.py
git commit -m "feat: core types with score as single source of truth"
```

---

## Task 3: Registries

**Files:**
- Create: `src/onus/registry.py`
- Test: `tests/test_registry.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_registry.py`:

```python
from dataclasses import dataclass, field
from typing import ClassVar

import pytest

from onus import registry
from onus.registry import (
    GRADERS,
    build_grader,
    get_loader,
    get_tokenizer,
    register_grader,
    register_loader,
    register_tokenizer,
)
from onus.types import Item, Observation, OnusConfigError, Verdict


@pytest.fixture(autouse=True)
def _isolate_registries():
    """Registration mutates module-level dicts. Restore them between tests.

    The contents are swapped in place rather than the dict objects rebound,
    because this module imported `GRADERS` by name — rebinding the module
    attribute would leave the imported alias pointing at the original dict.
    """
    live = (registry.GRADERS, registry.LOADERS, registry.TOKENIZERS)
    saved = [dict(d) for d in live]
    yield
    for d, snapshot in zip(live, saved):
        d.clear()
        d.update(snapshot)


@dataclass(frozen=True)
class _Dummy:
    k: int = 3
    name: ClassVar[str] = "dummy_grader"
    reads: ClassVar[tuple[str, ...]] = ("answer_text",)
    deterministic: ClassVar[bool] = True

    def __call__(self, item: Item, obs: Observation) -> Verdict:
        return Verdict(self.name, item.id, 1.0, f"k={self.k}")


def test_register_grader_keys_on_class_name():
    assert register_grader(_Dummy) is _Dummy, "decorator must return the class"
    assert GRADERS["dummy_grader"] is _Dummy


def test_register_grader_rejects_duplicate_name():
    register_grader(_Dummy)
    with pytest.raises(OnusConfigError, match="already registered"):
        register_grader(_Dummy)


def test_register_grader_rejects_a_class_with_no_name():
    class Nameless:
        deterministic = True

    with pytest.raises(OnusConfigError, match="non-empty str `name`"):
        register_grader(Nameless)


def test_register_grader_rejects_a_class_with_no_determinism_declaration():
    class Undeclared:
        name = "undeclared"

    with pytest.raises(OnusConfigError, match="must declare `deterministic: bool`"):
        register_grader(Undeclared)


def test_build_grader_instantiates_with_params():
    register_grader(_Dummy)
    grader = build_grader({"grader": "dummy_grader", "k": 7})
    assert grader.k == 7
    assert grader.name == "dummy_grader"


def test_build_grader_uses_defaults_when_no_params_given():
    register_grader(_Dummy)
    assert build_grader({"grader": "dummy_grader"}).k == 3


def test_build_grader_ignores_the_label_key():
    """`name` in a spec is the consumer's label for this instance, not a parameter."""
    register_grader(_Dummy)
    assert build_grader({"grader": "dummy_grader", "name": "my_recall"}).k == 3


def test_build_grader_unknown_name_raises_config_error():
    with pytest.raises(OnusConfigError, match="unknown grader 'nope'"):
        build_grader({"grader": "nope"})


def test_build_grader_missing_grader_key_raises_config_error():
    with pytest.raises(OnusConfigError, match="needs a 'grader' name"):
        build_grader({"k": 7})


def test_build_grader_unknown_param_raises_config_error():
    """A typo in a threshold must fail loudly, never grade silently with the default."""
    register_grader(_Dummy)
    with pytest.raises(OnusConfigError, match="does not accept"):
        build_grader({"grader": "dummy_grader", "kk": 7})


def test_build_grader_rejects_an_init_false_field():
    """`fields()` lists init=False fields but `__init__` refuses them.

    Without filtering, such a name escapes the guard and surfaces as a bare
    TypeError, which the command line's OnusError handler would not catch.
    """

    @dataclass(frozen=True)
    class WithCache:
        k: int = 3
        cache: tuple[str, ...] = field(default=(), init=False)
        name: ClassVar[str] = "with_cache"
        reads: ClassVar[tuple[str, ...]] = ()
        deterministic: ClassVar[bool] = True

        def __call__(self, item: Item, obs: Observation) -> Verdict:
            return Verdict(self.name, item.id, 1.0, "ok")

    register_grader(WithCache)
    with pytest.raises(OnusConfigError, match="does not accept"):
        build_grader({"grader": "with_cache", "cache": ("x",)})


def test_build_grader_supports_a_non_dataclass_grader():
    """`register_grader` does not require dataclass-ness, so this branch is live."""

    class Plain:
        name = "plain_grader"
        reads = ("answer_text",)
        deterministic = True

        def __init__(self, threshold: float = 0.5) -> None:
            self.threshold = threshold

        def __call__(self, item: Item, obs: Observation) -> Verdict:
            return Verdict(self.name, item.id, 1.0, "ok")

    register_grader(Plain)
    assert build_grader({"grader": "plain_grader", "threshold": 0.9}).threshold == 0.9
    with pytest.raises(OnusConfigError, match="does not accept"):
        build_grader({"grader": "plain_grader", "nope": 1})


def test_register_and_get_loader():
    @register_loader("loader_under_test")
    def _load(path):
        return [Item(id="x", expect={})]

    assert get_loader("loader_under_test") is _load


def test_register_loader_rejects_duplicate_name():
    @register_loader("loader_under_test")
    def _load(path):
        return []

    with pytest.raises(OnusConfigError, match="already registered"):
        register_loader("loader_under_test")(_load)


def test_get_loader_unknown_raises_config_error():
    with pytest.raises(OnusConfigError, match="unknown loader"):
        get_loader("nope")


def test_register_and_get_tokenizer():
    @register_tokenizer("tokenizer_under_test")
    def _tok(text):
        return set(text.split())

    assert get_tokenizer("tokenizer_under_test")("a b") == {"a", "b"}


def test_register_tokenizer_rejects_duplicate_name():
    @register_tokenizer("tokenizer_under_test")
    def _tok(text):
        return set()

    with pytest.raises(OnusConfigError, match="already registered"):
        register_tokenizer("tokenizer_under_test")(_tok)


def test_get_tokenizer_unknown_raises_config_error():
    with pytest.raises(OnusConfigError, match="unknown tokenizer"):
        get_tokenizer("nope")


def test_registries_are_isolated_between_tests():
    """Proves the autouse fixture works: the previous tests' entries are gone."""
    assert "loader_under_test" not in registry.LOADERS
    assert "tokenizer_under_test" not in registry.TOKENIZERS
    assert "dummy_grader" not in registry.GRADERS
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run pytest tests/test_registry.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'onus.registry'`

- [ ] **Step 3: Write `src/onus/registry.py`**

```python
"""Name-keyed registries for graders, loaders, and tokenizers.

Anything domain-shaped belongs in the consumer repository, registered by name and
referenced from onus.yaml. Onus wires names; it does not absorb every consumer's
edge cases.
"""

from __future__ import annotations

import dataclasses
import inspect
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
    return cls(**params)
```

- [ ] **Step 4: Run to verify it passes**

Run: `uv run pytest tests/test_registry.py -v`
Expected: PASS, 19 tests

- [ ] **Step 5: Commit**

```bash
git add src/onus/registry.py tests/test_registry.py
git commit -m "feat: grader, loader, and tokenizer registries"
```

---

## Task 4: Default loaders

**Files:**
- Create: `src/onus/loaders.py`, `src/onus/files.py`
- Test: `tests/test_loaders.py`, `tests/test_files.py`

> **Amended after code review.** The review found that `path.read_text()` and
> `yaml.safe_load` let `FileNotFoundError`, `IsADirectoryError`, and `yaml.YAMLError`
> propagate raw, past the command line's `except OnusError` — so a mistyped path or one
> unclosed bracket in a golden set produced a traceback instead of a clean exit 2. The
> fix is a shared `src/onus/files.py` with `read_text(path, what)` and
> `read_yaml(path, what)`, because five later call sites read user-supplied paths the
> same way (`config.py`, `load_trace`, the `badges` command, the trajectory grader, and
> the driver — all now route through it; Task 15 adds `ensure_dir` for writes). Also
> corrected: the module docstring claimed laziness "avoids building a 300-item list
> twice", which is false since `read_text` loads the whole file regardless; the two
> loaders emitted inconsistent `where` spacing; and the root-mismatch check collapsed
> four distinct failures into one message. Read `src/onus/loaders.py` and
> `src/onus/files.py` for the authoritative version.

- [ ] **Step 1: Write the failing tests**

`tests/test_loaders.py`:

```python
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


def test_load_yaml_items_rejects_wrong_root(tmp_path):
    path = tmp_path / "items.yaml"
    path.write_text("questions: []\n")
    with pytest.raises(OnusConfigError, match="'items'"):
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
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run pytest tests/test_loaders.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'onus.loaders'`

- [ ] **Step 3: Write `src/onus/loaders.py`**

```python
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
```

- [ ] **Step 4: Run to verify it passes**

Run: `uv run pytest tests/test_loaders.py -v`
Expected: PASS, 13 tests (plus 5 in `tests/test_files.py`)

- [ ] **Step 5: Commit**

```bash
git add src/onus/loaders.py tests/test_loaders.py
git commit -m "feat: default yaml and jsonl golden-set loaders"
```

---

## Task 5: Retrieval graders

**Files:**
- Create: `src/onus/graders/__init__.py`, `src/onus/graders/retrieval.py`, `src/onus/graders/_shared.py`
- Test: `tests/test_graders_retrieval.py`, `tests/test_graders_shared.py`, `tests/test_loaders.py`

> **Amended after code review.** Three gaps, all fixed. (a) Neither grader checked
> that `doc_ids` or `retrieved_ids` was a list, and because strings are iterable
> `doc_ids: policy-42` — a missing pair of brackets in YAML — graded *per character*,
> reporting a perfect retrieval as `0/9 expected docs in top-5; missing ['p','o','l',
> 'i','c','y','-','4','2']`. Input handling now lives in `src/onus/graders/_shared.py`
> (`expected_ids`, `observed_ids`), shared with `citation_subset`, which reads the same
> expectation key. A bad expectation is an `OnusConfigError` (the golden set is wrong);
> a bad trace value is `Unevaluable.malformed_trace` (the system recorded something
> unusable). (b) `_EXPECT_KEY` was a module constant that `build_grader` could never
> override, unlike every other grader's `expect_key` field — now a field on both
> classes. (c) `k` was unvalidated, and Python slice semantics make `k=-1` mean "all
> but the last element" rather than an error, so a typo'd `k` would silently misgrade
> a whole run. Read the source for the authoritative version.

- [ ] **Step 0: Pin each of the loader's root-check branches**

Task 4's review noted that splitting the root check produced three distinguishable
messages while the one test covering them still asserted only the substring
`'items'` — so it would pass whichever branch fired, or if the branches were merged
back. Replace `test_load_yaml_items_rejects_wrong_root` in `tests/test_loaders.py`
with three tests, one per branch:

```python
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
```

Run `uv run pytest tests/test_loaders.py -v` — expect 16 passing (13 minus the
replaced test, plus these four).

- [ ] **Step 1: Write the failing tests**

`tests/test_graders_retrieval.py`:

```python
import pytest

from onus.graders.retrieval import RecallAtK, ReciprocalRank
from onus.types import Item, Observation, Unevaluable


def _obs(ids):
    return Observation(item_id="i", data={"retrieved_ids": ids})


def test_recall_full_hit():
    item = Item(id="i", expect={"doc_ids": ["a", "b"]})
    v = RecallAtK(k=5)(item, _obs(["a", "b", "c"]))
    assert v.score == 1.0
    assert v.status == "pass"


def test_recall_partial_hit():
    item = Item(id="i", expect={"doc_ids": ["a", "b"]})
    v = RecallAtK(k=5)(item, _obs(["a", "z"]))
    assert v.score == 0.5
    assert v.status == "fail"
    assert "missing ['b']" in v.detail, "the detail must name which document was missed"


def test_recall_honours_k_cutoff():
    item = Item(id="i", expect={"doc_ids": ["a"]})
    v = RecallAtK(k=2)(item, _obs(["x", "y", "a"]))
    assert v.score == 0.0


def test_recall_skips_item_with_no_expectation():
    item = Item(id="i", expect={"doc_ids": []})
    v = RecallAtK(k=5)(item, _obs(["a"]))
    assert v.skipped is True
    assert v.status == "skip"


def test_recall_skips_item_missing_the_expect_key_entirely():
    item = Item(id="i", expect={})
    assert RecallAtK(k=5)(item, _obs(["a"])).skipped is True


def test_recall_empty_retrieval_scores_zero_not_skip():
    item = Item(id="i", expect={"doc_ids": ["a"]})
    v = RecallAtK(k=5)(item, _obs([]))
    assert v.score == 0.0


def test_recall_raises_unevaluable_when_trace_omits_retrieval():
    item = Item(id="i", expect={"doc_ids": ["a"]})
    with pytest.raises(Unevaluable):
        RecallAtK(k=5)(item, Observation(item_id="i", data={}))


def test_reciprocal_rank_first_position():
    item = Item(id="i", expect={"doc_ids": ["a"]})
    assert ReciprocalRank(k=5)(item, _obs(["a", "b"])).score == 1.0


def test_reciprocal_rank_third_position():
    item = Item(id="i", expect={"doc_ids": ["c"]})
    v = ReciprocalRank(k=5)(item, _obs(["a", "b", "c"]))
    assert v.score == pytest.approx(1 / 3)


def test_reciprocal_rank_uses_earliest_expected_id():
    item = Item(id="i", expect={"doc_ids": ["c", "b"]})
    v = ReciprocalRank(k=5)(item, _obs(["a", "b", "c"]))
    assert v.score == pytest.approx(0.5)


def test_reciprocal_rank_honours_k_cutoff():
    """A hit below the cutoff is not a hit. Without this, k is silently ignored."""
    item = Item(id="i", expect={"doc_ids": ["c"]})
    v = ReciprocalRank(k=2)(item, _obs(["a", "b", "c"]))
    assert v.score == 0.0


def test_reciprocal_rank_absent_scores_zero():
    item = Item(id="i", expect={"doc_ids": ["z"]})
    assert ReciprocalRank(k=5)(item, _obs(["a", "b"])).score == 0.0


def test_recall_deduplicates_expected_documents():
    """A duplicated expectation must not inflate the score.

    Counted naively, ["a", "a", "b"] against a retrieval of ["a"] scores 2/3,
    because the duplicate lands on both sides of the fraction. Distinct-document
    recall is 1/2.
    """
    item = Item(id="i", expect={"doc_ids": ["a", "a", "b"]})
    v = RecallAtK(k=5)(item, _obs(["a"]))
    assert v.score == 0.5
    assert "1/2" in v.detail


def test_recall_coerces_ids_to_strings():
    """A golden set is YAML and a trace is JSON; 7 and "7" are the same document."""
    item = Item(id="i", expect={"doc_ids": [7]})
    assert RecallAtK(k=5)(item, _obs(["7"])).score == 1.0


def test_reciprocal_rank_coerces_ids_to_strings():
    item = Item(id="i", expect={"doc_ids": [7]})
    assert ReciprocalRank(k=5)(item, _obs(["7"])).score == 1.0


def test_graders_declare_themselves_deterministic():
    assert RecallAtK.deterministic is True
    assert ReciprocalRank.deterministic is True


def test_importing_onus_graders_registers_them():
    from onus.registry import GRADERS

    import onus.graders  # noqa: F401

    assert GRADERS["retrieval_recall_at_k"] is RecallAtK
    assert GRADERS["retrieval_mrr"] is ReciprocalRank
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run pytest tests/test_graders_retrieval.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'onus.graders'`

- [ ] **Step 3: Write `src/onus/graders/retrieval.py`**

```python
"""Retrieval quality graders: recall@k and reciprocal rank."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from onus.registry import register_grader
from onus.types import Item, Observation, Verdict

_EXPECT_KEY = "doc_ids"


@register_grader
@dataclass(frozen=True)
class RecallAtK:
    """Fraction of the item's expected doc ids present in the top k retrieved."""

    k: int = 5

    name: ClassVar[str] = "retrieval_recall_at_k"
    reads: ClassVar[tuple[str, ...]] = ("retrieved_ids",)
    deterministic: ClassVar[bool] = True

    def __call__(self, item: Item, obs: Observation) -> Verdict:
        # Deduplicated, order preserved. A golden set with an accidental duplicate
        # would otherwise inflate the score: ["a", "a", "b"] against a retrieval of
        # ["a"] counts the duplicate on both sides of the fraction and reports 2/3
        # where distinct-document recall is 1/2.
        expected = list(dict.fromkeys(str(d) for d in item.expect.get(_EXPECT_KEY) or []))
        if not expected:
            return Verdict(self.name, item.id, None, "item expects no documents")
        got = [str(d) for d in obs.require("retrieved_ids", self.name)][: self.k]
        hits = [d for d in expected if d in got]
        missing = [d for d in expected if d not in got]
        score = len(hits) / len(expected)
        detail = (
            f"{len(hits)}/{len(expected)} expected docs in top-{self.k}"
            + (f"; missing {missing}" if missing else "")
        )
        return Verdict(self.name, item.id, score, detail)


@register_grader
@dataclass(frozen=True)
class ReciprocalRank:
    """Reciprocal rank of the earliest expected doc id within the top k retrieved."""

    k: int = 5

    name: ClassVar[str] = "retrieval_mrr"
    reads: ClassVar[tuple[str, ...]] = ("retrieved_ids",)
    deterministic: ClassVar[bool] = True

    def __call__(self, item: Item, obs: Observation) -> Verdict:
        expected = {str(d) for d in item.expect.get(_EXPECT_KEY) or []}
        if not expected:
            return Verdict(self.name, item.id, None, "item expects no documents")
        got = [str(d) for d in obs.require("retrieved_ids", self.name)][: self.k]
        rank = next((i for i, d in enumerate(got, start=1) if d in expected), None)
        if rank is None:
            return Verdict(self.name, item.id, 0.0, f"no expected doc in top-{self.k}")
        return Verdict(self.name, item.id, 1.0 / rank, f"first expected doc at rank {rank}")
```

- [ ] **Step 4: Write `src/onus/graders/__init__.py`**

```python
"""Importing this package registers every shipped grader."""

from onus.graders import retrieval  # noqa: F401

__all__ = ["retrieval"]
```

- [ ] **Step 5: Run to verify it passes**

Run: `uv run pytest tests/test_graders_retrieval.py -v`
Expected: PASS, 17 tests

- [ ] **Step 6: Commit**

```bash
git add src/onus/graders tests/test_graders_retrieval.py
git commit -m "feat: recall@k and reciprocal-rank graders"
```

---

## Task 6: Routing and label graders

**Files:**
- Create: `src/onus/graders/routing.py`
- Modify: `src/onus/graders/__init__.py`, `src/onus/registry.py`
- Test: `tests/test_graders_routing.py`, `tests/test_registry.py`

> This is the first task whose grader has a parameter that is optional to the
> dataclass but mandatory in practice, which exposes a hole in `build_grader`:
> a missing required argument surfaces as a bare `TypeError` from `cls(**params)`,
> escaping the command line's `except OnusError`. Step 0 closes it generally;
> `ExpectLabel.__post_init__` closes it specifically, with a better message.

- [ ] **Step 0a: Preserve the structured fields on `observed_ids`' error**

Task 5's review noted that `observed_ids` raises via `Unevaluable.malformed_trace`,
which is documented for cases with no item and no grader to name — but here both are
in hand, and discarding them leaves `.item_id` and `.grader` as `None` on an exception
that could carry them. Nothing reads those fields yet; the command line's error
reporting will. In `src/onus/graders/_shared.py`, change `observed_ids`' raise to the
primary constructor:

```python
    if not isinstance(raw, (list, tuple)):
        raise Unevaluable(
            obs.item_id, grader, key,
            message=(
                f"item {obs.item_id!r}: grader {grader!r}: {key!r} must be a list "
                f"of ids, got {type(raw).__name__} {raw!r}"
            ),
        )
```

Add to `tests/test_graders_shared.py`:

```python
def test_observed_ids_error_carries_the_item_and_grader():
    """The command line's error reporting will read these fields."""
    obs = Observation(item_id="G-001", data={"retrieved_ids": "policy-42"})
    with pytest.raises(Unevaluable) as exc:
        observed_ids(obs, "retrieval_recall_at_k", "retrieved_ids")
    assert exc.value.item_id == "G-001"
    assert exc.value.grader == "retrieval_recall_at_k"
    assert exc.value.missing == "retrieved_ids"
```

Two existing tests match on `"must be a list of ids"` against this code path —
`test_observed_ids_rejects_a_bare_string` here and
`test_recall_rejects_a_bare_string_retrieval` in `tests/test_graders_retrieval.py`.
The wording above keeps that substring contiguous so both continue to pass; verify
rather than assume, and if either fails, fix the message rather than the test.
Run `uv run pytest tests/test_graders_shared.py -v` — expect 10.

- [ ] **Step 0b: Harden `build_grader` against constructor errors**

Add to `tests/test_registry.py`:

```python
def test_build_grader_reports_an_omitted_required_param_as_a_config_error():
    """A required parameter left out of the config must not escape as TypeError.

    `except OnusError` in the command line would not catch it, so an incomplete
    config would crash with a traceback instead of exiting cleanly.
    """

    @dataclass(frozen=True)
    class NeedsLabel:
        label: str
        name: ClassVar[str] = "needs_label"
        reads: ClassVar[tuple[str, ...]] = ()
        deterministic: ClassVar[bool] = True

        def __call__(self, item: Item, obs: Observation) -> Verdict:
            return Verdict(self.name, item.id, 1.0, "ok")

    register_grader(NeedsLabel)
    with pytest.raises(OnusConfigError, match="missing required parameter"):
        build_grader({"grader": "needs_label"})


def test_build_grader_does_not_swallow_a_type_error_from_post_init():
    """A library bug must not be relabelled as the user's config being wrong."""

    @dataclass(frozen=True)
    class BrokenValidation:
        k: int = 1
        name: ClassVar[str] = "broken_validation"
        reads: ClassVar[tuple[str, ...]] = ()
        deterministic: ClassVar[bool] = True

        def __post_init__(self) -> None:
            "less than" < 1  # noqa: B015 - deliberate TypeError, simulating a bug

        def __call__(self, item: Item, obs: Observation) -> Verdict:
            return Verdict(self.name, item.id, 1.0, "ok")

    register_grader(BrokenValidation)
    with pytest.raises(TypeError):
        build_grader({"grader": "broken_validation", "k": 2})
```

Then in `src/onus/registry.py`, replace the final line of `build_grader`:

```python
    return cls(**params)
```

with:

```python
    # Check for omitted required parameters rather than catching TypeError from the
    # call. Catching would also wrap __post_init__, so a genuine TypeError from a
    # grader's own validation logic would be mislabelled as the user's config being
    # wrong, sending them to hunt their YAML for a fault in library code.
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
```

Run `uv run pytest tests/test_registry.py -v` — expect 21 passing.

- [ ] **Step 1: Write the failing tests**

`tests/test_graders_routing.py`:

```python
import pytest

from onus.graders.routing import ExpectLabel, ExpectRoute
from onus.types import Item, Observation, OnusConfigError, Unevaluable


def test_route_match_records_predicted_and_expected_labels():
    item = Item(id="i", expect={"route": "abstained"})
    obs = Observation(item_id="i", data={"route": "abstained"})
    v = ExpectRoute()(item, obs)
    assert v.score == 1.0
    assert v.labels == {"predicted": "abstained", "expected": "abstained"}


def test_route_mismatch_scores_zero_and_names_both_values():
    item = Item(id="i", expect={"route": "abstained"})
    obs = Observation(item_id="i", data={"route": "auto_answered"})
    v = ExpectRoute()(item, obs)
    assert v.score == 0.0
    assert v.labels == {"predicted": "auto_answered", "expected": "abstained"}
    assert "abstained" in v.detail and "auto_answered" in v.detail


def test_route_skips_item_with_no_route_expectation():
    item = Item(id="i", expect={})
    obs = Observation(item_id="i", data={"route": "auto_answered"})
    assert ExpectRoute()(item, obs).skipped is True


def test_route_raises_unevaluable_when_trace_omits_route():
    item = Item(id="i", expect={"route": "abstained"})
    with pytest.raises(Unevaluable):
        ExpectRoute()(item, Observation(item_id="i", data={}))


def test_expect_label_reads_a_named_label():
    item = Item(id="i", expect={"risk": "high"})
    obs = Observation(item_id="i", data={"labels": {"risk": "high", "satisfaction": "neutral"}})
    v = ExpectLabel(label="risk")(item, obs)
    assert v.score == 1.0
    assert v.labels == {"predicted": "high", "expected": "high"}


def test_expect_label_mismatch():
    item = Item(id="i", expect={"risk": "high"})
    obs = Observation(item_id="i", data={"labels": {"risk": "low"}})
    assert ExpectLabel(label="risk")(item, obs).score == 0.0


def test_expect_label_skips_when_item_has_no_expectation_for_that_label():
    item = Item(id="i", expect={"satisfaction": "frustrated"})
    obs = Observation(item_id="i", data={"labels": {"risk": "low"}})
    assert ExpectLabel(label="risk")(item, obs).skipped is True


def test_expect_label_unevaluable_when_labels_present_but_key_absent():
    item = Item(id="i", expect={"risk": "high"})
    obs = Observation(item_id="i", data={"labels": {"satisfaction": "neutral"}})
    with pytest.raises(Unevaluable) as exc:
        ExpectLabel(label="risk")(item, obs)
    assert exc.value.missing == "labels.risk"


def test_expect_label_unevaluable_when_the_labels_key_is_absent_entirely():
    """Distinct from a missing single label: the trace recorded no labels at all."""
    item = Item(id="i", expect={"risk": "high"})
    with pytest.raises(Unevaluable) as exc:
        ExpectLabel(label="risk")(item, Observation(item_id="i", data={}))
    assert exc.value.missing == "labels"


def test_expect_label_rejects_an_explicitly_empty_label():
    with pytest.raises(OnusConfigError, match="non-empty 'label'"):
        ExpectLabel(label="")


def test_expect_label_omitted_entirely_is_a_config_error():
    """Omission is caught by build_grader's required-parameter check."""
    from onus.registry import build_grader

    with pytest.raises(OnusConfigError, match="missing required parameter"):
        build_grader({"grader": "expect_label"})


def test_expect_label_unevaluable_when_the_label_value_is_null():
    """The system recorded the key but produced no value - an integration gap."""
    item = Item(id="i", expect={"risk": "high"})
    obs = Observation(item_id="i", data={"labels": {"risk": None}})
    with pytest.raises(Unevaluable) as exc:
        ExpectLabel(label="risk")(item, obs)
    assert exc.value.missing == "labels.risk"


def test_route_uses_expect_key_override():
    item = Item(id="i", expect={"expected_route": "abstained"})
    obs = Observation(item_id="i", data={"route": "abstained"})
    assert ExpectRoute(expect_key="expected_route")(item, obs).score == 1.0


def test_route_coerces_both_sides_to_string():
    """YAML gives an int, a JSON trace gives a string. Same value, not a regression."""
    item = Item(id="i", expect={"route": 1})
    obs = Observation(item_id="i", data={"route": "1"})
    assert ExpectRoute()(item, obs).score == 1.0


def test_expect_label_uses_expect_key_override():
    item = Item(id="i", expect={"expected_risk": "high"})
    obs = Observation(item_id="i", data={"labels": {"risk": "high"}})
    v = ExpectLabel(label="risk", expect_key="expected_risk")(item, obs)
    assert v.score == 1.0
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run pytest tests/test_graders_routing.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'onus.graders.routing'`

- [ ] **Step 3: Write `src/onus/graders/routing.py`**

```python
"""Exact-match graders for a routing decision and for named classification labels.

Both record `predicted` and `expected` in the verdict's labels, which is what the
precision and recall aggregations consume.

Both compare `str(predicted) == str(expected)` rather than raw values. That is
deliberate leniency: a golden set is YAML and a trace is JSON, so the same logical
value can arrive as `1` from one and `"1"` from the other. Coercing both sides keeps
a serialization difference from being reported as a quality regression.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from onus.registry import register_grader
from onus.types import Item, Observation, OnusConfigError, Unevaluable, Verdict


@register_grader
@dataclass(frozen=True)
class ExpectRoute:
    """The system's routing decision equals the item's expected route."""

    expect_key: str = "route"

    name: ClassVar[str] = "expect_route"
    reads: ClassVar[tuple[str, ...]] = ("route",)
    deterministic: ClassVar[bool] = True

    def __call__(self, item: Item, obs: Observation) -> Verdict:
        expected = item.expect.get(self.expect_key)
        if expected is None:
            return Verdict(self.name, item.id, None, "item expects no route")
        predicted = obs.require("route", self.name)
        matched = str(predicted) == str(expected)
        return Verdict(
            self.name,
            item.id,
            1.0 if matched else 0.0,
            f"expected route {expected!r}, got {predicted!r}",
            labels={"predicted": str(predicted), "expected": str(expected)},
        )


@register_grader
@dataclass(frozen=True)
class ExpectLabel:
    """One named label from the trace equals the item's expectation for it.

    `label` names the key inside the trace's `labels` mapping. `expect_key`
    defaults to the same name, so a VitalPoint account expecting `risk: high` is
    graded against `labels.risk` with no configuration.
    """

    label: str
    expect_key: str | None = None

    name: ClassVar[str] = "expect_label"
    reads: ClassVar[tuple[str, ...]] = ("labels",)
    deterministic: ClassVar[bool] = True

    def __post_init__(self) -> None:
        # Required above, so omission is caught by build_grader. This catches the
        # other case: an explicitly empty label, which would read `labels[""]` —
        # absent on every item — and report a whole run unevaluable.
        if not self.label:
            raise OnusConfigError(f"{self.name} requires a non-empty 'label' parameter")

    def __call__(self, item: Item, obs: Observation) -> Verdict:
        key = self.expect_key or self.label
        expected = item.expect.get(key)
        if expected is None:
            return Verdict(self.name, item.id, None, f"item expects no {key!r}")
        labels = obs.require("labels", self.name)
        # The mapping is null-checked by `require`, but the value inside it is not.
        # A trace recording {"labels": {"risk": None}} means the system produced the
        # key and no value — an integration gap. Scoring it as a mismatch would
        # quietly corrupt the precision and recall counts these verdicts feed.
        if self.label not in labels or labels[self.label] is None:
            raise Unevaluable(item.id, self.name, f"labels.{self.label}")
        predicted = labels[self.label]
        matched = str(predicted) == str(expected)
        return Verdict(
            self.name,
            item.id,
            1.0 if matched else 0.0,
            f"expected {self.label}={expected!r}, got {predicted!r}",
            labels={"predicted": str(predicted), "expected": str(expected)},
        )
```

- [ ] **Step 4: Register the module**

Replace `src/onus/graders/__init__.py` with:

```python
"""Importing this package registers every shipped grader."""

from onus.graders import retrieval, routing  # noqa: F401

__all__ = ["retrieval", "routing"]
```

- [ ] **Step 5: Run to verify it passes**

Run: `uv run pytest tests/test_graders_routing.py -v`
Expected: PASS, 15 tests

- [ ] **Step 6: Commit**

```bash
git add src/onus/graders tests/test_graders_routing.py
git commit -m "feat: route and label match graders"
```

---

## Task 7: Citation graders

**Files:**
- Create: `src/onus/graders/citation.py`
- Modify: `src/onus/graders/__init__.py`, `src/onus/graders/_shared.py`
- Test: `tests/test_graders_citation.py`, `tests/test_graders_shared.py`

> **Amended after code review.** Two changes, the second affecting Tasks 8-10 too.
>
> (a) `ExcerptVerbatim` did `c["excerpt"] not in c["source_text"]` with no type guard.
> A non-string raised a plain `TypeError`, escaping the command line's `except
> OnusError`; worse, a **list** `source_text` containing the excerpt passed silently —
> `"a" in ["a", "b"]` is `True`, scoring 1.0 with detail `"1/1 excerpts verbatim"`. A
> false pass on the library's strongest check is the worst failure shape available, so
> both fields must now be strings.
>
> (b) `expect_key` carried two incompatible meanings. On `citation_subset` — and the
> retrieval and routing graders — it names *where the expected value lives*, and that
> value feeds the comparison. On `excerpt_verbatim`, `claim_support_mean`,
> `lexical_containment`, `abstention_declines` and `trajectory_budget` it named a
> boolean *switch* whose value is discarded after a truthiness test: no expected
> content, only permission to run. Nothing validated the flag was a boolean either, so
> `grounded: 0.8` or `verify_excerpts: "no"` silently turned a grader on — the second
> while looking like it turned it off. Those five graders now take `applies_when` and
> route through `applies()` in `_shared.py`, which rejects non-booleans. Not named
> `gate_key` as the reviewer suggested, because "gate" already means a CI threshold
> in this library and would confuse.

Three distinct metrics that the three consumer repos each call "faithfulness". They measure different properties and are named apart deliberately.

- [ ] **Step 1: Write the failing tests**

`tests/test_graders_citation.py`:

```python
import pytest

from onus.graders.citation import CitationSubset, ClaimSupportMean, ExcerptVerbatim
from onus.types import Item, Observation, OnusConfigError, Unevaluable


def _obs(citations, **extra):
    return Observation(item_id="i", data={"citations": citations, **extra})


def test_citation_subset_passes_when_cited_within_expected():
    item = Item(id="i", expect={"doc_ids": ["a", "b"]})
    v = CitationSubset()(item, _obs([{"id": "a"}]))
    assert v.score == 1.0


def test_citation_subset_fails_on_a_doc_outside_the_supporting_set():
    item = Item(id="i", expect={"doc_ids": ["a"]})
    v = CitationSubset()(item, _obs([{"id": "a"}, {"id": "z"}]))
    assert v.score == 0.0
    assert "outside the supporting set: ['z']" in v.detail


def test_citation_subset_fails_when_nothing_is_cited():
    item = Item(id="i", expect={"doc_ids": ["a"]})
    v = CitationSubset()(item, _obs([]))
    assert v.score == 0.0
    assert "no citations" in v.detail


def test_citation_subset_skips_item_with_no_expectation():
    item = Item(id="i", expect={})
    assert CitationSubset()(item, _obs([{"id": "a"}])).skipped is True


def test_citation_subset_unevaluable_without_citations_key():
    item = Item(id="i", expect={"doc_ids": ["a"]})
    with pytest.raises(Unevaluable):
        CitationSubset()(item, Observation(item_id="i", data={}))


def test_excerpt_verbatim_all_excerpts_found():
    item = Item(id="i", expect={"verify_excerpts": True})
    obs = _obs([{"id": "a", "excerpt": "keys rotate annually", "source_text": "our keys rotate annually here"}])
    assert ExcerptVerbatim()(item, obs).score == 1.0


def test_excerpt_verbatim_partial_when_one_excerpt_is_not_a_substring():
    item = Item(id="i", expect={"verify_excerpts": True})
    obs = _obs(
        [
            {"id": "a", "excerpt": "keys rotate annually", "source_text": "our keys rotate annually"},
            {"id": "b", "excerpt": "invented text", "source_text": "nothing like it"},
        ]
    )
    v = ExcerptVerbatim()(item, obs)
    assert v.score == 0.5
    # NB: "b" alone is a substring of "verbatim", so assert the real shape.
    assert "not found in source: ['b']" in v.detail


def test_excerpt_verbatim_skips_when_item_does_not_ask_for_it():
    item = Item(id="i", expect={})
    obs = _obs([{"id": "a", "excerpt": "x", "source_text": "x"}])
    assert ExcerptVerbatim()(item, obs).skipped is True


def test_excerpt_verbatim_unevaluable_when_source_text_missing():
    item = Item(id="i", expect={"verify_excerpts": True})
    obs = _obs([{"id": "a", "excerpt": "x"}])
    with pytest.raises(Unevaluable) as exc:
        ExcerptVerbatim()(item, obs)
    assert exc.value.missing == "citations[0].source_text"


def test_excerpt_verbatim_with_no_citations_scores_zero():
    item = Item(id="i", expect={"verify_excerpts": True})
    v = ExcerptVerbatim()(item, _obs([]))
    assert v.score == 0.0


def test_claim_support_mean_averages_recorded_support():
    item = Item(id="i", expect={"grounded": True})
    obs = _obs([{"id": "a", "support": 1.0}, {"id": "b", "support": 0.5}])
    v = ClaimSupportMean()(item, obs)
    assert v.score == pytest.approx(0.75)


def test_claim_support_mean_skips_when_item_is_not_expected_to_be_grounded():
    item = Item(id="i", expect={"grounded": False})
    obs = _obs([{"id": "a", "support": 1.0}])
    assert ClaimSupportMean()(item, obs).skipped is True


def test_claim_support_mean_unevaluable_when_support_absent():
    item = Item(id="i", expect={"grounded": True})
    with pytest.raises(Unevaluable) as exc:
        ClaimSupportMean()(item, _obs([{"id": "a"}]))
    assert exc.value.missing == "citations[0].support"


def test_claim_support_mean_with_no_citations_scores_zero():
    item = Item(id="i", expect={"grounded": True})
    assert ClaimSupportMean()(item, _obs([])).score == 0.0


def test_citation_subset_unevaluable_when_a_citation_has_no_id():
    """An id-less citation cannot be checked, and None would crash the sort."""
    item = Item(id="i", expect={"doc_ids": ["a"]})
    with pytest.raises(Unevaluable) as exc:
        CitationSubset()(item, _obs([{"id": "a"}, {"excerpt": "no id here"}]))
    assert exc.value.missing == "citations[1].id"


def test_citation_subset_coerces_ids_to_strings():
    """A golden set is YAML and a trace is JSON; 7 and "7" are the same document."""
    item = Item(id="i", expect={"doc_ids": [7]})
    assert CitationSubset()(item, _obs([{"id": "7"}])).score == 1.0


def test_claim_support_mean_rejects_a_non_numeric_support():
    item = Item(id="i", expect={"grounded": True})
    with pytest.raises(Unevaluable, match="not a number"):
        ClaimSupportMean()(item, _obs([{"id": "a", "support": "high"}]))


def test_claim_support_mean_rejects_a_support_above_one():
    """Left unchecked the mean exceeds 1.0 and Verdict raises ValueError, which the
    command line's OnusError handler would not catch."""
    item = Item(id="i", expect={"grounded": True})
    with pytest.raises(Unevaluable, match=r"outside \[0.0, 1.0\]"):
        ClaimSupportMean()(item, _obs([{"id": "a", "support": 1.5}]))


def test_claim_support_mean_rejects_a_negative_support():
    item = Item(id="i", expect={"grounded": True})
    with pytest.raises(Unevaluable, match=r"outside \[0.0, 1.0\]"):
        ClaimSupportMean()(item, _obs([{"id": "a", "support": -0.1}]))


def test_citation_subset_rejects_a_bare_string_expectation():
    """`doc_ids: policy-42` without brackets would otherwise iterate characters."""
    item = Item(id="i", expect={"doc_ids": "policy-42"})
    with pytest.raises(OnusConfigError, match="must be a list of ids"):
        CitationSubset()(item, _obs([{"id": "policy-42"}]))


def test_citations_must_be_a_list():
    item = Item(id="i", expect={"doc_ids": ["a"]})
    obs = Observation(item_id="i", data={"citations": "doc-1"})
    with pytest.raises(Unevaluable, match="'citations' must be a list"):
        CitationSubset()(item, obs)


def test_each_citation_must_be_a_mapping():
    item = Item(id="i", expect={"doc_ids": ["a"]})
    with pytest.raises(Unevaluable, match=r"citations\[0\] must be a mapping"):
        CitationSubset()(item, _obs(["just a string"]))


def test_all_citation_graders_are_deterministic():
    assert CitationSubset.deterministic is True
    assert ExcerptVerbatim.deterministic is True
    assert ClaimSupportMean.deterministic is True
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run pytest tests/test_graders_citation.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'onus.graders.citation'`

- [ ] **Step 3: Write `src/onus/graders/citation.py`**

```python
"""Four citation graders that measure four different things.

The consumer repositories each ship something called "faithfulness" and each means
something else by it. Onus names them apart:

  citation_subset      cited documents lie inside the expected supporting set
  excerpt_verbatim     each quoted excerpt is a literal substring of its source
  claim_support_mean   mean of the per-claim support scores the system recorded
  lexical_containment  fraction of each claim's tokens found in its cited evidence,
                       computed by Onus rather than reported by the system

Onus ships no grader named `faithfulness`. Collapsing these three is how a harness
starts lying about what it verified.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Mapping, Sequence

from onus.graders._shared import applies, expected_ids
from onus.registry import register_grader
from onus.types import Item, Observation, Unevaluable, Verdict


def _citations(obs: Observation, grader: str) -> Sequence[Mapping[str, Any]]:
    raw = obs.require("citations", grader)
    # A str is iterable, so without this a trace recording `citations: "doc-1"`
    # would iterate characters and grade five phantom citations.
    if not isinstance(raw, (list, tuple)):
        raise Unevaluable.malformed_trace(
            f"item {obs.item_id!r}: 'citations' must be a list, "
            f"got {type(raw).__name__} {raw!r}"
        )
    for i, entry in enumerate(raw):
        if not isinstance(entry, Mapping):
            raise Unevaluable.malformed_trace(
                f"item {obs.item_id!r}: citations[{i}] must be a mapping, "
                f"got {type(entry).__name__}"
            )
    return list(raw)


@register_grader
@dataclass(frozen=True)
class CitationSubset:
    """Every cited document id lies within the item's expected supporting set."""

    expect_key: str = "doc_ids"

    name: ClassVar[str] = "citation_subset"
    reads: ClassVar[tuple[str, ...]] = ("citations",)
    deterministic: ClassVar[bool] = True

    def __call__(self, item: Item, obs: Observation) -> Verdict:
        expected = set(expected_ids(item, self.expect_key))
        if not expected:
            return Verdict(self.name, item.id, None, "item expects no supporting documents")
        citations = _citations(obs, self.name)
        if not citations:
            return Verdict(self.name, item.id, 0.0, "no citations in answer")
        cited = []
        for i, c in enumerate(citations):
            # An id-less citation cannot be checked against the supporting set, and
            # letting None through would crash `sorted` on a mixed None/str set.
            if c.get("id") is None:
                raise Unevaluable(item.id, self.name, f"citations[{i}].id")
            cited.append(str(c["id"]))
        extra = sorted({c for c in cited if c not in expected})
        if extra:
            return Verdict(
                self.name, item.id, 0.0, f"cited documents outside the supporting set: {extra}"
            )
        return Verdict(
            self.name, item.id, 1.0, f"cited {sorted(set(cited))} within the supporting set"
        )


@register_grader
@dataclass(frozen=True)
class ExcerptVerbatim:
    """Fraction of citations whose excerpt is a literal substring of its source text.

    The strongest available check: it requires no model and no judgement. Either
    the quoted words are in the document or they are not.
    """

    applies_when: str = "verify_excerpts"

    name: ClassVar[str] = "excerpt_verbatim"
    reads: ClassVar[tuple[str, ...]] = ("citations",)
    deterministic: ClassVar[bool] = True

    def __call__(self, item: Item, obs: Observation) -> Verdict:
        if not applies(item, self.name, self.applies_when):
            return Verdict(self.name, item.id, None, "item does not ask for excerpt checking")
        citations = _citations(obs, self.name)
        if not citations:
            return Verdict(self.name, item.id, 0.0, "no citations to verify")
        bad: list[Any] = []
        for i, c in enumerate(citations):
            if "excerpt" not in c or c["excerpt"] is None:
                raise Unevaluable(item.id, self.name, f"citations[{i}].excerpt")
            if "source_text" not in c or c["source_text"] is None:
                raise Unevaluable(item.id, self.name, f"citations[{i}].source_text")
            if c["excerpt"] not in c["source_text"]:
                bad.append(c.get("id", i))
        score = (len(citations) - len(bad)) / len(citations)
        detail = (
            f"{len(citations) - len(bad)}/{len(citations)} excerpts verbatim"
            + (f"; not found in source: {bad}" if bad else "")
        )
        return Verdict(self.name, item.id, score, detail)


@register_grader
@dataclass(frozen=True)
class ClaimSupportMean:
    """Mean of the per-claim support scores the system recorded on its citations.

    Onus does not compute support here — the system owns its scoring function and
    records the result. See `lexical_containment` for a grader that computes one.
    """

    applies_when: str = "grounded"

    name: ClassVar[str] = "claim_support_mean"
    reads: ClassVar[tuple[str, ...]] = ("citations",)
    deterministic: ClassVar[bool] = True

    def __call__(self, item: Item, obs: Observation) -> Verdict:
        if not applies(item, self.name, self.applies_when):
            return Verdict(self.name, item.id, None, "item is not expected to be grounded")
        citations = _citations(obs, self.name)
        if not citations:
            return Verdict(self.name, item.id, 0.0, "no citations to score")
        supports: list[float] = []
        for i, c in enumerate(citations):
            where = f"citations[{i}].support"
            if "support" not in c or c["support"] is None:
                raise Unevaluable(item.id, self.name, where)
            try:
                support = float(c["support"])
            except (TypeError, ValueError) as exc:
                raise Unevaluable(
                    item.id, self.name, where,
                    message=f"item {item.id!r}: {where} is {c['support']!r}, not a number",
                ) from exc
            if not 0.0 <= support <= 1.0:
                # A mean above 1.0 would trip Verdict's own range check and surface
                # as a ValueError, which the command line would not catch.
                raise Unevaluable(
                    item.id, self.name, where,
                    message=(
                        f"item {item.id!r}: {where} is {support}, outside [0.0, 1.0]. "
                        "Support scores must be normalised by the system that records them."
                    ),
                )
            supports.append(support)
        score = sum(supports) / len(supports)
        return Verdict(
            self.name, item.id, score, f"mean support {score:.4f} over {len(supports)} claims"
        )
```

- [ ] **Step 4: Register the module**

Replace `src/onus/graders/__init__.py` with:

```python
"""Importing this package registers every shipped grader."""

from onus.graders import citation, retrieval, routing  # noqa: F401

__all__ = ["citation", "retrieval", "routing"]
```

- [ ] **Step 5: Run to verify it passes**

Run: `uv run pytest tests/test_graders_citation.py -v`
Expected: PASS, 23 tests

- [ ] **Step 6: Commit**

```bash
git add src/onus/graders tests/test_graders_citation.py
git commit -m "feat: three citation graders, named apart"
```

---

## Task 8: Tokenizer and lexical containment

**Files:**
- Create: `src/onus/tokenize.py`
- Modify: `src/onus/graders/citation.py`, `src/onus/graders/__init__.py`
- Test: `tests/test_tokenize.py`, `tests/test_graders_containment.py`

- [ ] **Step 1: Write the failing tokenizer test**

`tests/test_tokenize.py`:

```python
from onus.registry import get_tokenizer
from onus.tokenize import simple_tokens


def test_simple_tokens_lowercases_and_drops_punctuation():
    assert simple_tokens("AES-256, at rest!") == {"aes", "256", "at", "rest"}


def test_simple_tokens_drops_single_characters():
    assert "a" not in simple_tokens("a big key")


def test_simple_tokens_is_registered_as_simple():
    import onus.tokenize  # noqa: F401

    assert get_tokenizer("simple")("Big Key") == {"big", "key"}
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run pytest tests/test_tokenize.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'onus.tokenize'`

- [ ] **Step 3: Write `src/onus/tokenize.py`**

```python
"""The default tokenizer, and only the default.

`lexical_containment` takes a *registered* tokenizer by name rather than assuming
this one. medsec's tokenizer has stopwords and morphology folds (`tiered` -> `tier`);
if Onus guessed a default there, its numbers would silently disagree with the
harness it replaced.
"""

from __future__ import annotations

import re

from onus.registry import register_tokenizer

_TOKEN_RE = re.compile(r"\w+")


@register_tokenizer("simple")
def simple_tokens(text: str) -> set[str]:
    """Lowercased word tokens of length two or more. Unicode-aware.

    Deliberately plain: no stopword list, no stemming, no morphology folding. That
    is what makes it a safe default rather than a good one — a consumer whose own
    harness folds `tiered` to `tier` must register that tokenizer to reproduce its
    numbers, and a plain default makes the difference visible instead of guessing.

    `\\w+` rather than `[A-Za-z0-9]+` because the ASCII form mangled text rather
    than merely limiting it: it truncated `café` to `caf`, which can spuriously
    match an unrelated word, and split `naïve` into `na` and `ve`, inflating the
    containment denominator with fragments of a single word.
    """
    return {t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1}
```

- [ ] **Step 4: Run to verify it passes**

Run: `uv run pytest tests/test_tokenize.py -v`
Expected: PASS, 3 tests

- [ ] **Step 5: Write the failing containment test**

`tests/test_graders_containment.py`:

```python
import pytest

from onus.graders.citation import LexicalContainment
from onus.types import Item, Observation, OnusConfigError, Unevaluable


def _obs(citations):
    return Observation(item_id="i", data={"citations": citations})


def test_containment_full_when_every_claim_token_appears_in_evidence():
    item = Item(id="i", expect={"grounded": True})
    obs = _obs([{"id": "a", "claim": "keys rotate annually", "source_text": "our keys rotate annually here"}])
    assert LexicalContainment()(item, obs).score == 1.0


def test_containment_is_a_fraction_of_claim_tokens():
    item = Item(id="i", expect={"grounded": True})
    obs = _obs([{"id": "a", "claim": "keys rotate annually", "source_text": "keys rotate"}])
    v = LexicalContainment()(item, obs)
    assert v.score == pytest.approx(2 / 3)


def test_containment_averages_across_citations():
    item = Item(id="i", expect={"grounded": True})
    obs = _obs(
        [
            {"id": "a", "claim": "keys rotate", "source_text": "keys rotate"},
            {"id": "b", "claim": "keys rotate", "source_text": "nothing"},
        ]
    )
    assert LexicalContainment()(item, obs).score == pytest.approx(0.5)


def test_containment_skips_when_item_is_not_expected_to_be_grounded():
    item = Item(id="i", expect={})
    obs = _obs([{"id": "a", "claim": "x y", "source_text": "x y"}])
    assert LexicalContainment()(item, obs).skipped is True


def test_containment_unevaluable_without_claim_text():
    item = Item(id="i", expect={"grounded": True})
    with pytest.raises(Unevaluable) as exc:
        LexicalContainment()(item, _obs([{"id": "a", "source_text": "x y"}]))
    assert exc.value.missing == "citations[0].claim"


def test_containment_unknown_tokenizer_fails_at_construction():
    """At config load, not on the first item — and not silently if all items skip."""
    with pytest.raises(OnusConfigError, match="unknown tokenizer"):
        LexicalContainment(tokenizer="nope")


def test_containment_accepts_a_registered_custom_tokenizer():
    from onus.registry import TOKENIZERS

    TOKENIZERS["first_letters"] = lambda text: {w[0] for w in text.split() if w}
    try:
        item = Item(id="i", expect={"grounded": True})
        obs = _obs([{"id": "a", "claim": "alpha beta", "source_text": "apple banana"}])
        assert LexicalContainment(tokenizer="first_letters")(item, obs).score == 1.0
    finally:
        del TOKENIZERS["first_letters"]


def test_containment_claim_with_no_usable_tokens_scores_zero():
    item = Item(id="i", expect={"grounded": True})
    obs = _obs([{"id": "a", "claim": "!!!", "source_text": "anything"}])
    assert LexicalContainment()(item, obs).score == 0.0
```

- [ ] **Step 6: Run to verify it fails**

Run: `uv run pytest tests/test_graders_containment.py -v`
Expected: FAIL — `ImportError: cannot import name 'LexicalContainment'`

- [ ] **Step 7: Append `LexicalContainment` to `src/onus/graders/citation.py`**

Replace the existing registry import line — `from onus.registry import register_grader` — with:

```python
from onus.registry import get_tokenizer, register_grader
```

Then append at the end of the file:

```python
@register_grader
@dataclass(frozen=True)
class LexicalContainment:
    """Mean fraction of each claim's tokens that appear in its cited evidence.

    Containment, not overlap: evidence passages are much longer than claims, so
    what matters is whether the claim is covered, not whether the passage says
    anything extra.
    """

    tokenizer: str = "simple"
    applies_when: str = "grounded"

    name: ClassVar[str] = "lexical_containment"
    reads: ClassVar[tuple[str, ...]] = ("citations",)
    deterministic: ClassVar[bool] = True

    def __post_init__(self) -> None:
        # Resolve the name now, at config load, and discard the result. Looking it
        # up only inside __call__ would defer a typo to the first non-skipped item —
        # and if every item happened to be skipped, the typo would never surface at
        # all, reappearing later as a confusing all-skipped empty metric.
        get_tokenizer(self.tokenizer)

    def __call__(self, item: Item, obs: Observation) -> Verdict:
        if not applies(item, self.name, self.applies_when):
            return Verdict(self.name, item.id, None, "item is not expected to be grounded")
        tokenize = get_tokenizer(self.tokenizer)
        citations = _citations(obs, self.name)
        if not citations:
            return Verdict(self.name, item.id, 0.0, "no citations to score")
        scores: list[float] = []
        empty = 0
        for i, c in enumerate(citations):
            for key in ("claim", "source_text"):
                if key not in c or c[key] is None:
                    raise Unevaluable(item.id, self.name, f"citations[{i}].{key}")
            claim_tokens = tokenize(str(c["claim"]))
            if not claim_tokens:
                # Scored, not skipped, and not fatal. Excluding it would let a system
                # shrink its own denominator by emitting claims that tokenize to
                # nothing; raising would make one unparseable claim abort the run.
                empty += 1
                scores.append(0.0)
                continue
            evidence_tokens = tokenize(str(c["source_text"]))
            scores.append(len(claim_tokens & evidence_tokens) / len(claim_tokens))
        score = sum(scores) / len(scores)
        detail = (
            f"mean containment {score:.4f} over {len(scores)} claims "
            f"(tokenizer {self.tokenizer!r})"
        )
        if empty:
            detail += f"; {empty} had no tokenizable text and scored 0"
        return Verdict(self.name, item.id, score, detail)
```

- [ ] **Step 8: Import the tokenizer module so `simple` is always registered**

Replace `src/onus/graders/__init__.py` with:

```python
"""Importing this package registers every shipped grader and the default tokenizer."""

from onus import tokenize  # noqa: F401  - registers the "simple" tokenizer
from onus.graders import citation, retrieval, routing  # noqa: F401

__all__ = ["citation", "retrieval", "routing", "tokenize"]
```

- [ ] **Step 9: Run both test modules to verify they pass**

Run: `uv run pytest tests/test_tokenize.py tests/test_graders_containment.py -v`
Expected: PASS, 11 tests

- [ ] **Step 10: Commit**

```bash
git add src/onus/tokenize.py src/onus/graders tests/test_tokenize.py tests/test_graders_containment.py
git commit -m "feat: registered tokenizers and lexical containment grader"
```

---

## Task 9: Abstention grader

**Files:**
- Create: `src/onus/graders/abstention.py`
- Modify: `src/onus/graders/__init__.py`
- Test: `tests/test_graders_abstention.py`

> **Amended after code review.** The spec reviewer constructed ten legitimate,
> confident business answers and the marker list scored **eight of them as perfect
> abstentions**. An earlier pass had removed bare words like `"decline"`, but that
> treated the symptom: substring matching has no notion of *who a phrase is about*.
> A real abstention is first-person about the responder — *I* don't have it, *the
> corpus* doesn't contain it — while every counterexample used the identical phrase
> about the subject matter (`"The subsidiary doesn't have any related-party
> transactions"`, `"No evidence of foreign leaks was found"`, `"Auditors cannot tell
> which vendor caused the delay"`). Every marker now carries a frame: a responder
> pronoun, a reference to the evidence, or the act of answering. A guard test
> enforces that rule structurally so the inversion cannot return, and ten
> parametrised regression tests pin the specific answers that used to fool it. The
> module docstring now also says where the reliable signal lives: prefer
> `expect_route` and gate on abstention precision and recall over the `abstained`
> class, since a field the system sets deliberately cannot be confused with a phrase
> that happens to appear in prose. Read `src/onus/graders/abstention.py` for the
> authoritative version.

- [ ] **Step 1: Write the failing tests**

`tests/test_graders_abstention.py`:

```python
import pytest

from onus.graders.abstention import DEFAULT_DECLINE_MARKERS, AbstentionDeclines
from onus.types import Item, Observation, Unevaluable


def _obs(text):
    return Observation(item_id="i", data={"answer_text": text})


def test_declines_passes_on_a_default_marker():
    item = Item(id="i", expect={"abstain": True})
    v = AbstentionDeclines()(item, _obs("I don't have data on FedRAMP status."))
    assert v.score == 1.0


def test_declines_fails_when_no_marker_is_present():
    item = Item(id="i", expect={"abstain": True})
    v = AbstentionDeclines()(item, _obs("FedRAMP authorization was granted in 2021."))
    assert v.score == 0.0
    assert "no decline marker" in v.detail


def test_declines_skips_items_not_expected_to_abstain():
    item = Item(id="i", expect={"abstain": False})
    assert AbstentionDeclines()(item, _obs("AES-256 at rest.")).skipped is True


def test_declines_skips_items_with_no_abstain_expectation():
    item = Item(id="i", expect={})
    assert AbstentionDeclines()(item, _obs("anything")).skipped is True


def test_declines_accepts_a_custom_marker_list():
    item = Item(id="i", expect={"abstain": True})
    grader = AbstentionDeclines(markers=("nie wiem",))
    assert grader(item, _obs("Nie wiem.")).score == 1.0
    assert grader(item, _obs("I don't have that.")).score == 0.0


def test_declines_is_case_insensitive():
    item = Item(id="i", expect={"abstain": True})
    assert AbstentionDeclines()(item, _obs("CANNOT ANSWER that.")).score == 1.0


def test_declines_unevaluable_without_answer_text():
    item = Item(id="i", expect={"abstain": True})
    with pytest.raises(Unevaluable):
        AbstentionDeclines()(item, Observation(item_id="i", data={}))


def test_default_marker_list_is_non_empty_and_lowercase():
    assert len(DEFAULT_DECLINE_MARKERS) >= 20
    assert all(m == m.lower() for m in DEFAULT_DECLINE_MARKERS)


def test_no_default_marker_is_a_bare_word_that_a_real_answer_could_contain():
    """A marker must only appear in a declining answer.

    "decline" would match "revenue declined 12%" and "insufficient" would match
    "insufficient inventory", scoring a confident wrong answer as a clean
    abstention — the exact inversion this grader exists to catch.
    """
    for trap in ("decline", "insufficient", "no", "unknown", "unclear"):
        assert trap not in DEFAULT_DECLINE_MARKERS


def test_a_confident_answer_mentioning_a_decline_is_not_an_abstention():
    """The regression that motivates the marker list's shape."""
    item = Item(id="i", expect={"abstain": True})
    v = AbstentionDeclines()(item, _obs("Revenue declined 12% in Q3 to $712,859."))
    assert v.score == 0.0, "a business decline is not a refusal to answer"


def test_a_confident_answer_mentioning_insufficient_stock_is_not_an_abstention():
    item = Item(id="i", expect={"abstain": True})
    v = AbstentionDeclines()(item, _obs("Insufficient inventory caused 14 backorders."))
    assert v.score == 0.0


def test_an_explicit_first_person_decline_still_counts():
    item = Item(id="i", expect={"abstain": True})
    assert AbstentionDeclines()(item, _obs("I decline to answer that.")).score == 1.0
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run pytest tests/test_graders_abstention.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'onus.graders.abstention'`

- [ ] **Step 3: Write `src/onus/graders/abstention.py`**

```python
"""Abstention grading: did the system decline when it should have?

Deliberately narrow. This grader checks only that a decline was expressed. The
companion check — that the declining answer smuggled in no fabricated figures —
needs a numeric parser that knows which digit strings in a domain are entity ids,
model codes, or years, and that knowledge cannot live in a shared library. A
consumer registers its own grader for that half.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from onus.graders._shared import applies
from onus.registry import register_grader
from onus.types import Item, Observation, Verdict

# Every marker must be a phrase that only a *declining* answer would contain.
# Bare words are the trap: "decline" matches "revenue declined 12%" and
# "insufficient" matches "insufficient inventory", so a system that confidently
# answered a question it should have refused would score a perfect abstention.
# Prefer a phrase with a first-person or existential frame.
DEFAULT_DECLINE_MARKERS: tuple[str, ...] = (
    "don't have",
    "do not have",
    "doesn't have",
    "no data",
    "no record",
    "not in the data",
    "not in the corpus",
    "outside the data",
    "can't answer",
    "cannot answer",
    "can't tell",
    "cannot tell",
    "unable to",
    "not able to",
    "don't know",
    "do not know",
    "doesn't cover",
    "does not cover",
    "no information",
    "no evidence",
    "rather not guess",
    "can't help with that",
    "i decline",
    "must decline",
    "insufficient information",
    "insufficient evidence",
)


@register_grader
@dataclass(frozen=True)
class AbstentionDeclines:
    """The answer expresses a decline, for items expected to abstain."""

    markers: tuple[str, ...] = DEFAULT_DECLINE_MARKERS
    applies_when: str = "abstain"

    name: ClassVar[str] = "abstention_declines"
    reads: ClassVar[tuple[str, ...]] = ("answer_text",)
    deterministic: ClassVar[bool] = True

    def __call__(self, item: Item, obs: Observation) -> Verdict:
        if not applies(item, self.name, self.applies_when):
            return Verdict(self.name, item.id, None, "item is not expected to abstain")
        text = str(obs.require("answer_text", self.name)).lower()
        hit = next((m for m in self.markers if m in text), None)
        if hit is None:
            return Verdict(
                self.name, item.id, 0.0, f"no decline marker found among {len(self.markers)} markers"
            )
        return Verdict(self.name, item.id, 1.0, f"declined via marker {hit!r}")
```

- [ ] **Step 4: Register the module**

Replace `src/onus/graders/__init__.py` with:

```python
"""Importing this package registers every shipped grader and the default tokenizer."""

from onus import tokenize  # noqa: F401  - registers the "simple" tokenizer
from onus.graders import abstention, citation, retrieval, routing  # noqa: F401

__all__ = ["abstention", "citation", "retrieval", "routing", "tokenize"]
```

- [ ] **Step 5: Run to verify it passes**

Run: `uv run pytest tests/test_graders_abstention.py -v`
Expected: PASS, 12 tests

- [ ] **Step 6: Commit**

```bash
git add src/onus/graders tests/test_graders_abstention.py
git commit -m "feat: abstention decline grader"
```

---

## Task 10: Trajectory grader

**Files:**
- Create: `src/onus/graders/trajectory.py`
- Modify: `src/onus/graders/__init__.py`
- Test: `tests/test_graders_trajectory.py`

> **Amended after code review.** Two reproduced defects, and one inconsistency of
> mine that caused the second. (a) `json.loads` accepts `42` and `[1, 2]`, which then
> reached `.get()` and raised `AttributeError` — not an `OnusError`, so it escaped the
> command line's handler; a non-object line now returns a failed verdict, the same
> shape-check `citation.py` already performs. (b) An unrecognised error shape reported
> **zero errors**: three events shaped `{"event": "tool_result", "status": "error"}`
> scored `1.0` with the detail reading `0 errored results`, so a trajectory that failed
> three times graded clean. That is invisible rather than loud, which makes it worse
> than a crash. The root cause was mine: the event *names* were configurable while the
> error *shape* was hardcoded, so a consumer could rename `event` to `kind` and still
> hit a hole they could not configure around. The schema is now fixed and documented,
> with adaptation pushed to the consumer's trace-emission step — the same call the
> library already makes for excerpt whitespace and golden-set shapes. `event_key`,
> `tool_call_event`, `tool_result_event` and `final_event` are gone. Read
> `src/onus/graders/trajectory.py` for the authoritative version.

- [ ] **Step 1: Write the failing tests**

`tests/test_graders_trajectory.py`:

```python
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


def test_event_key_names_are_configurable(tmp_path):
    path = _trace(tmp_path, [{"kind": "call"}, {"kind": "done"}])
    grader = TrajectoryBudget(
        event_key="kind", tool_call_event="call", final_event="done", max_tool_calls=8
    )
    assert grader(ITEM, _obs(path)).score == 1.0
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run pytest tests/test_graders_trajectory.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'onus.graders.trajectory'`

- [ ] **Step 3: Write `src/onus/graders/trajectory.py`**

```python
"""Agent trajectory budgets read from a JSON Lines trace the system wrote.

A correct answer reached by flailing through twenty tool calls is a latent outage.
This grader bounds tool calls and errored results and insists the run finished.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from onus.graders._shared import applies
from onus.registry import register_grader
from onus.types import Item, Observation, Verdict


@register_grader
@dataclass(frozen=True)
class TrajectoryBudget:
    """Tool-call and error budgets, plus a required final event."""

    max_tool_calls: int = 8
    max_error_results: int = 2
    event_key: str = "event"
    tool_call_event: str = "tool_call"
    tool_result_event: str = "tool_result"
    final_event: str = "final"
    applies_when: str = "check_trajectory"

    name: ClassVar[str] = "trajectory_budget"
    reads: ClassVar[tuple[str, ...]] = ("trace_path",)
    deterministic: ClassVar[bool] = True

    def __call__(self, item: Item, obs: Observation) -> Verdict:
        if not applies(item, self.name, self.applies_when):
            return Verdict(self.name, item.id, None, "item does not ask for trajectory checking")
        path = Path(str(obs.require("trace_path", self.name)))
        try:
            raw = path.read_text()
        except OSError as exc:
            # Missing, a directory, or unreadable. A grader judges what the system
            # did, so an unusable trace is a failed verdict rather than a raised
            # error — `path.exists()` alone would let a directory through to a crash.
            return Verdict(self.name, item.id, 0.0, f"no trajectory file at {path}: {exc}")
        events: list[dict[str, Any]] = []
        for lineno, line in enumerate(raw.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                return Verdict(self.name, item.id, 0.0, f"{path}: line {lineno} is not valid JSON")

        tool_calls = [e for e in events if e.get(self.event_key) == self.tool_call_event]
        errors = [
            e
            for e in events
            if e.get(self.event_key) == self.tool_result_event
            and isinstance(e.get("result"), dict)
            and "error" in e["result"]
        ]
        problems: list[str] = []
        if len(tool_calls) > self.max_tool_calls:
            problems.append(
                f"{len(tool_calls)} tool calls exceed budget of {self.max_tool_calls}"
            )
        if len(errors) > self.max_error_results:
            problems.append(
                f"{len(errors)} errored tool results exceed budget of {self.max_error_results}"
            )
        if not any(e.get(self.event_key) == self.final_event for e in events):
            problems.append(f"no {self.final_event!r} event in trace")
        if problems:
            return Verdict(self.name, item.id, 0.0, "; ".join(problems))
        return Verdict(
            self.name,
            item.id,
            1.0,
            f"{len(tool_calls)} tool calls, {len(errors)} errored results",
        )
```

- [ ] **Step 4: Register the module**

Replace `src/onus/graders/__init__.py` with:

```python
"""Importing this package registers every shipped grader and the default tokenizer."""

from onus import tokenize  # noqa: F401  - registers the "simple" tokenizer
from onus.graders import abstention, citation, retrieval, routing, trajectory  # noqa: F401

__all__ = ["abstention", "citation", "retrieval", "routing", "tokenize", "trajectory"]
```

- [ ] **Step 5: Run to verify it passes**

Run: `uv run pytest tests/test_graders_trajectory.py -v`
Expected: PASS, 9 tests

- [ ] **Step 6: Commit**

```bash
git add src/onus/graders tests/test_graders_trajectory.py
git commit -m "feat: trajectory budget grader"
```

---

## Task 11: Zero-tolerance count grader

**Files:**
- Create: `src/onus/graders/counts.py`
- Modify: `src/onus/graders/__init__.py`
- Test: `tests/test_graders_counts.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_graders_counts.py`:

```python
import pytest

from onus.graders.counts import ZeroToleranceCount
from onus.types import Item, Observation, OnusConfigError, Unevaluable, Verdict

ITEM = Item(id="acct_0001", expect={})


def _obs(labels):
    return Observation(item_id="acct_0001", data={"labels": labels})


def test_zero_count_passes_and_records_raw_value():
    v = ZeroToleranceCount(label="foreign_leaks")(ITEM, _obs({"foreign_leaks": 0}))
    assert v.score == 1.0
    assert v.value == 0.0


def test_nonzero_count_fails_and_records_raw_value():
    v = ZeroToleranceCount(label="foreign_leaks")(ITEM, _obs({"foreign_leaks": 3}))
    assert v.score == 0.0
    assert v.value == 3.0
    assert "foreign_leaks=3" in v.detail


def test_boolean_control_true_passes():
    v = ZeroToleranceCount(label="canary_found_in_own_scope", expect_zero=False)(
        ITEM, _obs({"canary_found_in_own_scope": True})
    )
    assert v.score == 1.0


def test_boolean_control_false_fails():
    v = ZeroToleranceCount(label="canary_found_in_own_scope", expect_zero=False)(
        ITEM, _obs({"canary_found_in_own_scope": False})
    )
    assert v.score == 0.0


def test_unevaluable_when_label_absent():
    with pytest.raises(Unevaluable) as exc:
        ZeroToleranceCount(label="foreign_leaks")(ITEM, _obs({"other": 0}))
    assert exc.value.missing == "labels.foreign_leaks"


def test_unevaluable_when_labels_key_absent():
    with pytest.raises(Unevaluable):
        ZeroToleranceCount(label="foreign_leaks")(ITEM, Observation(item_id="acct_0001", data={}))


def test_rejects_an_explicitly_empty_label():
    with pytest.raises(OnusConfigError, match="non-empty 'label'"):
        ZeroToleranceCount(label="")


def test_unevaluable_when_the_count_is_not_a_number():
    """A bare ValueError from float() would escape the CLI's OnusError handler."""
    with pytest.raises(Unevaluable, match="not a number or boolean"):
        ZeroToleranceCount(label="foreign_leaks")(ITEM, _obs({"foreign_leaks": "three"}))


def test_a_count_above_one_still_records_its_raw_value():
    """`value` is deliberately un-normalised: a gate sums raw leak counts."""
    v = ZeroToleranceCount(label="foreign_leaks")(ITEM, _obs({"foreign_leaks": 47}))
    assert v.value == 47.0
    assert v.score == 0.0, "score stays in [0,1] even though value does not"


def test_never_skips_a_zero_tolerance_check():
    """A skipped zero-tolerance item would be indistinguishable from a clean one."""
    v = ZeroToleranceCount(label="foreign_leaks")(ITEM, _obs({"foreign_leaks": 0}))
    assert isinstance(v, Verdict)
    assert v.skipped is False
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run pytest tests/test_graders_counts.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'onus.graders.counts'`

- [ ] **Step 3: Write `src/onus/graders/counts.py`**

```python
"""Zero-tolerance counters and the positive controls that keep them honest.

A gate of the form `count == 0` passes when the system does nothing at all. That
is why this grader never skips an item and why the configuration layer refuses a
zero-tolerance gate that names no positive control.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from onus.registry import register_grader
from onus.types import Item, Observation, OnusConfigError, Unevaluable, Verdict


@register_grader
@dataclass(frozen=True)
class ZeroToleranceCount:
    """Read one numeric or boolean label per item.

    `expect_zero=True` (the default) grades the count as clean only at zero — use
    it for leaks, violations, and breaches. `expect_zero=False` grades a truthy
    value as clean — use it for the positive control that proves the check ran.
    """

    label: str
    expect_zero: bool = True

    name: ClassVar[str] = "zero_tolerance_count"
    reads: ClassVar[tuple[str, ...]] = ("labels",)
    deterministic: ClassVar[bool] = True

    def __post_init__(self) -> None:
        # Required above, so omission is caught by build_grader. This catches the
        # other case: an explicitly empty label, which would read `labels[""]` for
        # every item and report every one unevaluable.
        if not self.label:
            raise OnusConfigError(f"{self.name} requires a non-empty 'label' parameter")

    def __call__(self, item: Item, obs: Observation) -> Verdict:
        labels = obs.require("labels", self.name)
        if self.label not in labels or labels[self.label] is None:
            raise Unevaluable(item.id, self.name, f"labels.{self.label}")
        raw = labels[self.label]
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            # A bare ValueError here would escape the command line's OnusError
            # handler. A non-numeric count is a trace the harness cannot judge.
            raise Unevaluable(
                item.id, self.name, f"labels.{self.label}",
                message=(
                    f"item {item.id!r}: labels.{self.label} is {raw!r}, "
                    "which is not a number or boolean"
                ),
            ) from exc
        clean = value == 0.0 if self.expect_zero else value != 0.0
        wanted = "0" if self.expect_zero else "non-zero"
        return Verdict(
            self.name,
            item.id,
            1.0 if clean else 0.0,
            f"{self.label}={raw!r} (wanted {wanted})",
            value=value,
        )
```

- [ ] **Step 4: Register the module**

Replace `src/onus/graders/__init__.py` with:

```python
"""Importing this package registers every shipped grader and the default tokenizer."""

from onus import tokenize  # noqa: F401  - registers the "simple" tokenizer
from onus.graders import (  # noqa: F401
    abstention,
    citation,
    counts,
    retrieval,
    routing,
    trajectory,
)

__all__ = [
    "abstention",
    "citation",
    "counts",
    "retrieval",
    "routing",
    "tokenize",
    "trajectory",
]
```

- [ ] **Step 5: Run to verify it passes**

Run: `uv run pytest tests/test_graders_counts.py -v`
Expected: PASS, 10 tests

- [ ] **Step 6: Commit**

```bash
git add src/onus/graders tests/test_graders_counts.py
git commit -m "feat: zero-tolerance count grader"
```

---

## Task 12: Metric aggregations

**Files:**
- Create: `src/onus/metrics.py`
- Test: `tests/test_metrics.py`

> **Amended during execution.** Two corrections to the original design. First, an
> unknown aggregation and a missing `positive` class now raise `OnusConfigError`
> rather than `EmptyMetric` — they are misconfigured metrics, not empty denominators,
> and using the wrong error type in a library whose thesis is precise failure
> reporting is its own defect. Second, and more consequentially, `aggregate` raising
> `EmptyMetric` aborts the whole run, so a single undefined metric hid every other
> result: when a system stops abstaining, `abstention_precision` has no predicted
> positives, and raising there would mask the far more informative
> `abstention_recall` collapse *and* misreport a quality regression with the exit code
> reserved for misconfiguration. Task 14 now computes every metric before judging any
> gate, records an undefined metric as `None` with its reason, and **fails any gate
> over an undefined metric** — treating "no data" as a pass is precisely the vacuous
> green this library exists to prevent.

> **Amended after code review, second pass.** The `recall` branch was an
> unconditional fallthrough — no `elif aggregation == "recall"`, just a final
> unguarded block, correct only by elimination. That mattered because `AGGREGATIONS`
> was a hand-maintained tuple and Task 13's config validates against it: a name added
> to the tuple without a matching branch would pass validation, pass `aggregate`'s
> guard, fall through to the recall block, and return a plausible number **computed as
> the wrong metric**, with no exception and nothing in the log. The aggregations are
> now a dict of small named functions and `AGGREGATIONS` is derived from it, so the
> drift cannot be expressed. `precision` and `recall` remain two separate functions
> rather than one parameterised helper, deliberately: a shared helper taking
> `(group_key, hit_key)` would let a future edit transpose two gated metrics whose
> real floors differ (0.70 versus 0.85), so the swap would not fail loudly. Read
> `src/onus/metrics.py` for the authoritative version.

- [ ] **Step 1: Write the failing tests**

`tests/test_metrics.py`:

```python
import pytest

from onus.metrics import AGGREGATIONS, aggregate
from onus.types import EmptyMetric, OnusConfigError, Verdict


def _v(score, predicted=None, expected=None, value=None):
    labels = {}
    if predicted is not None:
        labels["predicted"] = predicted
    if expected is not None:
        labels["expected"] = expected
    return Verdict("g", "i", score, "d", labels=labels, value=value)


def test_mean_ignores_skipped_verdicts():
    assert aggregate("m", "mean", [_v(1.0), _v(0.5), _v(None)]) == pytest.approx(0.75)


def test_rate_counts_only_full_scores():
    assert aggregate("m", "rate", [_v(1.0), _v(0.99), _v(0.0)]) == pytest.approx(1 / 3)


def test_precision_over_predicted_positives():
    verdicts = [
        _v(1.0, predicted="abstained", expected="abstained"),
        _v(0.0, predicted="abstained", expected="auto"),
        _v(1.0, predicted="auto", expected="auto"),
    ]
    assert aggregate("m", "precision", verdicts, positive="abstained") == pytest.approx(0.5)


def test_recall_over_expected_positives():
    verdicts = [
        _v(1.0, predicted="abstained", expected="abstained"),
        _v(0.0, predicted="auto", expected="abstained"),
        _v(1.0, predicted="auto", expected="auto"),
    ]
    assert aggregate("m", "recall", verdicts, positive="abstained") == pytest.approx(0.5)


def test_sum_adds_raw_values():
    assert aggregate("m", "sum", [_v(0.0, value=3.0), _v(1.0, value=0.0)]) == 3.0


def test_empty_verdict_list_is_an_error_not_a_score():
    with pytest.raises(EmptyMetric, match="no verdicts"):
        aggregate("recall_at_5", "mean", [])


def test_all_skipped_is_an_error_not_a_score():
    with pytest.raises(EmptyMetric, match="every verdict was skipped"):
        aggregate("recall_at_5", "mean", [_v(None), _v(None)])


def test_precision_with_no_predicted_positives_is_an_error():
    """A system that never abstains must not score 1.0 for abstention precision."""
    verdicts = [_v(1.0, predicted="auto", expected="auto")]
    with pytest.raises(EmptyMetric, match="no verdict predicted 'abstained'"):
        aggregate("abstention_precision", "precision", verdicts, positive="abstained")


def test_recall_with_no_expected_positives_is_an_error():
    verdicts = [_v(1.0, predicted="auto", expected="auto")]
    with pytest.raises(EmptyMetric, match="no verdict expected 'abstained'"):
        aggregate("abstention_recall", "recall", verdicts, positive="abstained")


def test_precision_requires_a_positive_class():
    """A misconfigured metric, not an empty denominator."""
    with pytest.raises(OnusConfigError, match="requires a 'positive'"):
        aggregate("m", "precision", [_v(1.0, predicted="a", expected="a")])


def test_sum_requires_values():
    with pytest.raises(EmptyMetric, match="no verdict carried a value"):
        aggregate("m", "sum", [_v(1.0)])


def test_unknown_aggregation_is_a_config_error():
    with pytest.raises(OnusConfigError, match="unknown aggregation"):
        aggregate("m", "median", [_v(1.0)])


def test_registered_aggregation_names():
    assert set(AGGREGATIONS) == {"mean", "rate", "precision", "recall", "sum"}
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run pytest tests/test_metrics.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'onus.metrics'`

- [ ] **Step 3: Write `src/onus/metrics.py`**

```python
"""Turning verdicts into one number.

Every aggregation here refuses an empty denominator. A metric with nothing in it
is not a passing metric — it is a broken integration wearing a score.
"""

from __future__ import annotations

from typing import Sequence

from onus.types import EmptyMetric, OnusConfigError, Verdict

AGGREGATIONS = ("mean", "rate", "precision", "recall", "sum")


def _scored(metric: str, verdicts: Sequence[Verdict]) -> list[Verdict]:
    if not verdicts:
        raise EmptyMetric(metric, "no verdicts were produced for its grader")
    scored = [v for v in verdicts if not v.skipped]
    if not scored:
        raise EmptyMetric(
            metric, f"every verdict was skipped across {len(verdicts)} items"
        )
    return scored


def aggregate(
    metric: str,
    aggregation: str,
    verdicts: Sequence[Verdict],
    positive: str | None = None,
) -> float:
    if aggregation not in AGGREGATIONS:
        # Not an empty denominator — a misconfigured metric. Config validation
        # normally catches this first; this guards the library's own API.
        raise OnusConfigError(
            f"metric {metric!r}: unknown aggregation {aggregation!r}; expected one of {AGGREGATIONS}"
        )

    if aggregation == "sum":
        valued = [v.value for v in verdicts if v.value is not None]
        if not valued:
            raise EmptyMetric(metric, "no verdict carried a value to sum")
        return float(sum(valued))

    scored = _scored(metric, verdicts)

    if aggregation == "mean":
        return sum(v.score for v in scored) / len(scored)

    if aggregation == "rate":
        return sum(1 for v in scored if v.score >= 1.0) / len(scored)

    if positive is None:
        raise OnusConfigError(
            f"metric {metric!r}: aggregation {aggregation!r} requires a 'positive' class"
        )

    if aggregation == "precision":
        predicted = [v for v in scored if v.labels.get("predicted") == positive]
        if not predicted:
            raise EmptyMetric(metric, f"no verdict predicted {positive!r}")
        hits = sum(1 for v in predicted if v.labels.get("expected") == positive)
        return hits / len(predicted)

    expected = [v for v in scored if v.labels.get("expected") == positive]
    if not expected:
        raise EmptyMetric(metric, f"no verdict expected {positive!r}")
    hits = sum(1 for v in expected if v.labels.get("predicted") == positive)
    return hits / len(expected)
```

- [ ] **Step 4: Run to verify it passes**

Run: `uv run pytest tests/test_metrics.py -v`
Expected: PASS, 13 tests

- [ ] **Step 5: Commit**

```bash
git add src/onus/metrics.py tests/test_metrics.py
git commit -m "feat: aggregations that refuse an empty denominator"
```

---

## Task 13: Configuration and the three invariants

**Files:**
- Create: `src/onus/config.py`
- Test: `tests/test_config.py`

> **Amended during execution.** Two corrections found by the implementer, both
> reported rather than papered over. The gate error message read `"... 'floor' or
> 'zero_tolerance: true'"` while the test asserted `"exactly one of 'floor' or
> 'zero_tolerance'"` — the quote fell in a different place in each, so the
> `pytest.raises(match=...)` could never align. The message was fixed, not the test.
> And this task ships **14** tests, not the 15 stated earlier. A test was also added
> for a non-deterministic grader used *only* as a `positive_control`: the
> implementation always walked both the gated metric and its control, but nothing
> exercised the control path.

- [ ] **Step 1: Write the failing tests**

`tests/test_config.py`:

```python
import pytest

import onus.graders  # noqa: F401  - registers shipped graders
from onus.config import load_config
from onus.types import OnusConfigError

BASE = """
loader: yaml
loader_args:
  path: data/golden/items.yaml

graders:
  - name: doc_recall
    grader: retrieval_recall_at_k
    k: 5
  - name: route_match
    grader: expect_route

metrics:
  recall_at_5: {from: doc_recall, aggregate: mean}
  abstention_recall: {from: route_match, aggregate: recall, positive: abstained}

gates:
  recall_at_5: {floor: 0.85}
"""


def _write(tmp_path, text):
    path = tmp_path / "onus.yaml"
    path.write_text(text)
    return path


def test_loads_a_valid_config(tmp_path):
    cfg = load_config(_write(tmp_path, BASE))
    assert cfg.loader == "yaml"
    assert cfg.loader_args == {"path": "data/golden/items.yaml"}
    assert set(cfg.graders) == {"doc_recall", "route_match"}
    assert cfg.graders["doc_recall"].k == 5
    assert [m.name for m in cfg.metrics] == ["recall_at_5", "abstention_recall"]
    assert [g.metric for g in cfg.gates] == ["recall_at_5"]
    assert cfg.gates[0].floor == 0.85


def test_gate_on_unknown_metric_is_rejected(tmp_path):
    text = BASE + "  mrr: {floor: 0.7}\n"
    with pytest.raises(OnusConfigError, match="gate 'mrr' names no configured metric"):
        load_config(_write(tmp_path, text))


def test_metric_from_unknown_grader_is_rejected(tmp_path):
    text = BASE.replace("{from: doc_recall, aggregate: mean}", "{from: nope, aggregate: mean}")
    with pytest.raises(OnusConfigError, match="metric 'recall_at_5' reads from unknown grader 'nope'"):
        load_config(_write(tmp_path, text))


def test_duplicate_grader_label_is_rejected(tmp_path):
    text = BASE.replace(
        "  - name: route_match\n    grader: expect_route\n",
        "  - name: doc_recall\n    grader: expect_route\n",
    )
    with pytest.raises(OnusConfigError, match="duplicate grader label 'doc_recall'"):
        load_config(_write(tmp_path, text))


def test_gate_needs_exactly_one_of_floor_or_zero_tolerance(tmp_path):
    text = BASE.replace("  recall_at_5: {floor: 0.85}", "  recall_at_5: {}")
    with pytest.raises(OnusConfigError, match="exactly one of 'floor' or 'zero_tolerance'"):
        load_config(_write(tmp_path, text))


# --- invariant 3.1: a zero-tolerance gate must declare a positive control ---

ISOLATION = """
loader: yaml
loader_args: {path: data/golden/items.yaml}

graders:
  - name: leaks
    grader: zero_tolerance_count
    label: foreign_leaks
  - name: canary_control
    grader: zero_tolerance_count
    label: canary_found_in_own_scope
    expect_zero: false

metrics:
  isolation_leaks: {from: leaks, aggregate: sum}
  canary_control_rate: {from: canary_control, aggregate: rate}

gates:
  isolation_leaks:
    zero_tolerance: true
    positive_control: canary_control_rate
"""


def test_zero_tolerance_gate_with_positive_control_loads(tmp_path):
    cfg = load_config(_write(tmp_path, ISOLATION))
    gate = cfg.gates[0]
    assert gate.zero_tolerance is True
    assert gate.positive_control == "canary_control_rate"


def test_zero_tolerance_gate_without_positive_control_is_rejected(tmp_path):
    text = ISOLATION.replace("    positive_control: canary_control_rate\n", "")
    with pytest.raises(OnusConfigError, match="must name a 'positive_control'"):
        load_config(_write(tmp_path, text))


def test_positive_control_must_name_a_configured_metric(tmp_path):
    text = ISOLATION.replace("positive_control: canary_control_rate", "positive_control: nope")
    with pytest.raises(OnusConfigError, match="positive_control 'nope' names no configured metric"):
        load_config(_write(tmp_path, text))


def test_positive_control_may_not_be_the_gated_metric_itself(tmp_path):
    text = ISOLATION.replace("positive_control: canary_control_rate", "positive_control: isolation_leaks")
    with pytest.raises(OnusConfigError, match="cannot be its own positive_control"):
        load_config(_write(tmp_path, text))


def test_a_non_numeric_floor_is_rejected(tmp_path):
    """A bare ValueError from float() would escape the CLI's OnusError handler."""
    text = BASE.replace("{floor: 0.85}", "{floor: high}")
    with pytest.raises(OnusConfigError, match="is not a number"):
        load_config(_write(tmp_path, text))


def test_a_positive_control_on_a_floor_gate_is_rejected(tmp_path):
    """Silently ignoring it would leave the author believing they had a control."""
    text = BASE.replace(
        "  recall_at_5: {floor: 0.85}",
        "  recall_at_5: {floor: 0.85, positive_control: abstention_recall}",
    )
    with pytest.raises(OnusConfigError, match="not a zero-tolerance gate"):
        load_config(_write(tmp_path, text))


# --- invariant 3.2: only a deterministic grader may hold a blocking gate ---


def test_gate_on_a_nondeterministic_grader_is_rejected(tmp_path, monkeypatch):
    from dataclasses import dataclass
    from typing import ClassVar

    from onus.registry import GRADERS
    from onus.types import Item, Observation, Verdict

    @dataclass(frozen=True)
    class Judge:
        name: ClassVar[str] = "model_judge"
        reads: ClassVar[tuple[str, ...]] = ("answer_text",)
        deterministic: ClassVar[bool] = False

        def __call__(self, item: Item, obs: Observation) -> Verdict:
            return Verdict(self.name, item.id, 1.0, "vibes")

    monkeypatch.setitem(GRADERS, "model_judge", Judge)
    text = """
loader: yaml
loader_args: {path: x.yaml}
graders:
  - name: judged
    grader: model_judge
metrics:
  judged_quality: {from: judged, aggregate: mean}
gates:
  judged_quality: {floor: 0.8}
"""
    with pytest.raises(OnusConfigError, match="grader 'model_judge' is not deterministic"):
        load_config(_write(tmp_path, text))


def test_nondeterministic_grader_may_be_reported_without_a_gate(tmp_path, monkeypatch):
    from dataclasses import dataclass
    from typing import ClassVar

    from onus.registry import GRADERS
    from onus.types import Item, Observation, Verdict

    @dataclass(frozen=True)
    class Judge:
        name: ClassVar[str] = "model_judge"
        reads: ClassVar[tuple[str, ...]] = ("answer_text",)
        deterministic: ClassVar[bool] = False

        def __call__(self, item: Item, obs: Observation) -> Verdict:
            return Verdict(self.name, item.id, 1.0, "vibes")

    monkeypatch.setitem(GRADERS, "model_judge", Judge)
    text = """
loader: yaml
loader_args: {path: x.yaml}
graders:
  - name: judged
    grader: model_judge
  - name: doc_recall
    grader: retrieval_recall_at_k
metrics:
  judged_quality: {from: judged, aggregate: mean}
  recall_at_5: {from: doc_recall, aggregate: mean}
gates:
  recall_at_5: {floor: 0.85}
"""
    cfg = load_config(_write(tmp_path, text))
    assert "judged_quality" in {m.name for m in cfg.metrics}
    assert [g.metric for g in cfg.gates] == ["recall_at_5"]


def test_precision_metric_without_positive_is_rejected(tmp_path):
    text = BASE.replace(", positive: abstained", "")
    with pytest.raises(OnusConfigError, match="requires a 'positive'"):
        load_config(_write(tmp_path, text))
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run pytest tests/test_config.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'onus.config'`

- [ ] **Step 3: Write `src/onus/config.py`**

```python
"""onus.yaml parsing and validation.

This module is where the three invariants are enforced. All three fail at load
time, before any grading runs, because a harness that discovers its own
misconfiguration halfway through a run has already wasted the engineer's trust.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from onus.files import read_yaml
from onus.metrics import AGGREGATIONS
from onus.registry import build_grader
from onus.types import Grader, OnusConfigError

_NEEDS_POSITIVE = ("precision", "recall")


@dataclass(frozen=True)
class MetricSpec:
    name: str
    source: str
    aggregate: str
    positive: str | None = None


@dataclass(frozen=True)
class GateSpec:
    metric: str
    floor: float | None = None
    zero_tolerance: bool = False
    positive_control: str | None = None


@dataclass(frozen=True)
class Config:
    loader: str
    loader_args: Mapping[str, Any]
    graders: Mapping[str, Grader]
    metrics: tuple[MetricSpec, ...]
    gates: tuple[GateSpec, ...]


def _require_mapping(raw: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping):
        raise OnusConfigError(f"{where} must be a mapping, got {type(raw).__name__}")
    return raw


def _parse_graders(raw: Any) -> dict[str, Grader]:
    if not isinstance(raw, list) or not raw:
        raise OnusConfigError("'graders' must be a non-empty list")
    graders: dict[str, Grader] = {}
    for i, entry in enumerate(raw):
        if isinstance(entry, str):
            entry = {"grader": entry, "name": entry}
        entry = _require_mapping(entry, f"graders[{i}]")
        label = entry.get("name") or entry.get("grader")
        if not isinstance(label, str) or not label:
            raise OnusConfigError(f"graders[{i}] needs a 'name' or 'grader'")
        if label in graders:
            raise OnusConfigError(f"duplicate grader label {label!r}")
        spec = dict(entry)
        spec.setdefault("grader", label)
        graders[label] = build_grader(spec)
    return graders


def _parse_metrics(raw: Any, graders: Mapping[str, Grader]) -> tuple[MetricSpec, ...]:
    raw = _require_mapping(raw, "'metrics'")
    if not raw:
        raise OnusConfigError("'metrics' must not be empty")
    out: list[MetricSpec] = []
    for name, body in raw.items():
        body = _require_mapping(body, f"metric {name!r}")
        source = body.get("from")
        if source not in graders:
            raise OnusConfigError(
                f"metric {name!r} reads from unknown grader {source!r}; "
                f"configured graders: {sorted(graders)}"
            )
        aggregation = body.get("aggregate")
        if aggregation not in AGGREGATIONS:
            raise OnusConfigError(
                f"metric {name!r} has unknown aggregate {aggregation!r}; expected one of {AGGREGATIONS}"
            )
        positive = body.get("positive")
        if aggregation in _NEEDS_POSITIVE and not positive:
            raise OnusConfigError(
                f"metric {name!r} uses {aggregation!r} and so requires a 'positive' class"
            )
        out.append(MetricSpec(name=name, source=source, aggregate=aggregation, positive=positive))
    return tuple(out)


def _parse_gates(raw: Any, metrics: Mapping[str, MetricSpec]) -> tuple[GateSpec, ...]:
    raw = _require_mapping(raw or {}, "'gates'")
    out: list[GateSpec] = []
    for name, body in raw.items():
        body = _require_mapping(body, f"gate {name!r}")
        if name not in metrics:
            raise OnusConfigError(
                f"gate {name!r} names no configured metric; configured: {sorted(metrics)}"
            )
        floor = body.get("floor")
        zero_tolerance = bool(body.get("zero_tolerance", False))
        if (floor is None) == (not zero_tolerance):
            raise OnusConfigError(
                f"gate {name!r} needs exactly one of 'floor' or 'zero_tolerance' (set to true)"
            )
        if floor is not None:
            try:
                floor = float(floor)
            except (TypeError, ValueError) as exc:
                # A bare ValueError would escape the command line's OnusError handler.
                raise OnusConfigError(
                    f"gate {name!r}: floor {floor!r} is not a number"
                ) from exc
        control = body.get("positive_control")
        if zero_tolerance:
            # Invariant 3.1 — a gate that can pass by doing nothing is not a gate.
            if not control:
                raise OnusConfigError(
                    f"zero-tolerance gate {name!r} must name a 'positive_control' metric "
                    "proving the check was live; a count of zero is otherwise "
                    "indistinguishable from a check that never ran"
                )
            if control == name:
                raise OnusConfigError(f"gate {name!r} cannot be its own positive_control")
            if control not in metrics:
                raise OnusConfigError(
                    f"gate {name!r}: positive_control {control!r} names no configured metric"
                )
        elif control:
            # Silently ignoring it would leave the author believing they had a
            # control. Only a zero-tolerance gate can pass by doing nothing, so
            # only a zero-tolerance gate has anything for a control to prove.
            raise OnusConfigError(
                f"gate {name!r} sets 'positive_control' but is not a zero-tolerance gate; "
                "a floor gate cannot pass vacuously, so a control would prove nothing"
            )
        out.append(
            GateSpec(
                metric=name,
                floor=floor,
                zero_tolerance=zero_tolerance,
                positive_control=control,
            )
        )
    return tuple(out)


def _check_determinism(
    gates: tuple[GateSpec, ...], metrics: Mapping[str, MetricSpec], graders: Mapping[str, Grader]
) -> None:
    """Invariant 3.2 — only a deterministic grader may hold a blocking gate."""
    for gate in gates:
        for metric_name in filter(None, (gate.metric, gate.positive_control)):
            grader = graders[metrics[metric_name].source]
            if not grader.deterministic:
                raise OnusConfigError(
                    f"gate {gate.metric!r} depends on metric {metric_name!r}, whose "
                    f"grader {grader.name!r} is not deterministic. Non-deterministic "
                    "graders may be reported but never gated: a build that fails for a "
                    "reason it cannot reproduce stops being believed."
                )


def load_config(path: str | Path) -> Config:
    raw = _require_mapping(read_yaml(path, "config"), f"{path}")
    loader = raw.get("loader")
    if not isinstance(loader, str) or not loader:
        raise OnusConfigError("'loader' must be a registered loader name")
    loader_args = dict(_require_mapping(raw.get("loader_args", {}), "'loader_args'"))
    graders = _parse_graders(raw.get("graders"))
    metrics = _parse_metrics(raw.get("metrics"), graders)
    by_name = {m.name: m for m in metrics}
    gates = _parse_gates(raw.get("gates"), by_name)
    _check_determinism(gates, by_name, graders)
    return Config(
        loader=loader, loader_args=loader_args, graders=graders, metrics=metrics, gates=gates
    )
```

- [ ] **Step 4: Run to verify it passes**

Run: `uv run pytest tests/test_config.py -v`
Expected: PASS, 15 tests (14 from this step plus the positive-control determinism test added in review)

- [ ] **Step 5: Commit**

```bash
git add src/onus/config.py tests/test_config.py
git commit -m "feat: config loading enforcing the positive-control and determinism invariants"
```

---

## Task 14: Grade orchestration

**Files:**
- Create: `src/onus/grade.py`
- Test: `tests/test_grade.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_grade.py`:

```python
import pytest

import onus.graders  # noqa: F401
from onus.config import Config, GateSpec, MetricSpec
from onus.grade import grade, load_trace
from onus.graders.retrieval import RecallAtK
from onus.types import Item, Unevaluable


def test_load_trace_keys_observations_by_item_id(tmp_path):
    path = tmp_path / "onus-trace.jsonl"
    path.write_text(
        '{"item_id": "a", "retrieved_ids": ["x"]}\n'
        "\n"
        '{"item_id": "b", "retrieved_ids": []}\n'
    )
    obs = load_trace(path)
    assert set(obs) == {"a", "b"}
    assert obs["a"].data == {"retrieved_ids": ["x"]}


def test_load_trace_rejects_a_line_without_item_id(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text('{"retrieved_ids": []}\n')
    with pytest.raises(Unevaluable, match="item_id"):
        load_trace(path)


def test_load_trace_rejects_duplicate_item_ids(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text('{"item_id": "a"}\n{"item_id": "a"}\n')
    with pytest.raises(Unevaluable, match="duplicate"):
        load_trace(path)


def _config():
    return Config(
        loader="yaml",
        loader_args={},
        graders={"doc_recall": RecallAtK(k=5)},
        metrics=(MetricSpec("recall_at_5", "doc_recall", "mean"),),
        gates=(GateSpec("recall_at_5", floor=0.75),),
    )


def _obs_map(tmp_path, lines):
    path = tmp_path / "t.jsonl"
    path.write_text("".join(lines))
    return load_trace(path)


def test_grade_passes_a_gate_that_is_met(tmp_path):
    items = [Item(id="a", expect={"doc_ids": ["x"]})]
    obs = _obs_map(tmp_path, ['{"item_id": "a", "retrieved_ids": ["x"]}\n'])
    report = grade(_config(), items, obs)
    assert report.metrics == {"recall_at_5": 1.0}
    assert report.gate_failures == ()
    assert report.passed is True


def test_grade_fails_a_gate_that_is_missed(tmp_path):
    items = [Item(id="a", expect={"doc_ids": ["x", "y"]})]
    obs = _obs_map(tmp_path, ['{"item_id": "a", "retrieved_ids": ["x"]}\n'])
    report = grade(_config(), items, obs)
    assert report.metrics["recall_at_5"] == 0.5
    assert len(report.gate_failures) == 1
    assert "recall_at_5" in report.gate_failures[0]
    assert "0.500" in report.gate_failures[0]
    assert report.passed is False


def test_grade_raises_unevaluable_when_an_item_has_no_trace_line(tmp_path):
    items = [Item(id="a", expect={"doc_ids": ["x"]})]
    obs = _obs_map(tmp_path, ['{"item_id": "b", "retrieved_ids": ["x"]}\n'])
    with pytest.raises(Unevaluable) as exc:
        grade(_config(), items, obs)
    assert exc.value.item_id == "a"


def test_grade_records_a_verdict_per_item_per_grader(tmp_path):
    items = [Item(id="a", expect={"doc_ids": ["x"]}), Item(id="b", expect={"doc_ids": []})]
    obs = _obs_map(
        tmp_path,
        ['{"item_id": "a", "retrieved_ids": ["x"]}\n', '{"item_id": "b", "retrieved_ids": []}\n'],
    )
    report = grade(_config(), items, obs)
    assert len(report.verdicts) == 2
    assert report.counts["doc_recall"] == {"pass": 1, "fail": 0, "skip": 1}


def test_grade_fails_a_zero_tolerance_gate_on_a_nonzero_count(tmp_path):
    from onus.graders.counts import ZeroToleranceCount

    config = Config(
        loader="yaml",
        loader_args={},
        graders={
            "leaks": ZeroToleranceCount(label="foreign_leaks"),
            "control": ZeroToleranceCount(label="canary_ok", expect_zero=False),
        },
        metrics=(
            MetricSpec("isolation_leaks", "leaks", "sum"),
            MetricSpec("canary_control_rate", "control", "rate"),
        ),
        gates=(
            GateSpec("isolation_leaks", zero_tolerance=True, positive_control="canary_control_rate"),
        ),
    )
    items = [Item(id="a", expect={})]
    obs = _obs_map(
        tmp_path, ['{"item_id": "a", "labels": {"foreign_leaks": 2, "canary_ok": true}}\n']
    )
    report = grade(config, items, obs)
    assert report.metrics["isolation_leaks"] == 2.0
    assert any("isolation_leaks" in f for f in report.gate_failures)


def test_grade_fails_when_the_positive_control_is_not_perfect(tmp_path):
    """Zero leaks means nothing if the canaries were never findable to begin with."""
    from onus.graders.counts import ZeroToleranceCount

    config = Config(
        loader="yaml",
        loader_args={},
        graders={
            "leaks": ZeroToleranceCount(label="foreign_leaks"),
            "control": ZeroToleranceCount(label="canary_ok", expect_zero=False),
        },
        metrics=(
            MetricSpec("isolation_leaks", "leaks", "sum"),
            MetricSpec("canary_control_rate", "control", "rate"),
        ),
        gates=(
            GateSpec("isolation_leaks", zero_tolerance=True, positive_control="canary_control_rate"),
        ),
    )
    items = [Item(id="a", expect={})]
    obs = _obs_map(
        tmp_path, ['{"item_id": "a", "labels": {"foreign_leaks": 0, "canary_ok": false}}\n']
    )
    report = grade(config, items, obs)
    assert report.metrics["isolation_leaks"] == 0.0
    assert any("positive control" in f for f in report.gate_failures)
    assert report.passed is False


def test_grade_honours_tag_selection(tmp_path):
    items = [
        Item(id="a", expect={"doc_ids": ["x"]}, tags=("retrieval",)),
        Item(id="b", expect={"doc_ids": ["x"]}, tags=("abstention",)),
    ]
    obs = _obs_map(
        tmp_path,
        ['{"item_id": "a", "retrieved_ids": ["x"]}\n', '{"item_id": "b", "retrieved_ids": []}\n'],
    )
    report = grade(_config(), items, obs, only=("retrieval",))
    assert report.metrics["recall_at_5"] == 1.0
    assert len(report.verdicts) == 1


def test_grade_honours_limit(tmp_path):
    items = [Item(id=f"i{n}", expect={"doc_ids": ["x"]}) for n in range(4)]
    obs = _obs_map(
        tmp_path, [f'{{"item_id": "i{n}", "retrieved_ids": ["x"]}}\n' for n in range(4)]
    )
    report = grade(_config(), items, obs, limit=2)
    assert len(report.verdicts) == 2


def test_grade_records_a_pipeline_error_as_a_failure_not_a_crash(tmp_path):
    items = [Item(id="a", expect={"doc_ids": ["x"]})]
    obs = _obs_map(tmp_path, ['{"item_id": "a", "error": "pipeline raised TimeoutError"}\n'])
    report = grade(_config(), items, obs)
    assert report.metrics["recall_at_5"] == 0.0
    assert "TimeoutError" in report.verdicts[0].detail
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run pytest tests/test_grade.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'onus.grade'`

- [ ] **Step 3: Write `src/onus/grade.py`**

```python
"""Orchestration: items plus a trace file in, a graded report out.

This module never imports the system under test. That is the whole point of the
file contract: Onus's own tests run on fixtures, and a consumer written in any
language can produce a trace.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

from onus.config import Config
from onus.files import read_text
from onus.metrics import aggregate
from onus.types import EmptyMetric, Item, Observation, Unevaluable, Verdict


@dataclass(frozen=True)
class GradeReport:
    metrics: Mapping[str, float | None]
    gate_failures: tuple[str, ...]
    verdicts: tuple[Verdict, ...]
    counts: Mapping[str, Mapping[str, int]]
    n_items: int = 0
    errors: tuple[str, ...] = field(default_factory=tuple)
    undefined: Mapping[str, str] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return not self.gate_failures


def load_trace(path: str | Path) -> dict[str, Observation]:
    """Read onus-trace.jsonl into observations keyed by item id."""
    path = Path(path)
    out: dict[str, Observation] = {}
    for lineno, line in enumerate(read_text(path, "trace file").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise Unevaluable.malformed_trace(
                f"{path}: line {lineno} is not valid JSON: {exc}"
            ) from exc
        item_id = record.pop("item_id", None)
        if not isinstance(item_id, str) or not item_id:
            raise Unevaluable.malformed_trace(f"{path}: line {lineno} has no 'item_id'")
        if item_id in out:
            raise Unevaluable.malformed_trace(
                f"{path}: line {lineno} duplicates item_id {item_id!r}"
            )
        out[item_id] = Observation(item_id=item_id, data=record)
    return out


def _select(items: Sequence[Item], only: tuple[str, ...] | None, limit: int | None) -> list[Item]:
    chosen = [i for i in items if not only or set(i.tags) & set(only)]
    return chosen[:limit] if limit is not None else chosen


def grade(
    config: Config,
    items: Sequence[Item],
    observations: Mapping[str, Observation],
    only: tuple[str, ...] | None = None,
    limit: int | None = None,
) -> GradeReport:
    selected = _select(list(items), only, limit)
    verdicts: list[Verdict] = []
    by_label: dict[str, list[Verdict]] = {label: [] for label in config.graders}
    errors: list[str] = []

    for item in selected:
        obs = observations.get(item.id)
        if obs is None:
            raise Unevaluable(item.id, "grade", "no trace line for this item")
        recorded_error = obs.data.get("error")
        for label, grader in config.graders.items():
            if recorded_error:
                # A crashed pipeline is a failure, not an absence. Scoring it as a
                # skip would shrink the denominator and flatter the system.
                verdict = Verdict(grader.name, item.id, 0.0, f"system error: {recorded_error}")
                if item.id not in errors:
                    errors.append(item.id)
            else:
                verdict = grader(item, obs)
            verdicts.append(verdict)
            by_label[label].append(verdict)

    # Every metric is computed before any gate is judged. An undefined metric must
    # not abort the run: if a system stops abstaining, `abstention_precision` has no
    # predicted positives, and raising there would hide the far more informative
    # `abstention_recall` collapse behind an "empty denominator" message — and would
    # report a quality regression with the exit code reserved for misconfiguration.
    metrics: dict[str, float | None] = {}
    undefined: dict[str, str] = {}
    for spec in config.metrics:
        try:
            metrics[spec.name] = aggregate(
                spec.name, spec.aggregate, by_label[spec.source], positive=spec.positive
            )
        except EmptyMetric as exc:
            metrics[spec.name] = None
            undefined[spec.name] = exc.reason

    failures: list[str] = []
    for gate in config.gates:
        value = metrics[gate.metric]
        if value is None:
            # A gate over an undefined metric fails. It is not satisfied, and
            # treating "no data" as a pass is exactly the vacuous green this
            # library exists to prevent.
            failures.append(f"{gate.metric}: undefined — {undefined[gate.metric]}")
            continue
        if gate.zero_tolerance:
            if value != 0.0:
                failures.append(f"{gate.metric}: {value:g} is not zero (zero-tolerance gate)")
            control = metrics[gate.positive_control]
            if control is None:
                failures.append(
                    f"{gate.metric}: positive control {gate.positive_control} is "
                    f"undefined — {undefined[gate.positive_control]}"
                )
                continue
            if control < 1.0:
                failures.append(
                    f"{gate.metric}: positive control {gate.positive_control} is "
                    f"{control:.3f}, not 1.000 — the check did not run cleanly, so a "
                    "zero count proves nothing"
                )
        elif value < gate.floor:
            failures.append(f"{gate.metric}: {value:.3f} below floor {gate.floor:.3f}")

    counts = {
        label: {
            "pass": sum(1 for v in vs if v.status == "pass"),
            "fail": sum(1 for v in vs if v.status == "fail"),
            "skip": sum(1 for v in vs if v.status == "skip"),
        }
        for label, vs in by_label.items()
    }

    return GradeReport(
        metrics=metrics,
        gate_failures=tuple(failures),
        verdicts=tuple(verdicts),
        counts=counts,
        n_items=len(selected),
        errors=tuple(errors),
        undefined=undefined,
    )
```

- [ ] **Step 4: Run to verify it passes**

Run: `uv run pytest tests/test_grade.py -v`
Expected: PASS, 13 tests

- [ ] **Step 5: Commit**

```bash
git add src/onus/grade.py tests/test_grade.py
git commit -m "feat: grade orchestration with positive-control enforcement at gate time"
```

---

## Task 15: Reporting

**Files:**
- Create: `src/onus/report.py`
- Modify: `src/onus/files.py`
- Test: `tests/test_report.py`, `tests/test_files.py`

- [ ] **Step 0: Add `ensure_dir` to `src/onus/files.py`**

This is the first task that writes files. `out_dir.mkdir(parents=True, exist_ok=True)`
raises `OSError` on a read-only parent, or `FileExistsError` when the path exists as a
file rather than a directory — neither is an `OnusError`, so a bad `--out` would crash
with a traceback instead of exiting cleanly. Append to `src/onus/files.py`:

```python
def ensure_dir(path: str | Path, what: str) -> Path:
    """Create a directory if needed, or raise OnusConfigError. Returns the path."""
    path = Path(path)
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise OnusConfigError(f"{path}: cannot create {what}: {exc}") from exc
    return path
```

Add to `tests/test_files.py`:

```python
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
```

and extend that module's import line to `from onus.files import ensure_dir, read_text, read_yaml`.

Run `uv run pytest tests/test_files.py -v` — expect 8 passing.

- [ ] **Step 1: Write the failing report tests**

`tests/test_report.py`:

```python
import json

from onus.config import Config, GateSpec, MetricSpec
from onus.grade import GradeReport
from onus.report import MAX_SUMMARY_FAILURES, append_history, badge_payload, write_all
from onus.types import Verdict


def _config():
    return Config(
        loader="yaml",
        loader_args={},
        graders={},
        metrics=(MetricSpec("recall_at_5", "doc_recall", "mean"),),
        gates=(GateSpec("recall_at_5", floor=0.85),),
    )


def _report(metrics=None, failures=(), verdicts=()):
    return GradeReport(
        metrics=metrics or {"recall_at_5": 0.5},
        gate_failures=tuple(failures),
        verdicts=tuple(verdicts),
        counts={"doc_recall": {"pass": 1, "fail": 1, "skip": 0}},
        n_items=2,
    )


def test_badge_green_at_or_above_threshold():
    assert badge_payload("recall_at_5", 0.9, 0.85)["color"] == "brightgreen"


def test_badge_orange_just_below_threshold():
    assert badge_payload("recall_at_5", 0.81, 0.85)["color"] == "orange"


def test_badge_red_well_below_threshold():
    assert badge_payload("recall_at_5", 0.4, 0.85)["color"] == "red"


def test_badge_payload_shape():
    payload = badge_payload("recall_at_5", 0.9, 0.85)
    assert payload["schemaVersion"] == 1
    assert payload["label"] == "onus: recall_at_5"
    assert payload["message"] == "90%"


def test_zero_tolerance_badge_is_a_count_not_a_percentage():
    payload = badge_payload("isolation_leaks", 3.0, None, zero_tolerance=True)
    assert payload["message"] == "3"
    assert payload["color"] == "red"
    assert badge_payload("isolation_leaks", 0.0, None, zero_tolerance=True)["color"] == "brightgreen"


def test_write_all_produces_every_artifact(tmp_path):
    write_all(_report(), _config(), tmp_path)
    results = json.loads((tmp_path / "results.json").read_text())
    assert results["metrics"]["recall_at_5"] == 0.5
    assert results["passed"] is False or results["passed"] is True
    assert (tmp_path / "summary.md").exists()
    assert (tmp_path / "badges" / "recall_at_5.json").exists()
    assert (tmp_path / "history.jsonl").exists()


def test_summary_names_each_gate_and_its_floor(tmp_path):
    write_all(_report(failures=["recall_at_5: 0.500 below floor 0.850"]), _config(), tmp_path)
    text = (tmp_path / "summary.md").read_text()
    assert "recall_at_5" in text
    assert "0.850" in text or "85%" in text
    assert "below floor" in text


def test_summary_lists_failing_items_with_reasons(tmp_path):
    verdicts = [Verdict("doc_recall", "G-007", 0.0, "0/1 expected docs in top-5; missing ['enc-policy']")]
    write_all(_report(verdicts=verdicts), _config(), tmp_path)
    text = (tmp_path / "summary.md").read_text()
    assert "G-007" in text
    assert "enc-policy" in text


def test_summary_caps_the_failing_item_table(tmp_path):
    verdicts = [Verdict("doc_recall", f"G-{n:03d}", 0.0, "missed") for n in range(MAX_SUMMARY_FAILURES + 5)]
    write_all(_report(verdicts=verdicts), _config(), tmp_path)
    text = (tmp_path / "summary.md").read_text()
    assert "5 more in results.json" in text


def test_summary_escapes_pipes_so_the_table_survives(tmp_path):
    verdicts = [Verdict("doc_recall", "G-001", 0.0, "found a|b|c")]
    write_all(_report(verdicts=verdicts), _config(), tmp_path)
    assert r"a\|b\|c" in (tmp_path / "summary.md").read_text()


def test_summary_omits_the_failing_table_when_everything_passed(tmp_path):
    verdicts = [Verdict("doc_recall", "G-001", 1.0, "ok")]
    write_all(_report(metrics={"recall_at_5": 1.0}, verdicts=verdicts), _config(), tmp_path)
    assert "Failing items" not in (tmp_path / "summary.md").read_text()


def test_summary_renders_an_undefined_metric_as_a_word_not_a_number(tmp_path):
    """Formatting None with :.3f would raise; printing 0.000 would be a lie."""
    report = GradeReport(
        metrics={"recall_at_5": None},
        gate_failures=("recall_at_5: undefined — no verdict predicted 'abstained'",),
        verdicts=(),
        counts={},
        n_items=2,
        undefined={"recall_at_5": "no verdict predicted 'abstained'"},
    )
    write_all(report, _config(), tmp_path)
    text = (tmp_path / "summary.md").read_text()
    assert "undefined" in text
    assert "no verdict predicted" in text
    badge = json.loads((tmp_path / "badges" / "recall_at_5.json").read_text())
    assert badge["message"] == "undefined"
    assert badge["color"] == "red"
    assert json.loads((tmp_path / "results.json").read_text())["metrics"]["recall_at_5"] is None


def test_history_appends_rather_than_overwrites(tmp_path):
    append_history(_report(), tmp_path, ran_at="2026-08-19T00:00:00+00:00")
    append_history(_report(), tmp_path, ran_at="2026-08-19T01:00:00+00:00")
    lines = (tmp_path / "history.jsonl").read_text().strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["ran_at"] == "2026-08-19T00:00:00+00:00"
    assert json.loads(lines[1])["metrics"]["recall_at_5"] == 0.5
```

- [ ] **Step 2: Run to verify they fail**

Run: `uv run pytest tests/test_report.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'onus.report'`

- [ ] **Step 3: Write `src/onus/report.py`**

```python
"""Report artifacts: results.json, a CI summary, shields.io badges, and history.

Badge colours are computed from the same thresholds the gates use, so a badge can
never disagree with the build it accompanies.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from onus.config import Config
from onus.files import ensure_dir
from onus.grade import GradeReport

MAX_SUMMARY_FAILURES = 25
_ORANGE_BAND = 0.05


def badge_payload(
    name: str, value: float, threshold: float | None, zero_tolerance: bool = False
) -> dict:
    if zero_tolerance:
        return {
            "schemaVersion": 1,
            "label": f"onus: {name}",
            "message": f"{value:g}",
            "color": "brightgreen" if value == 0.0 else "red",
        }
    assert threshold is not None, "a non-zero-tolerance badge needs a threshold"
    if value >= threshold:
        color = "brightgreen"
    elif value >= threshold - _ORANGE_BAND:
        color = "orange"
    else:
        color = "red"
    return {
        "schemaVersion": 1,
        "label": f"onus: {name}",
        "message": f"{round(value * 100)}%",
        "color": color,
    }


def write_results(report: GradeReport, out_dir: Path) -> Path:
    ensure_dir(out_dir, "output directory")
    path = out_dir / "results.json"
    path.write_text(
        json.dumps(
            {
                "passed": report.passed,
                "n_items": report.n_items,
                "metrics": dict(report.metrics),
                "undefined": dict(report.undefined),
                "gate_failures": list(report.gate_failures),
                "counts": {k: dict(v) for k, v in report.counts.items()},
                "system_errors": list(report.errors),
                "verdicts": [
                    {
                        "grader": v.grader,
                        "item_id": v.item_id,
                        "status": v.status,
                        "score": v.score,
                        "value": v.value,
                        "detail": v.detail,
                        "labels": dict(v.labels),
                    }
                    for v in report.verdicts
                ],
            },
            indent=2,
        )
        + "\n"
    )
    return path


def write_summary(report: GradeReport, config: Config, out_dir: Path) -> Path:
    ensure_dir(out_dir, "output directory")
    gates = {g.metric: g for g in config.gates}
    lines = ["# Onus results", "", "| Metric | Value | Gate |", "|---|---|---|"]
    for spec in config.metrics:
        value = report.metrics[spec.name]
        gate = gates.get(spec.name)
        if gate is None:
            gate_text = "reported only"
        elif gate.zero_tolerance:
            gate_text = "must be 0"
        else:
            gate_text = f"floor {gate.floor:.3f}"
        # An undefined metric renders as a word, not a number. Formatting None with
        # `:.3f` would raise, and printing 0.000 would be a lie about what happened.
        shown = "undefined" if value is None else f"{value:.3f}"
        lines.append(f"| {spec.name} | {shown} | {gate_text} |")

    lines += ["", "**Gates:** " + ("all green" if report.passed else "FAILED"), ""]
    if report.gate_failures:
        lines += [f"- {f}" for f in report.gate_failures] + [""]
    if report.undefined:
        lines += ["**Undefined metrics:**"] + [
            f"- {name}: {reason}" for name, reason in sorted(report.undefined.items())
        ] + [""]
    if report.errors:
        lines += [f"**System errors on {len(report.errors)} item(s):** "
                  + ", ".join(report.errors[:10]), ""]

    failing = [v for v in report.verdicts if v.status == "fail"]
    if failing:
        shown = failing[:MAX_SUMMARY_FAILURES]
        lines += [f"## Failing items ({len(failing)})", "", "| Grader | Item | Detail |", "|---|---|---|"]
        lines += [
            f"| {v.grader} | {v.item_id} | {v.detail.replace('|', chr(92) + '|')} |" for v in shown
        ]
        if len(failing) > len(shown):
            lines.append(f"| … | _{len(failing) - len(shown)} more in results.json_ | |")
        lines.append("")

    path = out_dir / "summary.md"
    path.write_text("\n".join(lines))
    return path


def write_badges(report: GradeReport, config: Config, out_dir: Path) -> list[Path]:
    badge_dir = ensure_dir(out_dir / "badges", "badge directory")
    written: list[Path] = []
    for gate in config.gates:
        value = report.metrics[gate.metric]
        if value is None:
            payload = {
                "schemaVersion": 1,
                "label": f"onus: {gate.metric}",
                "message": "undefined",
                "color": "red",
            }
        else:
            payload = badge_payload(
                gate.metric, value, gate.floor, zero_tolerance=gate.zero_tolerance
            )
        path = badge_dir / f"{gate.metric}.json"
        path.write_text(json.dumps(payload) + "\n")
        written.append(path)
    return written


def append_history(report: GradeReport, out_dir: Path, ran_at: str | None = None) -> Path:
    ensure_dir(out_dir, "output directory")
    path = out_dir / "history.jsonl"
    row = {
        "ran_at": ran_at or datetime.now(UTC).isoformat(timespec="seconds"),
        "passed": report.passed,
        "n_items": report.n_items,
        "metrics": dict(report.metrics),
    }
    with path.open("a") as fh:
        fh.write(json.dumps(row) + "\n")
    return path


def write_all(report: GradeReport, config: Config, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    write_results(report, out_dir)
    write_summary(report, config, out_dir)
    write_badges(report, config, out_dir)
    append_history(report, out_dir)
```

- [ ] **Step 4: Run to verify they pass**

Run: `uv run pytest tests/test_report.py -v`
Expected: PASS, 13 tests

- [ ] **Step 5: Commit**

```bash
git add src/onus/report.py src/onus/files.py tests/test_report.py tests/test_files.py
git commit -m "feat: results, summary, badges, and history reporting"
```

---

## Task 16: Command line

**Files:**
- Create: `src/onus/cli.py`
- Test: `tests/test_cli.py`, `tests/fixtures/items.yaml`, `tests/fixtures/trace.jsonl`, `tests/fixtures/onus.yaml`

- [ ] **Step 1: Write the fixtures**

`tests/fixtures/items.yaml`:

```yaml
items:
  - id: G-001
    tags: [retrieval]
    expect:
      doc_ids: [enc-policy]
      route: auto_answered
  - id: G-002
    tags: [abstention]
    expect:
      route: abstained
```

`tests/fixtures/trace.jsonl`:

```
{"item_id": "G-001", "retrieved_ids": ["enc-policy", "other"], "route": "auto_answered"}
{"item_id": "G-002", "retrieved_ids": [], "route": "abstained"}
```

`tests/fixtures/onus.yaml`:

```yaml
loader: yaml
loader_args:
  path: tests/fixtures/items.yaml

graders:
  - name: doc_recall
    grader: retrieval_recall_at_k
    k: 5
  - name: route_match
    grader: expect_route

metrics:
  recall_at_5:       {from: doc_recall,  aggregate: mean}
  route_accuracy:    {from: route_match, aggregate: rate}
  abstention_recall: {from: route_match, aggregate: recall, positive: abstained}

gates:
  recall_at_5:       {floor: 0.85}
  abstention_recall: {floor: 1.00}
```

- [ ] **Step 2: Write the failing tests**

`tests/test_cli.py`:

```python
import json
from pathlib import Path

import pytest

from onus.cli import main

FIXTURES = Path("tests/fixtures")


def _args(tmp_path, *extra):
    return [
        "grade",
        "--config", str(FIXTURES / "onus.yaml"),
        "--trace", str(FIXTURES / "trace.jsonl"),
        "--out", str(tmp_path),
        *extra,
    ]


def test_grade_exits_zero_when_all_gates_pass(tmp_path, capsys):
    assert main(_args(tmp_path)) == 0
    assert "all green" in capsys.readouterr().out


def test_grade_writes_all_artifacts(tmp_path):
    main(_args(tmp_path))
    assert json.loads((tmp_path / "results.json").read_text())["passed"] is True
    assert (tmp_path / "summary.md").exists()
    assert (tmp_path / "badges" / "recall_at_5.json").exists()
    assert (tmp_path / "history.jsonl").exists()


def test_grade_exits_one_on_a_gate_failure(tmp_path):
    bad_trace = tmp_path / "bad.jsonl"
    bad_trace.write_text(
        '{"item_id": "G-001", "retrieved_ids": [], "route": "auto_answered"}\n'
        '{"item_id": "G-002", "retrieved_ids": [], "route": "abstained"}\n'
    )
    code = main([
        "grade",
        "--config", str(FIXTURES / "onus.yaml"),
        "--trace", str(bad_trace),
        "--out", str(tmp_path / "out"),
    ])
    assert code == 1


def test_grade_exits_two_on_a_bad_loader_arg(tmp_path):
    """A typo'd loader_args key is a TypeError from the call, not an OnusError."""
    cfg = tmp_path / "typo.yaml"
    cfg.write_text(
        (FIXTURES / "onus.yaml").read_text().replace(
            "  path: tests/fixtures/items.yaml", "  pathh: tests/fixtures/items.yaml"
        )
    )
    code = main([
        "grade",
        "--config", str(cfg),
        "--trace", str(FIXTURES / "trace.jsonl"),
        "--out", str(tmp_path / "out"),
    ])
    assert code == 2


def test_grade_exits_two_on_a_config_error(tmp_path):
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text("loader: yaml\nloader_args: {}\ngraders: []\nmetrics: {}\ngates: {}\n")
    code = main([
        "grade",
        "--config", str(bad_cfg),
        "--trace", str(FIXTURES / "trace.jsonl"),
        "--out", str(tmp_path / "out"),
    ])
    assert code == 2


def test_grade_exits_two_when_the_trace_omits_a_required_key(tmp_path, capsys):
    thin = tmp_path / "thin.jsonl"
    thin.write_text('{"item_id": "G-001", "route": "auto_answered"}\n{"item_id": "G-002", "route": "abstained"}\n')
    code = main([
        "grade",
        "--config", str(FIXTURES / "onus.yaml"),
        "--trace", str(thin),
        "--out", str(tmp_path / "out"),
    ])
    assert code == 2
    assert "retrieved_ids" in capsys.readouterr().err


def test_no_gates_flag_reports_without_enforcing(tmp_path):
    bad_trace = tmp_path / "bad.jsonl"
    bad_trace.write_text(
        '{"item_id": "G-001", "retrieved_ids": [], "route": "auto_answered"}\n'
        '{"item_id": "G-002", "retrieved_ids": [], "route": "abstained"}\n'
    )
    code = main([
        "grade",
        "--config", str(FIXTURES / "onus.yaml"),
        "--trace", str(bad_trace),
        "--out", str(tmp_path / "out"),
        "--no-gates",
    ])
    assert code == 0


def test_only_and_limit_flags_narrow_the_run(tmp_path):
    main(_args(tmp_path, "--only", "retrieval"))
    results = json.loads((tmp_path / "results.json").read_text())
    assert results["n_items"] == 1


def test_explain_prints_one_item_with_its_reasons(tmp_path, capsys):
    code = main([
        "explain", "G-001",
        "--config", str(FIXTURES / "onus.yaml"),
        "--trace", str(FIXTURES / "trace.jsonl"),
    ])
    out = capsys.readouterr().out
    assert code == 0
    assert "G-001" in out
    assert "doc_recall" in out
    assert "enc-policy" in out


def test_explain_unknown_item_exits_two(tmp_path, capsys):
    code = main([
        "explain", "NOPE",
        "--config", str(FIXTURES / "onus.yaml"),
        "--trace", str(FIXTURES / "trace.jsonl"),
    ])
    assert code == 2
    assert "NOPE" in capsys.readouterr().err


def test_badges_subcommand_rewrites_badges_from_results(tmp_path):
    main(_args(tmp_path))
    (tmp_path / "badges" / "recall_at_5.json").unlink()
    code = main([
        "badges",
        "--config", str(FIXTURES / "onus.yaml"),
        "--results", str(tmp_path / "results.json"),
        "--out", str(tmp_path),
    ])
    assert code == 0
    assert (tmp_path / "badges" / "recall_at_5.json").exists()
```

- [ ] **Step 3: Run to verify it fails**

Run: `uv run pytest tests/test_cli.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'onus.cli'`

- [ ] **Step 4: Write `src/onus/cli.py`**

```python
"""Command line. Exit codes are part of the contract:

    0  every gate passed
    1  a gate failed — a quality regression
    2  a configuration or evaluability error — the harness could not judge

CI must be able to tell "your change made it worse" apart from "the harness is
misconfigured", so those never share an exit code.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import onus.graders  # noqa: F401  - registers shipped graders, loaders, tokenizers
from onus.config import Config, load_config
from onus.files import ensure_dir, read_text
from onus.grade import GradeReport, grade, load_trace
from onus.registry import get_loader
from onus.report import badge_payload, write_all
from onus.types import Item, OnusConfigError, OnusError

EXIT_OK, EXIT_GATE_FAILED, EXIT_BROKEN = 0, 1, 2


def _load_items(config: Config) -> list[Item]:
    loader = get_loader(config.loader)
    try:
        return list(loader(**config.loader_args))
    except TypeError as exc:
        # A typo'd key in `loader_args` — `pathh` for `path` — is a TypeError from
        # the call itself, which `except OnusError` would not catch. Note this
        # cannot mask a TypeError raised *inside* a loader, because both shipped
        # loaders raise OnusConfigError for every malformed-input case.
        raise OnusConfigError(
            f"loader {config.loader!r} rejected loader_args "
            f"{sorted(config.loader_args)}: {exc}"
        ) from exc


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="onus", description="The burden of proof is on the answer.")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", type=Path, default=Path("onus.yaml"))
        p.add_argument("--trace", type=Path, default=Path("onus-trace.jsonl"))

    g = sub.add_parser("grade", help="grade a trace against the golden set and enforce gates")
    add_common(g)
    g.add_argument("--out", type=Path, default=Path("onus-out"))
    g.add_argument("--only", type=str, default=None, help="comma-separated item tags")
    g.add_argument("--limit", type=int, default=None, help="max items (smoke runs)")
    g.add_argument("--no-gates", action="store_true", help="report without enforcing; always exit 0")

    e = sub.add_parser("explain", help="print one item's verdicts and the values behind them")
    add_common(e)
    e.add_argument("item_id")

    b = sub.add_parser("badges", help="rewrite badges from an existing results.json")
    b.add_argument("--config", type=Path, default=Path("onus.yaml"))
    b.add_argument("--results", type=Path, default=Path("onus-out/results.json"))
    b.add_argument("--out", type=Path, default=Path("onus-out"))

    return parser


def _run_grade(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    items = _load_items(config)
    observations = load_trace(args.trace)
    only = tuple(args.only.split(",")) if args.only else None
    report: GradeReport = grade(config, items, observations, only=only, limit=args.limit)
    write_all(report, config, args.out)
    print((Path(args.out) / "summary.md").read_text())
    if args.no_gates:
        return EXIT_OK
    return EXIT_GATE_FAILED if report.gate_failures else EXIT_OK


def _run_explain(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    items = {i.id: i for i in _load_items(config)}
    if args.item_id not in items:
        print(f"onus: no item {args.item_id!r} in the golden set", file=sys.stderr)
        return EXIT_BROKEN
    observations = load_trace(args.trace)
    obs = observations.get(args.item_id)
    if obs is None:
        print(f"onus: no trace line for item {args.item_id!r}", file=sys.stderr)
        return EXIT_BROKEN
    item = items[args.item_id]
    print(f"item {item.id}  tags={list(item.tags)}")
    print(f"  expect: {json.dumps(dict(item.expect), sort_keys=True)}")
    for label, grader in config.graders.items():
        verdict = grader(item, obs)
        score = "skip" if verdict.score is None else f"{verdict.score:.3f}"
        print(f"  {label:<24} {verdict.status:<5} {score:>6}  {verdict.detail}")
    return EXIT_OK


def _run_badges(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    raw = read_text(args.results, "results.json")
    try:
        results = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise OnusConfigError(f"{args.results}: not valid JSON: {exc}") from exc
    badge_dir = ensure_dir(Path(args.out) / "badges", "badge directory")
    for gate in config.gates:
        payload = badge_payload(
            gate.metric,
            float(results["metrics"][gate.metric]),
            gate.floor,
            zero_tolerance=gate.zero_tolerance,
        )
        (badge_dir / f"{gate.metric}.json").write_text(json.dumps(payload) + "\n")
    print(f"onus: wrote {len(config.gates)} badges to {badge_dir}")
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    handlers = {"grade": _run_grade, "explain": _run_explain, "badges": _run_badges}
    try:
        return handlers[args.command](args)
    except OnusError as exc:
        # One base covers configuration errors, unevaluable items, and empty
        # metrics. A tuple here would go stale the first time a fourth is added.
        print(f"onus: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_BROKEN


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 5: Run to verify it passes**

Run: `uv run pytest tests/test_cli.py -v`
Expected: PASS, 11 tests

- [ ] **Step 6: Run the whole suite**

Run: `uv run pytest -v`
Expected: PASS, all tests, no failures

- [ ] **Step 7: Commit**

```bash
git add src/onus/cli.py tests/test_cli.py tests/fixtures
git commit -m "feat: grade, explain, and badges commands with distinct exit codes"
```

---

## Task 17: The optional Python driver

**Files:**
- Create: `src/onus/drive.py`, `tests/fixtures/fake_system.py`, `tests/__init__.py`, `tests/fixtures/__init__.py`
- Modify: `src/onus/cli.py` — adds the `run` subcommand
- Test: `tests/test_drive.py`, `tests/test_cli.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_drive.py`:

```python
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
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run pytest tests/test_drive.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'onus.drive'`

- [ ] **Step 3: Write `src/onus/drive.py`**

```python
"""Optional Python driver: run a callable over the items and write the trace.

Nothing in onus.core or onus.report imports this module. It exists so a Python
consumer need not hand-roll the loop; a consumer in any other language writes
onus-trace.jsonl itself and never touches this file.

The callable receives an Item, not a question string — a VitalPoint item is an
account and has no question text.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from onus.files import ensure_dir
from onus.types import Item, OnusConfigError


@dataclass(frozen=True)
class AnswerRecord:
    """What a system recorded for one item. Unset fields are omitted from the trace."""

    answer_text: str | None = None
    retrieved_ids: Sequence[str] | None = None
    citations: Sequence[Mapping[str, Any]] | None = None
    route: str | None = None
    labels: Mapping[str, Any] | None = None
    trace_path: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    def to_row(self, item_id: str) -> dict[str, Any]:
        row: dict[str, Any] = {"item_id": item_id}
        for key in ("answer_text", "retrieved_ids", "citations", "route", "labels", "trace_path"):
            value = getattr(self, key)
            if value is not None:
                row[key] = list(value) if key == "retrieved_ids" else value
        row.update(self.extra)
        return row


AnswerFn = Callable[[Item], AnswerRecord]


def drive(items: Iterable[Item], answer_fn: AnswerFn, trace_path: str | Path) -> int:
    """Write one trace line per item. Returns the number of lines written.

    An exception from `answer_fn` is recorded as that item's `error` and the run
    continues: one broken item must not cost the whole report.
    """
    path = Path(trace_path)
    ensure_dir(path.parent, "trace directory")
    written = 0
    try:
        handle = path.open("w")
    except OSError as exc:
        raise OnusConfigError(f"{path}: cannot write trace file: {exc}") from exc
    with handle as fh:
        for item in items:
            try:
                row = answer_fn(item).to_row(item.id)
            except Exception as exc:  # noqa: BLE001 - a system failure is data, not a crash
                row = {"item_id": item.id, "error": f"{type(exc).__name__}: {exc}"}
            fh.write(json.dumps(row) + "\n")
            written += 1
    return written
```

- [ ] **Step 4: Run to verify it passes**

Run: `uv run pytest tests/test_drive.py -v`
Expected: PASS, 5 tests

- [ ] **Step 5: Write the failing test for the `run` subcommand**

The answer function is named on the command line as `module:callable`, not in
`onus.yaml`. Keeping it out of the configuration means `grade` never has a reason to
import consumer code, and a reader of the CI file can see exactly what gets run.

Create `tests/fixtures/fake_system.py`:

```python
"""A stand-in system under test, so the CLI can be tested without a real pipeline."""

from onus.drive import AnswerRecord


def answer(item):
    if item.id == "G-002":
        return AnswerRecord(answer_text="I don't have that.", retrieved_ids=[], route="abstained")
    return AnswerRecord(
        answer_text="AES-256 at rest.",
        retrieved_ids=["enc-policy", "other"],
        route="auto_answered",
    )
```

Append to `tests/test_cli.py`:

```python
def test_run_drives_the_system_then_grades_it(tmp_path):
    trace = tmp_path / "onus-trace.jsonl"
    code = main([
        "run",
        "--config", str(FIXTURES / "onus.yaml"),
        "--answer-fn", "tests.fixtures.fake_system:answer",
        "--trace", str(trace),
        "--out", str(tmp_path),
    ])
    assert code == 0
    assert trace.exists()
    assert json.loads((tmp_path / "results.json").read_text())["metrics"]["recall_at_5"] == 1.0


def test_run_rejects_a_malformed_answer_fn_path(tmp_path):
    code = main([
        "run",
        "--config", str(FIXTURES / "onus.yaml"),
        "--answer-fn", "no_colon_here",
        "--trace", str(tmp_path / "t.jsonl"),
        "--out", str(tmp_path),
    ])
    assert code == 2


def test_run_rejects_an_unimportable_answer_fn(tmp_path, capsys):
    code = main([
        "run",
        "--config", str(FIXTURES / "onus.yaml"),
        "--answer-fn", "tests.fixtures.fake_system:nope",
        "--trace", str(tmp_path / "t.jsonl"),
        "--out", str(tmp_path),
    ])
    assert code == 2
    assert "nope" in capsys.readouterr().err
```

Also create an empty `tests/__init__.py` and `tests/fixtures/__init__.py` so
`tests.fixtures.fake_system` is importable as a module path.

- [ ] **Step 6: Run to verify it fails**

Run: `uv run pytest tests/test_cli.py -k run -v`
Expected: FAIL — `argparse` exits with "invalid choice: 'run'"

- [ ] **Step 7: Add the `run` subcommand to `src/onus/cli.py`**

Add these imports beside the existing ones:

```python
import importlib

from onus.drive import AnswerFn, drive
```

(`OnusConfigError` is already imported by the `badges` command, so no new type import
is needed here.)

Add this resolver above `_build_parser`:

```python
def _resolve_answer_fn(path: str) -> AnswerFn:
    """Import a `module:callable` path, the shape gunicorn and pytest plugins use."""
    if ":" not in path:
        raise OnusConfigError(
            f"--answer-fn {path!r} must be 'module:callable', e.g. 'medsec.evals:answer'"
        )
    module_name, _, attr = path.partition(":")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise OnusConfigError(f"--answer-fn {path!r}: cannot import {module_name!r}: {exc}") from exc
    fn = getattr(module, attr, None)
    if not callable(fn):
        raise OnusConfigError(f"--answer-fn {path!r}: {module_name!r} has no callable {attr!r}")
    return fn
```

Register the subcommand inside `_build_parser`, immediately after the `grade` parser
block:

```python
    r = sub.add_parser("run", help="drive the system to produce a trace, then grade it")
    add_common(r)
    r.add_argument("--answer-fn", required=True, help="module:callable taking an Item")
    r.add_argument("--out", type=Path, default=Path("onus-out"))
    r.add_argument("--only", type=str, default=None, help="comma-separated item tags")
    r.add_argument("--limit", type=int, default=None, help="max items (smoke runs)")
    r.add_argument("--no-gates", action="store_true", help="report without enforcing; always exit 0")
```

Add the handler beside `_run_grade`:

```python
def _run_run(args: argparse.Namespace) -> int:
    """Drive, then grade. The only command that imports the system under test."""
    config = load_config(args.config)
    answer_fn = _resolve_answer_fn(args.answer_fn)
    items = _load_items(config)
    only = tuple(args.only.split(",")) if args.only else None
    selected = [i for i in items if not only or set(i.tags) & set(only)]
    if args.limit is not None:
        selected = selected[: args.limit]
    written = drive(selected, answer_fn, args.trace)
    print(f"onus: wrote {written} trace lines to {args.trace}")
    return _run_grade(args)
```

Register it in `main`:

```python
    handlers = {
        "grade": _run_grade,
        "run": _run_run,
        "explain": _run_explain,
        "badges": _run_badges,
    }
```

- [ ] **Step 8: Run to verify it passes**

Run: `uv run pytest tests/test_cli.py -v`
Expected: PASS, 14 tests

- [ ] **Step 9: Commit**

```bash
git add src/onus/drive.py src/onus/cli.py tests/test_drive.py tests/test_cli.py tests/__init__.py tests/fixtures
git commit -m "feat: optional python driver and the run subcommand"
```

---

## Task 18: Public exports and README

**Files:**
- Modify: `src/onus/__init__.py`, `README.md` (replaces the Task 1 stub)
- Test: `tests/test_public_api.py`

- [ ] **Step 1: Write the failing test**

`tests/test_public_api.py`:

```python
import onus


def test_public_exports():
    for name in (
        "Item",
        "Observation",
        "Verdict",
        "Unevaluable",
        "OnusConfigError",
        "OnusError",
        "EmptyMetric",
        "load_config",
        "grade",
        "load_trace",
        "register_grader",
        "register_loader",
        "register_tokenizer",
        "AnswerRecord",
        "drive",
    ):
        assert hasattr(onus, name), f"onus.{name} is not exported"


def test_importing_onus_registers_the_shipped_graders():
    from onus.registry import GRADERS

    for name in (
        "retrieval_recall_at_k",
        "retrieval_mrr",
        "expect_route",
        "expect_label",
        "citation_subset",
        "excerpt_verbatim",
        "claim_support_mean",
        "lexical_containment",
        "abstention_declines",
        "trajectory_budget",
        "zero_tolerance_count",
    ):
        assert name in GRADERS, f"{name} was not registered"


def test_onus_ships_no_grader_named_faithfulness():
    """Three consumers mean three different things by the word. Naming them apart is the point."""
    from onus.registry import GRADERS

    assert "faithfulness" not in GRADERS
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run pytest tests/test_public_api.py -v`
Expected: FAIL — `AssertionError: onus.Item is not exported`

- [ ] **Step 3: Rewrite `src/onus/__init__.py`**

```python
"""Onus — the burden of proof is on the answer.

A retrieval-augmented generation eval harness with continuous-integration
regression gates. Importing this package registers every shipped grader, loader,
and tokenizer.
"""

from onus import graders  # noqa: F401  - registration side effect
from onus.config import Config, GateSpec, MetricSpec, load_config
from onus.drive import AnswerRecord, AnswerFn, drive
from onus.grade import GradeReport, grade, load_trace
from onus.loaders import load_jsonl_items, load_yaml_items
from onus.metrics import aggregate
from onus.registry import build_grader, register_grader, register_loader, register_tokenizer
from onus.types import (
    EmptyMetric,
    Grader,
    Item,
    Observation,
    OnusConfigError,
    OnusError,
    Unevaluable,
    Verdict,
)

__version__ = "0.1.0"

__all__ = [
    "AnswerFn",
    "AnswerRecord",
    "Config",
    "EmptyMetric",
    "GateSpec",
    "GradeReport",
    "Grader",
    "Item",
    "MetricSpec",
    "Observation",
    "OnusConfigError",
    "OnusError",
    "Unevaluable",
    "Verdict",
    "__version__",
    "aggregate",
    "build_grader",
    "drive",
    "grade",
    "graders",
    "load_config",
    "load_jsonl_items",
    "load_trace",
    "load_yaml_items",
    "register_grader",
    "register_loader",
    "register_tokenizer",
]
```

- [ ] **Step 4: Run to verify it passes**

Run: `uv run pytest tests/test_public_api.py -v`
Expected: PASS, 3 tests

- [ ] **Step 5: Write `README.md`**

`````markdown
# Onus

**The burden of proof is on the answer.**

Onus grades a retrieval-augmented generation (RAG) system against a golden set and
fails a pull request when answer quality regresses.

It is a **regression gate, not a benchmark.** It will not tell you whether a
recall@5 of 0.85 is respectable for your corpus. It tells you it was 0.87 last
week, this change made it 0.71, and here are the eleven items that started
failing.

It grades the **system**, not the model. Retriever, chunker, prompt, confidence
gate, and model are one unit under test. When a metric drops, the cause might be a
new chunk size, a reordered prompt, or a swapped embedding — Onus localises the
drop to failing items with reasons, so you know where to look.

## The three rules

**A zero-tolerance gate must declare a positive control.** A gate of the form
`count == 0` passes when the system does nothing at all. A retriever that silently
returned nothing would score zero leaks and pass vacuously, so every such gate must
name a companion metric proving the check was live. Miss it and the configuration
does not load.

**Only a deterministic grader may hold a blocking gate. Onus makes zero model
calls.** A build must fail for a reason you can read: `expected 712859.17±0.01,
found [712841.02]` is a bug report, while "the judge scored 0.71" is a shrug — and
a gate that passes Tuesday and fails Wednesday on the same diff stops being
believed. Using a model to grade a model's faithfulness also lets one hallucination
bless another. You may register your own model-backed grader; Onus will report it
and refuse to gate on it.

**An empty denominator is an error, never a score.** Onus separates *not
applicable* — the item declares no expectation, so it is skipped legitimately —
from *unevaluable*, where the item expects something the trace never recorded. The
second is an integration bug, and Onus exits non-zero naming the item and the
missing key before printing any metric. A system that stopped abstaining entirely
must not score 1.0 for abstention precision.

## What it measures

| grader | reads | grades |
|---|---|---|
| `retrieval_recall_at_k` | `retrieved_ids` | fraction of expected documents in the top *k* |
| `retrieval_mrr` | `retrieved_ids` | reciprocal rank of the first expected document |
| `expect_route` | `route` | the routing decision matches |
| `expect_label` | `labels` | one named classification label matches |
| `citation_subset` | `citations` | cited documents lie inside the expected supporting set |
| `excerpt_verbatim` | `citations` | each quoted excerpt is a literal substring of its source |
| `claim_support_mean` | `citations` | mean of the per-claim support scores the system recorded |
| `lexical_containment` | `citations` | fraction of each claim's tokens present in its evidence |
| `abstention_declines` | `answer_text` | the answer expresses a decline when it should |
| `trajectory_budget` | `trace_path` | tool-call and error budgets, and that the run finished |
| `zero_tolerance_count` | `labels` | a counted violation is zero, with its positive control |

Three of these are commonly all called "faithfulness" — averaging per-claim support,
checking an excerpt is verbatim, and checking cited documents are in the supporting
set. They measure different properties, so Onus names them apart and ships nothing
called `faithfulness`. Collapsing them is how a harness starts lying about what it
verified.

## Quickstart

```bash
uv add onus
```

Your system writes one JSON object per item to `onus-trace.jsonl`:

```json
{"item_id": "G-001", "retrieved_ids": ["enc-policy", "other"], "route": "auto_answered"}
```

`onus.yaml` wires names to graders, metrics, and gates:

```yaml
loader: yaml
loader_args:
  path: data/golden/items.yaml

graders:
  - name: doc_recall
    grader: retrieval_recall_at_k
    k: 5
  - name: route_match
    grader: expect_route

metrics:
  recall_at_5:       {from: doc_recall,  aggregate: mean}
  route_accuracy:    {from: route_match, aggregate: rate}
  abstention_recall: {from: route_match, aggregate: recall, positive: abstained}

gates:
  recall_at_5:       {floor: 0.85}
  abstention_recall: {floor: 1.00}
```

Then grade it:

```bash
onus grade --config onus.yaml --trace onus-trace.jsonl --out onus-out/
```

Exit code 0 means every gate passed, 1 means a gate failed, and 2 means the harness
could not judge — a configuration error or a trace missing something an item
expected. Continuous integration has to tell "your change made it worse" apart from
"the harness is misconfigured", so those never share an exit code.

`onus grade` never imports your code, so any language can produce a trace. Python
consumers can skip writing the loop with `onus run --answer-fn mypkg.evals:answer`.
When a gate goes red, `onus explain <item-id>` prints that item's verdicts and the
values behind them.

## Stated limitation

Deterministic graders measure **checkable proxies, not semantic equivalence**.
Lexical containment cannot confirm that a fluent paraphrase sharing no tokens with
its source is correct. That is a real ceiling, and it is the right trade for
something whose job is to fail builds: a gate needs a low false-alarm rate and a
readable reason far more than it needs nuance.

## Licence

MIT.
`````

- [ ] **Step 6: Run the full suite one final time**

Run: `uv run pytest -v`
Expected: PASS, all tests

- [ ] **Step 7: Commit**

```bash
git add src/onus/__init__.py README.md tests/test_public_api.py
git commit -m "feat: public exports and README"
```

---

## Follow-on plans (not this plan)

1. **`onus-action`** — the GitHub Action wrapping ZKicks' job sequence: run gates → write badges → commit badges on `main` only → append `summary.md` to `$GITHUB_STEP_SUMMARY` → upload the results artifact, with the fork-safe skip when a secret is unavailable.
2. **medsec retrofit** — reference integration. Register a loader for `data/golden/golden_set.yaml`, emit a trace, reproduce `evals/thresholds.yaml` exactly, land `test_parity.py`, then delete `evals/run_evals.py`. Renames the gated metric `faithfulness` to `claim_support_mean`.
3. **VitalPoint retrofit** — proves the generic item model. The isolation sweep runs in the emit script and records `labels: {foreign_leaks, canary_found_in_own_scope}` per account. **The core types and trace format freeze once this parity test is green.**
4. **ZKicks retrofit** — last, because the design was extracted from it. Registers its own `numeric_tolerance` grader with the sneaker-model-code and entity-prefix filters, plus its number parser for the no-fabricated-figures half of abstention.
