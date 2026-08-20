from dataclasses import dataclass, field
from typing import ClassVar

import pytest

import onus.graders  # noqa: F401  - registers the shipped graders under real names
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

    Without filtering, such a name escapes the guard below and surfaces as a bare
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


def test_build_grader_reports_an_omitted_required_param_as_a_config_error():
    """Checked explicitly rather than by catching TypeError, which would also wrap
    __post_init__ and mislabel a library bug as a bad config."""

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
            "less than" < 1  # noqa: B015 - deliberate TypeError, simulating a grader bug

        def __call__(self, item: Item, obs: Observation) -> Verdict:
            return Verdict(self.name, item.id, 1.0, "ok")

    register_grader(BrokenValidation)
    with pytest.raises(TypeError):
        build_grader({"grader": "broken_validation", "k": 2})


def test_registries_are_isolated_between_tests():
    """Proves the autouse fixture works: the previous tests' entries are gone."""
    assert "loader_under_test" not in registry.LOADERS
    assert "tokenizer_under_test" not in registry.TOKENIZERS
    assert "dummy_grader" not in registry.GRADERS


# --- Fix 3: grader parameters are never type-validated -----------------------


def test_build_grader_rejects_a_bare_string_where_a_tuple_of_str_is_declared():
    """The worst manifestation: a str is iterable, so `markers` would be consumed
    one character at a time instead of being rejected outright."""
    with pytest.raises(OnusConfigError, match="markers"):
        build_grader({"grader": "abstention_declines", "markers": "cannot answer"})


def test_build_grader_rejects_a_string_for_an_int_parameter():
    with pytest.raises(OnusConfigError, match="k"):
        build_grader({"grader": "retrieval_recall_at_k", "k": "five"})


def test_build_grader_rejects_a_float_for_an_int_parameter():
    with pytest.raises(OnusConfigError, match="k"):
        build_grader({"grader": "retrieval_recall_at_k", "k": 5.5})


def test_build_grader_rejects_a_bool_for_an_int_parameter():
    """bool is a subclass of int; `k: true` must not silently mean k=1."""
    with pytest.raises(OnusConfigError, match="k"):
        build_grader({"grader": "retrieval_recall_at_k", "k": True})


def test_build_grader_rejects_a_string_for_max_tool_calls():
    with pytest.raises(OnusConfigError, match="max_tool_calls"):
        build_grader({"grader": "trajectory_budget", "max_tool_calls": "eight"})


def test_build_grader_accepts_expect_key_none_default_on_expect_label():
    """`ExpectLabel.expect_key` is `str | None` -- the permissive fallback must
    still let this legitimate shape through."""
    grader = build_grader({"grader": "expect_label", "label": "urgent"})
    assert grader.expect_key is None


def test_build_grader_accepts_a_legitimate_markers_list():
    grader = build_grader(
        {"grader": "abstention_declines", "markers": ["cannot answer", "i decline"]}
    )
    assert list(grader.markers) == ["cannot answer", "i decline"]
