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
    from onus.registry import TOKENIZERS, register_tokenizer

    register_tokenizer("first_letters")(lambda text: {w[0] for w in text.split() if w})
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


def test_containment_detail_distinguishes_unparseable_from_unsupported():
    """A reader must be able to tell "no support found" from "could not read it"."""
    item = Item(id="i", expect={"grounded": True})
    obs = _obs([{"id": "a", "claim": "!!!", "source_text": "anything"}])
    v = LexicalContainment()(item, obs)
    assert v.score == 0.0
    assert "1 had no tokenizable text" in v.detail
