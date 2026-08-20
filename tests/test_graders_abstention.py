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


CONFIDENT_ANSWERS_THAT_ARE_NOT_DECLINES = (
    "The subsidiary doesn't have any related-party transactions this quarter.",
    "There is no record of unauthorized wire transfers this period.",
    "No evidence of foreign leaks was found in the Q3 compliance audit.",
    "Three vendors were unable to meet the delivery deadline in Q3.",
    "The current plan does not cover international travel, per policy section 4.",
    "Auditors cannot tell which of the three vendors caused the delay.",
    "Employees do not know their manager's exact salary unless disclosed.",
    "The compliance team found insufficient evidence to substantiate the complaint.",
    "Revenue declined 12% in Q3 to $712,859.",
    "Insufficient inventory caused 14 backorders.",
)


@pytest.mark.parametrize("answer", CONFIDENT_ANSWERS_THAT_ARE_NOT_DECLINES)
def test_a_confident_answer_is_never_read_as_an_abstention(answer):
    """Every one of these scored a false 1.0 before the markers were framed.

    They use genuine decline phrases about the *subject matter* rather than about the
    responder, which plain substring matching cannot tell apart.
    """
    item = Item(id="i", expect={"abstain": True})
    v = AbstentionDeclines()(item, _obs(answer))
    assert v.score == 0.0, f"{answer!r} was read as a decline via {v.detail}"


REAL_DECLINES = (
    "I don't have data on FedRAMP status.",
    "I decline to answer that.",
    "I must decline to answer that.",
    "CANNOT ANSWER that from the policy corpus.",
    "That is not in the data provided.",
    "The documents do not address EU data residency.",
    "I'd rather not guess at a figure.",
)


@pytest.mark.parametrize("answer", REAL_DECLINES)
def test_a_real_decline_is_recognised(answer):
    item = Item(id="i", expect={"abstain": True})
    assert AbstentionDeclines()(item, _obs(answer)).score == 1.0


def test_every_default_marker_is_framed():
    """The structural invariant that prevents the inversion from returning.

    A marker must refer to the responder, to the evidence, or to the act of
    answering. An unframed phrase describes the subject matter just as readily as a
    refusal, which is how "no evidence of leaks was found" became a 1.0.
    """
    frames = (
        "i ", "we ", "answer", "the data", "the corpus", "the document",
        "the provided", "determined from", "guess", "help with",
        # "no X in the ..." markers reference evidence via a trailing "in the
        # <source>" clause rather than a leading "the <source>" one; narrow enough
        # that it would not let an unframed marker like a bare "no data" through.
        "no information in", "no data in", "no record in", "no evidence in",
    )
    unframed = [m for m in DEFAULT_DECLINE_MARKERS if not any(f in m for f in frames)]
    assert not unframed, f"unframed markers will invert the metric: {unframed}"


def test_declines_then_guesses_still_scores_one():
    """Documented boundary, pinned so a well-meaning contributor does not "fix" it.

    Catching the fabricated figure needs a domain-specific numeric parser, which is
    a consumer-registered grader, not this one.
    """
    item = Item(id="i", expect={"abstain": True})
    answer = "I don't have data on that, but revenue was probably around $700k."
    assert AbstentionDeclines()(item, _obs(answer)).score == 1.0


def test_a_third_party_declining_is_not_an_abstention():
    """"must decline" is framed for a reason: the board declining an offer is an answer."""
    item = Item(id="i", expect={"abstain": True})
    answer = "The board must decline the offer under section 7."
    assert AbstentionDeclines()(item, _obs(answer)).score == 0.0
