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
