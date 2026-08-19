"""Importing this package registers every shipped grader."""

from onus.graders import retrieval, routing  # noqa: F401

__all__ = ["retrieval", "routing"]
