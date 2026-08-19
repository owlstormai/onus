"""Importing this package registers every shipped grader."""

from onus.graders import citation, retrieval, routing  # noqa: F401

__all__ = ["citation", "retrieval", "routing"]
