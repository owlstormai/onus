"""Importing this package registers every shipped grader and the default tokenizer."""

from onus import tokenize  # noqa: F401  - registers the "simple" tokenizer
from onus.graders import abstention, citation, retrieval, routing, trajectory  # noqa: F401

__all__ = ["abstention", "citation", "retrieval", "routing", "tokenize", "trajectory"]
