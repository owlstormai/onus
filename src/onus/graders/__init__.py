"""Importing this package registers every shipped grader and the default tokenizer."""

from onus import tokenize  # noqa: F401  - registers the "simple" tokenizer
from onus.graders import citation, retrieval, routing  # noqa: F401

__all__ = ["citation", "retrieval", "routing", "tokenize"]
