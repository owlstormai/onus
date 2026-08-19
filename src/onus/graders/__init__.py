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
