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
