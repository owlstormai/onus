import onus


def test_public_exports():
    for name in (
        "Item",
        "Observation",
        "Verdict",
        "Unevaluable",
        "OnusConfigError",
        "OnusError",
        "EmptyMetric",
        "load_config",
        "grade",
        "load_trace",
        "register_grader",
        "register_loader",
        "register_tokenizer",
        "AnswerRecord",
        "drive",
    ):
        assert hasattr(onus, name), f"onus.{name} is not exported"


def test_importing_onus_registers_the_shipped_graders():
    from onus.registry import GRADERS

    for name in (
        "retrieval_recall_at_k",
        "retrieval_mrr",
        "expect_route",
        "expect_label",
        "citation_subset",
        "excerpt_verbatim",
        "claim_support_mean",
        "lexical_containment",
        "abstention_declines",
        "trajectory_budget",
        "zero_tolerance_count",
    ):
        assert name in GRADERS, f"{name} was not registered"


def test_onus_ships_no_grader_named_faithfulness():
    """Three consumers mean three different things by the word. Naming them apart is the point."""
    from onus.registry import GRADERS

    assert "faithfulness" not in GRADERS


def test_a_bare_import_registers_the_shipped_loaders_and_tokenizers():
    """Task 16 found the command line failing with `registered: []` because nothing
    imported onus.loaders. __init__.py is now the canonical registration point."""
    from onus.registry import LOADERS, TOKENIZERS

    assert "yaml" in LOADERS
    assert "jsonl" in LOADERS
    assert "simple" in TOKENIZERS
