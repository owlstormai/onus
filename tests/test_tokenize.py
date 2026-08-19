from onus.registry import get_tokenizer
from onus.tokenize import simple_tokens


def test_simple_tokens_lowercases_and_drops_punctuation():
    assert simple_tokens("AES-256, at rest!") == {"aes", "256", "at", "rest"}


def test_simple_tokens_drops_single_characters():
    assert "a" not in simple_tokens("a big key")


def test_simple_tokens_is_registered_as_simple():
    import onus.tokenize  # noqa: F401

    assert get_tokenizer("simple")("Big Key") == {"big", "key"}
