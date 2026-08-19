from onus.registry import get_tokenizer
from onus.tokenize import simple_tokens


def test_simple_tokens_lowercases_and_drops_punctuation():
    assert simple_tokens("AES-256, at rest!") == {"aes", "256", "at", "rest"}


def test_simple_tokens_drops_single_characters():
    assert "a" not in simple_tokens("a big key")


def test_simple_tokens_is_registered_as_simple():
    import onus.tokenize  # noqa: F401

    assert get_tokenizer("simple")("Big Key") == {"big", "key"}


def test_simple_tokens_keeps_accented_words_whole():
    """`[A-Za-z0-9]+` truncated this to {"caf"}, which can spuriously match."""
    assert simple_tokens("café") == {"café"}


def test_simple_tokens_does_not_split_a_word_on_a_diacritic():
    """`[A-Za-z0-9]+` split this into {"na", "ve"}, inflating the token count."""
    assert simple_tokens("naïve") == {"naïve"}


def test_simple_tokens_handles_non_latin_script():
    assert simple_tokens("日本語") == {"日本語"}


def test_simple_tokens_still_splits_on_punctuation_and_hyphens():
    """The behaviour the containment tests depend on must not change."""
    assert simple_tokens("AES-256, at rest!") == {"aes", "256", "at", "rest"}


def test_simple_tokens_of_punctuation_only_is_empty():
    assert simple_tokens("!!! ??? ...") == set()
