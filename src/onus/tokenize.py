"""The default tokenizer, and only the default.

`lexical_containment` takes a *registered* tokenizer by name rather than assuming
this one. medsec's tokenizer has stopwords and morphology folds (`tiered` -> `tier`);
if Onus guessed a default there, its numbers would silently disagree with the
harness it replaced.
"""

from __future__ import annotations

import re

from onus.registry import register_tokenizer

_TOKEN_RE = re.compile(r"\w+")


@register_tokenizer("simple")
def simple_tokens(text: str) -> set[str]:
    """Lowercased word tokens of length two or more. Unicode-aware.

    Deliberately plain: no stopword list, no stemming, no morphology folding. That
    is what makes it a safe default rather than a good one — a consumer whose own
    harness folds `tiered` to `tier` must register that tokenizer to reproduce its
    numbers, and a plain default makes the difference visible instead of guessing.

    `\\w+` rather than `[A-Za-z0-9]+` because the ASCII form mangles text rather
    than merely limiting it: it truncated `café` to `caf`, which can spuriously
    match an unrelated word, and split `naïve` into `na` and `ve`, inflating the
    containment denominator with fragments of one word.
    """
    return {t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1}
