"""The default tokenizer, and only the default.

`lexical_containment` takes a *registered* tokenizer by name rather than assuming
this one. medsec's tokenizer has stopwords and morphology folds (`tiered` -> `tier`);
if Onus guessed a default there, its numbers would silently disagree with the
harness it replaced.
"""

from __future__ import annotations

import re

from onus.registry import register_tokenizer

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


@register_tokenizer("simple")
def simple_tokens(text: str) -> set[str]:
    """Lowercased alphanumeric runs of length two or more. No stopword list."""
    return {t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1}
