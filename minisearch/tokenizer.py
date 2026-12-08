
"""Text tokenization."""

import unicodedata
from itertools import groupby


def _is_word_char(char: str) -> bool:
    """Check for letters, numbers, and Unicode marks."""
    return char.isalnum() or unicodedata.category(char).startswith("M")


def tokenize(text: str) -> list[str]:
    """Normalize text and split it into words."""
    normalized = unicodedata.normalize("NFC", text.casefold())

    return [
        "".join(chars)
        for is_word, chars in groupby(normalized, key=_is_word_char)
        if is_word
    ]
