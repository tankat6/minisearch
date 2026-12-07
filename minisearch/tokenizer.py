
"""Turn raw text into a list of normalized tokens (words)."""

import unicodedata
from itertools import groupby


def _is_word_char(char: str) -> bool:
    """Check if a character is a letter, digit, or combining mark."""
    return char.isalnum() or unicodedata.category(char).startswith("M")


def tokenize(text: str) -> list[str]:
    """Normalize text and split it into words.

    >>> tokenize("Hello, World! Python 3")
    ['hello', 'world', 'python', '3']
    >>> tokenize("Café Müller")
    ['café', 'müller']
    """
    normalized = unicodedata.normalize("NFC", text.casefold())

    return [
        "".join(chars)
        for is_word, chars in groupby(normalized, key=_is_word_char)
        if is_word
    ]
