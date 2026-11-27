"""Turn raw text into a list of normalized tokens (words)."""

import re

# A token is a run of letters or digits. Everything else separates tokens.
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase the text and split it into tokens.

    >>> tokenize("Hello, World! Python 3")
    ['hello', 'world', 'python', '3']
    """
    return _TOKEN_PATTERN.findall(text.lower())