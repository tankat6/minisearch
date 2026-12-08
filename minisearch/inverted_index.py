
"""Inverted index for document search."""

from collections import Counter

from minisearch.documents import DocumentCollection
from minisearch.tokenizer import tokenize


class InvertedIndex:
    """Maps words to documents and their frequencies."""

    def __init__(self, collection: DocumentCollection) -> None:
        self._postings: dict[str, dict[str, int]] = {}
        self._doc_lengths: dict[str, int] = {}
        self._total_length = 0

        for document in collection:
            self.add_document(document.doc_id, document.text)

    def add_document(self, doc_id: str, text: str) -> None:
        if doc_id in self._doc_lengths:
            raise ValueError(f"document {doc_id!r} is already indexed")

        tokens = tokenize(text)
        counts = Counter(tokens)

        for term, count in counts.items():
            self._postings.setdefault(term, {})[doc_id] = count

        self._doc_lengths[doc_id] = len(tokens)
        self._total_length += len(tokens)

    def lookup(self, word: str) -> set[str]:
        """Find documents containing a word."""
        terms = tokenize(word)

        if len(terms) != 1:
            return set()

        return set(self._postings.get(terms[0], {}))

    def postings(self, term: str) -> dict[str, int]:
        """Get the word frequencies for matching documents."""
        terms = tokenize(term)

        if len(terms) != 1:
            return {}

        return dict(self._postings.get(terms[0], {}))

    def doc_length(self, doc_id: str) -> int:
        return self._doc_lengths[doc_id]

    def document_count(self) -> int:
        return len(self._doc_lengths)

    def total_length(self) -> int:
        return self._total_length
