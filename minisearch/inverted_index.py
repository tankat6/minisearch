"""An inverted index that also stores the statistics ranking needs."""

from collections import Counter

from minisearch.documents import DocumentCollection
from minisearch.tokenizer import tokenize


class InvertedIndex:
    """Maps each term to the documents that contain it.

    For every term it stores how many times the term appears in each
    document (its "postings"), and for every document it stores its
    length in tokens. BM25 and TF-IDF need exactly these numbers, so
    computing them once here means searches never re-tokenize documents.
    """

    def __init__(self, collection: DocumentCollection) -> None:
        # term -> {doc_id: number of times the term appears in that document}
        self._postings: dict[str, dict[str, int]] = {}
        # doc_id -> number of tokens in the document
        self._doc_lengths: dict[str, int] = {}
        # Sum of all document lengths, kept up to date for the BM25 average.
        self._total_length = 0

        for document in collection:
            self.add_document(document.doc_id, document.text)

    def add_document(self, doc_id: str, text: str) -> None:
        """Index a document. Raises ValueError if doc_id is already indexed.

        Adding a document twice would count its terms twice and break
        the statistics, so it is rejected.
        """
        if doc_id in self._doc_lengths:
            raise ValueError(f"document {doc_id!r} is already indexed")

        tokens = tokenize(text)
        counts = Counter(tokens)

        for term, count in counts.items():
            self._postings.setdefault(term, {})[doc_id] = count

        # A document with no tokens (e.g. "!!!") still counts as a
        # document, with length 0, just as it did before caching.
        self._doc_lengths[doc_id] = len(tokens)
        self._total_length += len(tokens)

    def lookup(self, word: str) -> set[str]:
        """Return the IDs of documents containing this word (a copy)."""
        return set(self._postings.get(word.lower(), {}))

    def postings(self, term: str) -> dict[str, int]:
        """Return {doc_id: term count} for every document containing term.

        Returns a copy, so callers can't change the index by accident.
        """
        return dict(self._postings.get(term.lower(), {}))

    def doc_length(self, doc_id: str) -> int:
        """Return the number of tokens in an indexed document."""
        return self._doc_lengths[doc_id]

    def document_count(self) -> int:
        """Return how many documents have been indexed."""
        return len(self._doc_lengths)

    def total_length(self) -> int:
        """Return the total number of tokens across all documents."""
        return self._total_length