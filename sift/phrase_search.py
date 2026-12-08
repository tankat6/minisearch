
"""Exact phrase search."""

from sift.documents import DocumentCollection
from sift.keyword import SearchResult
from sift.tokenizer import tokenize


def phrase_search(
    collection: DocumentCollection,
    phrase: str,
    limit: int = 10,
) -> list[SearchResult]:
    """Find documents containing the words in the given order."""
    if limit < 1:
        raise ValueError("limit must be at least 1")

    phrase_words = tokenize(phrase)
    if not phrase_words:
        return []

    results = []

    for document in collection:
        words = tokenize(document.text)
        count = 0

        for i in range(len(words) - len(phrase_words) + 1):
            if words[i:i + len(phrase_words)] == phrase_words:
                count += 1

        if count > 0:
            results.append(SearchResult(document.doc_id, count))

    results.sort(key=lambda result: (-result.score, result.doc_id))
    return results[:limit]
