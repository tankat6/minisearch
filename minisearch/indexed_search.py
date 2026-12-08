
"""Keyword search using the inverted index."""

from collections import Counter

from minisearch.inverted_index import InvertedIndex
from minisearch.keyword import SearchResult
from minisearch.tokenizer import tokenize


def indexed_keyword_search(
    index: InvertedIndex, query: str, limit: int = 10
) -> list[SearchResult]:
    if limit < 1:
        raise ValueError("limit must be at least 1")

    query_terms = set(tokenize(query))
    scores: Counter[str] = Counter()

    for word in query_terms:
        for doc_id in index.lookup(word):
            scores[doc_id] += 1

    results = [
        SearchResult(doc_id, score)
        for doc_id, score in scores.items()
    ]

    results.sort(key=lambda result: (-result.score, result.doc_id))
    return results[:limit]
