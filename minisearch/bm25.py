"""BM25 ranking, using the statistics cached in the inverted index."""

import math

from minisearch.documents import DocumentCollection
from minisearch.inverted_index import InvertedIndex
from minisearch.keyword import SearchResult
from minisearch.tokenizer import tokenize


def bm25_search(
    collection: DocumentCollection,
    index: InvertedIndex,
    query: str,
    limit: int = 10,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[SearchResult]:
    """Rank documents for `query` with BM25.

    All the numbers BM25 needs (term counts, document lengths, document
    count) come from the index, so only documents that contain a query
    term are touched. `collection` is no longer read; it stays in the
    signature so existing callers keep working.
    """
    if limit < 1:
        raise ValueError("limit must be at least 1")
    if k1 <= 0 or not 0 <= b <= 1:
        raise ValueError("invalid BM25 parameters")

    total_docs = index.document_count()
    if total_docs == 0:
        return []

    avg_length = index.total_length() / total_docs
    if avg_length == 0:
        return []

    scores: dict[str, float] = {}

    for term in set(tokenize(query)):
        postings = index.postings(term)
        df = len(postings)

        if df == 0:
            continue

        idf = math.log(
            1 + (total_docs - df + 0.5) / (df + 0.5)
        )

        for doc_id, tf in postings.items():
            length_norm = 1 - b + b * index.doc_length(doc_id) / avg_length

            score = idf * (
                tf * (k1 + 1)
                / (tf + k1 * length_norm)
            )

            scores[doc_id] = scores.get(doc_id, 0.0) + score

    results = [
        SearchResult(doc_id, score)
        for doc_id, score in scores.items()
    ]

    results.sort(key=lambda result: (-result.score, result.doc_id))
    return results[:limit]