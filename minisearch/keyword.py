
"""Basic keyword search."""

from dataclasses import dataclass

from minisearch.documents import DocumentCollection
from minisearch.tokenizer import tokenize


@dataclass(frozen=True)
class SearchResult:
    doc_id: str
    score: int


def keyword_search(
    collection: DocumentCollection, query: str, limit: int = 10
) -> list[SearchResult]:
    """Rank documents by the number of unique query words they contain."""
    if limit < 1:
        raise ValueError("limit must be at least 1")

    query_terms = set(tokenize(query))
    if not query_terms:
        return []

    results: list[SearchResult] = []

    for document in collection:
        document_terms = set(tokenize(document.text))
        score = len(query_terms & document_terms)

        if score > 0:
            results.append(SearchResult(doc_id=document.doc_id, score=score))

    # Sort by score, then document ID.
    results.sort(key=lambda result: (-result.score, result.doc_id))
    return results[:limit]
