"""Basic keyword search: rank documents by how many query words they contain."""

from dataclasses import dataclass

from minisearch.documents import DocumentCollection
from minisearch.tokenizer import tokenize


@dataclass(frozen=True)
class SearchResult:
    doc_id: str
    score: int  # number of distinct query terms found in the document


def keyword_search(
    collection: DocumentCollection, query: str, limit: int = 10
) -> list[SearchResult]:
    """Return up to `limit` documents that contain at least one query term.

    Score = how many *distinct* query terms appear in the document, so
    repeating a word in the query doesn't count twice. Ties are broken by
    doc_id so results are always in the same order.

    An empty query (or one with no real words, like "!!!") returns [].
    """
    if limit < 1:
        raise ValueError("limit must be at least 1")

    query_terms = set(tokenize(query))
    if not query_terms:
        return []

    results: list[SearchResult] = []
    for document in collection:
        document_terms = set(tokenize(document.text))
        score = len(query_terms & document_terms)  # set intersection
        if score > 0:
            results.append(SearchResult(doc_id=document.doc_id, score=score))

    # Highest score first; equal scores in alphabetical doc_id order.
    results.sort(key=lambda result: (-result.score, result.doc_id))
    return results[:limit]