
"""TF-IDF search using the inverted index."""

from sift.documents import DocumentCollection
from sift.inverted_index import InvertedIndex
from sift.keyword import SearchResult
from sift.tfidf import inverse_document_frequency
from sift.tokenizer import tokenize


def tfidf_search(
    collection: DocumentCollection,
    index: InvertedIndex,
    query: str,
    limit: int = 10,
) -> list[SearchResult]:
    """Rank documents by their TF-IDF scores."""
    if limit < 1:
        raise ValueError("limit must be at least 1")

    query_terms = set(tokenize(query))
    if not query_terms:
        return []

    total_docs = index.document_count()
    scores: dict[str, float] = {}

    for term in query_terms:
        postings = index.postings(term)
        if not postings:
            continue

        # Calculate IDF once per term.
        idf = inverse_document_frequency(total_docs, len(postings))

        for doc_id, count in postings.items():
            tf = count / index.doc_length(doc_id)
            scores[doc_id] = scores.get(doc_id, 0.0) + tf * idf

    results = [
        SearchResult(doc_id, score)
        for doc_id, score in scores.items()
    ]

    results.sort(key=lambda result: (-result.score, result.doc_id))
    return results[:limit]
