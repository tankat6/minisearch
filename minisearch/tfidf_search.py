"""TF-IDF ranking, using the statistics cached in the inverted index."""

from minisearch.documents import DocumentCollection
from minisearch.inverted_index import InvertedIndex
from minisearch.keyword import SearchResult
from minisearch.tfidf import inverse_document_frequency
from minisearch.tokenizer import tokenize


def tfidf_search(
    collection: DocumentCollection,
    index: InvertedIndex,
    query: str,
    limit: int = 10,
) -> list[SearchResult]:
    """Rank documents for `query` by the sum of TF-IDF over query terms.

    TF is (term count / document length), both read from the index, so
    documents are never re-tokenized. `collection` is no longer read; it
    stays in the signature so existing callers keep working.
    """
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

        # IDF depends only on the term, so compute it once per term,
        # not once per matching document.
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