
from minisearch.documents import DocumentCollection
from minisearch.inverted_index import InvertedIndex
from minisearch.keyword import SearchResult
from minisearch.tfidf import tfidf_score
from minisearch.tokenizer import tokenize


def tfidf_search(
    collection: DocumentCollection,
    index: InvertedIndex,
    query: str,
    limit: int = 10,
) -> list[SearchResult]:
    if limit < 1:
        raise ValueError("limit must be at least 1")

    query_terms = set(tokenize(query))
    if not query_terms:
        return []

    total_docs = sum(1 for _ in collection)
    scores: dict[str, float] = {}

    for term in query_terms:
        matching_docs = index.lookup(term)

        for doc_id in matching_docs:
            document = collection.get(doc_id)

            score = tfidf_score(
                document.text,
                term,
                total_docs,
                len(matching_docs),
            )

            scores[doc_id] = scores.get(doc_id, 0.0) + score

    results = [
        SearchResult(doc_id, score)
        for doc_id, score in scores.items()
    ]

    results.sort(key=lambda result: (-result.score, result.doc_id))
    return results[:limit]
