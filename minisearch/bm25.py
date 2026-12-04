
import math
from collections import Counter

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
    if limit < 1:
        raise ValueError("limit must be at least 1")
    if k1 <= 0 or not 0 <= b <= 1:
        raise ValueError("invalid BM25 parameters")

    documents = list(collection)
    total_docs = len(documents)

    if total_docs == 0:
        return []

    lengths = {
        doc.doc_id: len(tokenize(doc.text))
        for doc in documents
    }

    avg_length = sum(lengths.values()) / total_docs
    if avg_length == 0:
        return []

    scores: dict[str, float] = {}

    for term in set(tokenize(query)):
        matching_docs = index.lookup(term)
        df = len(matching_docs)

        if df == 0:
            continue

        idf = math.log(
            1 + (total_docs - df + 0.5) / (df + 0.5)
        )

        for doc_id in matching_docs:
            document = collection.get(doc_id)
            counts = Counter(tokenize(document.text))
            tf = counts[term]

            length_norm = 1 - b + b * lengths[doc_id] / avg_length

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
