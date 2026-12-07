"""Compare the original BM25/TF-IDF code with the cached versions.

Run from the project root:

    python -m benchmarks.compare_ranking

The two `original_*` functions below are frozen copies of the code
before term counts and document lengths were cached in the index. They
re-tokenize documents on every search. They still run, because the
index's lookup() method works the same as before.
"""

import math
import random
from collections import Counter
from time import perf_counter

from minisearch.bm25 import bm25_search
from minisearch.documents import DocumentCollection
from minisearch.inverted_index import InvertedIndex
from minisearch.keyword import SearchResult
from minisearch.tfidf import tfidf_score
from minisearch.tfidf_search import tfidf_search
from minisearch.tokenizer import tokenize


# --- Original implementations (before caching) ---------------------------------

def original_bm25_search(collection, index, query, limit=10, k1=1.5, b=0.75):
    documents = list(collection)
    total_docs = len(documents)
    if total_docs == 0:
        return []

    lengths = {doc.doc_id: len(tokenize(doc.text)) for doc in documents}
    avg_length = sum(lengths.values()) / total_docs
    if avg_length == 0:
        return []

    scores = {}
    for term in set(tokenize(query)):
        matching_docs = index.lookup(term)
        df = len(matching_docs)
        if df == 0:
            continue
        idf = math.log(1 + (total_docs - df + 0.5) / (df + 0.5))
        for doc_id in matching_docs:
            counts = Counter(tokenize(collection.get(doc_id).text))
            tf = counts[term]
            length_norm = 1 - b + b * lengths[doc_id] / avg_length
            score = idf * (tf * (k1 + 1) / (tf + k1 * length_norm))
            scores[doc_id] = scores.get(doc_id, 0.0) + score

    results = [SearchResult(doc_id, score) for doc_id, score in scores.items()]
    results.sort(key=lambda result: (-result.score, result.doc_id))
    return results[:limit]


def original_tfidf_search(collection, index, query, limit=10):
    query_terms = set(tokenize(query))
    if not query_terms:
        return []

    total_docs = sum(1 for _ in collection)
    scores = {}
    for term in query_terms:
        matching_docs = index.lookup(term)
        for doc_id in matching_docs:
            score = tfidf_score(
                collection.get(doc_id).text, term, total_docs, len(matching_docs)
            )
            scores[doc_id] = scores.get(doc_id, 0.0) + score

    results = [SearchResult(doc_id, score) for doc_id, score in scores.items()]
    results.sort(key=lambda result: (-result.score, result.doc_id))
    return results[:limit]


# --- Benchmark ---------------------------------------------------------------------

def make_documents(num_docs, seed=0):
    """Build a collection of random documents.

    Word i is picked with weight 1 / (i + 1), so a few words appear in
    most documents and most words are rare, like real text.
    """
    rng = random.Random(seed)
    vocabulary = [f"word{i}" for i in range(2000)]
    weights = [1 / (i + 1) for i in range(len(vocabulary))]

    collection = DocumentCollection()
    for doc_id in range(num_docs):
        length = rng.randint(20, 200)
        collection.add(str(doc_id), " ".join(rng.choices(vocabulary, weights, k=length)))
    return collection


def average_ms(function, rounds):
    start = perf_counter()
    for _ in range(rounds):
        function()
    return (perf_counter() - start) / rounds * 1000


def as_pairs(results):
    return [(result.doc_id, result.score) for result in results]


QUERIES = {
    "rare term": "word1500",
    "common term": "word0",
    "three terms": "word0 word50 word1500",
    "no match": "banana",
}


def main():
    for num_docs in (1_000, 10_000):
        collection = make_documents(num_docs)

        start = perf_counter()
        index = InvertedIndex(collection)
        build_ms = (perf_counter() - start) * 1000

        print(f"\n{num_docs:,} documents (index built in {build_ms:,.0f} ms)")
        print(f"{'algorithm':<8} {'query':<12} {'original':>12} {'cached':>10} {'speedup':>9}")

        for name, original, cached in [
            ("BM25", original_bm25_search, bm25_search),
            ("TF-IDF", original_tfidf_search, tfidf_search),
        ]:
            for label, query in QUERIES.items():
                old = lambda: original(collection, index, query)
                new = lambda: cached(collection, index, query)

                # Same documents, same order, exactly the same scores.
                assert as_pairs(old()) == as_pairs(new()), (name, query)

                old_ms = average_ms(old, rounds=3)
                new_ms = average_ms(new, rounds=50)
                print(
                    f"{name:<8} {label:<12} {old_ms:>9.2f} ms {new_ms:>7.2f} ms"
                    f" {old_ms / new_ms:>8.0f}x"
                )


if __name__ == "__main__":
    main()