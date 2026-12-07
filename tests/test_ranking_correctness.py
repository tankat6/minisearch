"""Ranking correctness for the cached BM25 and TF-IDF implementations.

The reference functions below compute each formula the slow, obvious
way, by re-tokenizing every document on every query, as the code did
before caching. The fast versions must give the same ranking and scores.
"""

import math

import pytest

from minisearch.bm25 import bm25_search
from minisearch.documents import DocumentCollection
from minisearch.engine import SearchEngine
from minisearch.inverted_index import InvertedIndex
from minisearch.tfidf_search import tfidf_search
from minisearch.tokenizer import tokenize


# --- Slow reference implementations -------------------------------------------

def reference_bm25(texts, query, k1=1.5, b=0.75):
    """Return [(doc_id, score)] best first, computed straight from the formula."""
    tokens = {doc_id: tokenize(text) for doc_id, text in texts.items()}
    total_docs = len(tokens)
    avg_length = sum(len(words) for words in tokens.values()) / total_docs

    scores = {}
    for term in set(tokenize(query)):
        matching = [doc_id for doc_id, words in tokens.items() if term in words]
        if not matching:
            continue
        df = len(matching)
        idf = math.log(1 + (total_docs - df + 0.5) / (df + 0.5))
        for doc_id in matching:
            tf = tokens[doc_id].count(term)
            length_norm = 1 - b + b * len(tokens[doc_id]) / avg_length
            score = idf * (tf * (k1 + 1) / (tf + k1 * length_norm))
            scores[doc_id] = scores.get(doc_id, 0.0) + score

    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def reference_tfidf(texts, query):
    """Return [(doc_id, score)] best first, computed straight from the formula."""
    tokens = {doc_id: tokenize(text) for doc_id, text in texts.items()}
    total_docs = len(tokens)

    scores = {}
    for term in set(tokenize(query)):
        matching = [doc_id for doc_id, words in tokens.items() if term in words]
        if not matching:
            continue
        idf = math.log((total_docs + 1) / (len(matching) + 1)) + 1
        for doc_id in matching:
            tf = tokens[doc_id].count(term) / len(tokens[doc_id])
            scores[doc_id] = scores.get(doc_id, 0.0) + tf * idf

    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def assert_matches_reference(results, expected):
    assert [result.doc_id for result in results] == [doc_id for doc_id, _ in expected]
    assert [result.score for result in results] == pytest.approx(
        [score for _, score in expected]
    )


def build(texts):
    collection = DocumentCollection()
    for doc_id, text in texts.items():
        collection.add(doc_id, text)
    return collection, InvertedIndex(collection)


TEXTS = {
    "1": "Python is a programming language",
    "2": "Java and Python are popular languages",
    "3": "Machine learning uses data and algorithms",
    "4": "Python python PYTHON for data science",
    "5": "A long document about many things: databases, compilers, networks, "
         "operating systems, graphics, and a little Python at the very end",
    "6": "!!! ???",  # no tokens: counts as a document with length 0
    "7": "Café Müller serves coffee and data",
}

QUERIES = [
    "python",
    "data",
    "python data",
    "PYTHON python",
    "and",
    "müller CAFÉ",
    "machine learning algorithms",
    "banana",
    "",
]


# --- Hand-computed scores -------------------------------------------------------

def test_bm25_hand_computed_scores():
    collection, index = build({
        "1": "Python is a programming language",       # 5 tokens
        "2": "Java and Python are popular languages",  # 6 tokens
        "3": "Machine learning uses data and algorithms",  # 6 tokens
    })
    idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
    avg_length = 17 / 3

    def expected(length):
        length_norm = 1 - 0.75 + 0.75 * length / avg_length
        return idf * (1 * 2.5 / (1 + 1.5 * length_norm))

    results = bm25_search(collection, index, "python")

    assert [r.doc_id for r in results] == ["1", "2"]
    assert results[0].score == pytest.approx(expected(5))
    assert results[1].score == pytest.approx(expected(6))
    assert round(results[0].score, 4) == 0.4963  # the value the API returns


def test_tfidf_hand_computed_scores():
    collection, index = build({
        "1": "python python python database",
        "2": "python programming tutorial",
        "3": "database design tutorial",
    })
    idf = math.log((3 + 1) / (2 + 1)) + 1

    results = tfidf_search(collection, index, "python")

    assert [r.doc_id for r in results] == ["1", "2"]
    assert results[0].score == pytest.approx(3 / 4 * idf)
    assert results[1].score == pytest.approx(1 / 3 * idf)


# --- Formula behavior -------------------------------------------------------------

def test_bm25_shorter_document_ranks_higher():
    collection, index = build({
        "long": "python filler filler filler filler",
        "short": "python",
    })

    results = bm25_search(collection, index, "python")

    assert [r.doc_id for r in results] == ["short", "long"]


def test_bm25_without_length_normalization_ties_by_doc_id():
    collection, index = build({
        "b": "python filler filler filler filler",
        "a": "python",
    })

    results = bm25_search(collection, index, "python", b=0)

    assert results[0].score == pytest.approx(results[1].score)
    assert [r.doc_id for r in results] == ["a", "b"]


@pytest.mark.parametrize("search", [bm25_search, tfidf_search])
def test_rare_term_outranks_common_term(search):
    collection, index = build({
        "1": "python code",
        "2": "python data",
        "3": "rust code",
    })

    results = search(collection, index, "python rust")

    assert results[0].doc_id == "3"


# --- Agreement with the slow reference ------------------------------------------

@pytest.mark.parametrize("query", QUERIES)
def test_bm25_matches_reference(query):
    collection, index = build(TEXTS)

    results = bm25_search(collection, index, query, limit=100)

    assert_matches_reference(results, reference_bm25(TEXTS, query))


@pytest.mark.parametrize("k1, b", [(0.5, 0.0), (1.2, 0.3), (2.0, 1.0)])
def test_bm25_parameters_match_reference(k1, b):
    collection, index = build(TEXTS)

    results = bm25_search(collection, index, "python data", limit=100, k1=k1, b=b)

    assert_matches_reference(results, reference_bm25(TEXTS, "python data", k1, b))


@pytest.mark.parametrize("query", QUERIES)
def test_tfidf_matches_reference(query):
    collection, index = build(TEXTS)

    results = tfidf_search(collection, index, query, limit=100)

    assert_matches_reference(results, reference_tfidf(TEXTS, query))


@pytest.mark.parametrize("search", [bm25_search, tfidf_search])
def test_limit_keeps_the_top_results(search):
    collection, index = build(TEXTS)

    everything = search(collection, index, "python data", limit=100)
    top_two = search(collection, index, "python data", limit=2)

    assert top_two == everything[:2]


# --- Documents added after the engine is created -----------------------------------

def test_engine_matches_reference_after_every_add():
    engine = SearchEngine()
    added = {}

    for doc_id, text in TEXTS.items():
        engine.add(doc_id, text)
        added[doc_id] = text

        for query in ["python", "data", "python data"]:
            assert_matches_reference(
                engine.bm25_search(query, limit=100), reference_bm25(added, query)
            )
            assert_matches_reference(
                engine.tfidf_search(query, limit=100), reference_tfidf(added, query)
            )


def test_adding_a_document_updates_existing_scores():
    # A new document changes the document count (so IDF) and the average
    # length (so BM25's length normalization) for documents already indexed.
    engine = SearchEngine()
    engine.add("1", "python tutorial")
    engine.add("2", "java tutorial")

    bm25_before = engine.bm25_search("python")[0].score
    tfidf_before = engine.tfidf_search("python")[0].score

    engine.add("3", "a much longer document about databases and compilers")

    texts = {
        "1": "python tutorial",
        "2": "java tutorial",
        "3": "a much longer document about databases and compilers",
    }
    bm25_after = engine.bm25_search("python")[0].score
    tfidf_after = engine.tfidf_search("python")[0].score

    assert bm25_after != pytest.approx(bm25_before)
    assert tfidf_after != pytest.approx(tfidf_before)
    assert bm25_after == pytest.approx(reference_bm25(texts, "python")[0][1])
    assert tfidf_after == pytest.approx(reference_tfidf(texts, "python")[0][1])


def test_new_document_can_take_the_top_spot():
    engine = SearchEngine()
    engine.add("1", "python and many other words in this document")

    engine.add("2", "python python")

    assert [r.doc_id for r in engine.bm25_search("python")] == ["2", "1"]
    assert [r.doc_id for r in engine.tfidf_search("python")] == ["2", "1"]