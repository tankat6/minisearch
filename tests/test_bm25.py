
import pytest

from minisearch.bm25 import bm25_search
from minisearch.documents import DocumentCollection
from minisearch.inverted_index import InvertedIndex


@pytest.fixture
def docs():
    collection = DocumentCollection()
    collection.add("1", "python python python database")
    collection.add("2", "python programming tutorial")
    collection.add("3", "database design tutorial")
    return collection


def test_matching_documents(docs):
    index = InvertedIndex(docs)
    results = bm25_search(docs, index, "python")
    assert {r.doc_id for r in results} == {"1", "2"}


def test_term_frequency_ranking(docs):
    index = InvertedIndex(docs)
    results = bm25_search(docs, index, "python")
    assert results[0].doc_id == "1"


def test_no_matches(docs):
    index = InvertedIndex(docs)
    assert bm25_search(docs, index, "banana") == []


def test_empty_query(docs):
    index = InvertedIndex(docs)
    assert bm25_search(docs, index, "") == []


def test_result_limit(docs):
    index = InvertedIndex(docs)
    results = bm25_search(docs, index, "python", limit=1)
    assert len(results) == 1


def test_invalid_limit(docs):
    index = InvertedIndex(docs)
    with pytest.raises(ValueError):
        bm25_search(docs, index, "python", limit=0)


def test_invalid_parameters(docs):
    index = InvertedIndex(docs)

    with pytest.raises(ValueError):
        bm25_search(docs, index, "python", k1=0)

    with pytest.raises(ValueError):
        bm25_search(docs, index, "python", b=1.5)


def test_positive_scores(docs):
    index = InvertedIndex(docs)
    results = bm25_search(docs, index, "database")
    assert all(r.score > 0 for r in results)
