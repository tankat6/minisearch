
import pytest

from minisearch.documents import DocumentCollection
from minisearch.phrase_search import phrase_search


@pytest.fixture
def docs():
    collection = DocumentCollection()
    collection.add("1", "machine learning is useful")
    collection.add("2", "learning about a machine")
    collection.add("3", "machine learning machine learning")
    collection.add("4", "deep learning and machine vision")
    return collection


def test_exact_phrase(docs):
    results = phrase_search(docs, "machine learning")
    assert [r.doc_id for r in results] == ["3", "1"]


def test_wrong_order(docs):
    results = phrase_search(docs, "learning machine")
    assert [r.doc_id for r in results] == ["3"]


def test_case_insensitive(docs):
    results = phrase_search(docs, "MACHINE LEARNING")
    assert len(results) == 2


def test_no_matches(docs):
    assert phrase_search(docs, "artificial intelligence") == []


def test_empty_phrase(docs):
    assert phrase_search(docs, "") == []


def test_phrase_count(docs):
    results = phrase_search(docs, "machine learning")
    assert results[0].score == 2


def test_limit(docs):
    results = phrase_search(docs, "machine learning", limit=1)
    assert len(results) == 1
    assert results[0].doc_id == "3"


def test_invalid_limit(docs):
    with pytest.raises(ValueError):
        phrase_search(docs, "machine learning", limit=0)
