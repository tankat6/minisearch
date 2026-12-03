
import pytest

from minisearch.documents import DocumentCollection
from minisearch.inverted_index import InvertedIndex
from minisearch.tfidf_search import tfidf_search


@pytest.fixture
def docs():
    collection = DocumentCollection()
    collection.add("1", "python python python database")
    collection.add("2", "python programming tutorial")
    collection.add("3", "database design tutorial")
    return collection


def test_matching_documents(docs):
    index = InvertedIndex(docs)

    results = tfidf_search(docs, index, "python")

    assert {result.doc_id for result in results} == {"1", "2"}


def test_term_frequency_affects_ranking(docs):
    index = InvertedIndex(docs)

    results = tfidf_search(docs, index, "python")

    assert results[0].doc_id == "1"


def test_no_matches(docs):
    index = InvertedIndex(docs)

    assert tfidf_search(docs, index, "banana") == []


def test_empty_query(docs):
    index = InvertedIndex(docs)

    assert tfidf_search(docs, index, "") == []


def test_result_limit(docs):
    index = InvertedIndex(docs)

    results = tfidf_search(docs, index, "python", limit=1)

    assert len(results) == 1
    assert results[0].doc_id == "1"


def test_invalid_limit(docs):
    index = InvertedIndex(docs)

    with pytest.raises(ValueError):
        tfidf_search(docs, index, "python", limit=0)


def test_scores_are_positive(docs):
    index = InvertedIndex(docs)

    results = tfidf_search(docs, index, "database")

    assert all(result.score > 0 for result in results)
