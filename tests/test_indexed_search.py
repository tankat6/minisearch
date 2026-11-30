
import pytest

from minisearch.documents import DocumentCollection
from minisearch.inverted_index import InvertedIndex
from minisearch.indexed_search import indexed_keyword_search
from minisearch.keyword import keyword_search


@pytest.fixture
def docs():
    collection = DocumentCollection()
    collection.add("1", "Python is a programming language")
    collection.add("2", "Java and Python are popular languages")
    collection.add("3", "Cats sleep during the day")
    return collection


@pytest.mark.parametrize("query", [
    "java python",
    "python",
    "cats day",
    "banana",
    "",
    "PYTHON",
    "python python java",
])
def test_index_matches_original_search(docs, query):
    index = InvertedIndex(docs)

    expected = keyword_search(docs, query)
    actual = indexed_keyword_search(index, query)

    assert actual == expected


def test_result_limit(docs):
    index = InvertedIndex(docs)

    assert indexed_keyword_search(
        index, "python", limit=1
    ) == keyword_search(docs, "python", limit=1)


def test_invalid_limit(docs):
    index = InvertedIndex(docs)

    with pytest.raises(ValueError):
        indexed_keyword_search(index, "python", limit=0)
