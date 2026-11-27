import pytest

from minisearch.documents import DocumentCollection
from minisearch.keyword import SearchResult, keyword_search
from minisearch.tokenizer import tokenize


@pytest.fixture
def collection() -> DocumentCollection:
    docs = DocumentCollection()
    docs.add("d1", "Python is a programming language.")
    docs.add("d2", "Java and Python are both popular languages.")
    docs.add("d3", "Cats sleep most of the day.")
    return docs


def test_tokenize_lowercases_and_strips_punctuation() -> None:
    assert tokenize("Hello, World! Python 3") == ["hello", "world", "python", "3"]


def test_document_matching_more_terms_ranks_first(collection: DocumentCollection) -> None:
    # d2 contains both "java" and "python"; d1 only contains "python".
    results = keyword_search(collection, "java python")

    assert results == [SearchResult("d2", 2), SearchResult("d1", 1)]


def test_search_is_case_insensitive(collection: DocumentCollection) -> None:
    assert [r.doc_id for r in keyword_search(collection, "CATS")] == ["d3"]


def test_ties_are_ordered_by_doc_id(collection: DocumentCollection) -> None:
    results = keyword_search(collection, "python")
    assert [r.doc_id for r in results] == ["d1", "d2"]


def test_repeated_query_words_count_once(collection: DocumentCollection) -> None:
    assert keyword_search(collection, "python python python")[0].score == 1


def test_no_matches_returns_empty_list(collection: DocumentCollection) -> None:
    assert keyword_search(collection, "rust") == []


@pytest.mark.parametrize("query", ["", "   ", "!!!"])
def test_empty_query_returns_empty_list(collection: DocumentCollection, query: str) -> None:
    assert keyword_search(collection, query) == []


def test_limit_caps_number_of_results(collection: DocumentCollection) -> None:
    assert len(keyword_search(collection, "python", limit=1)) == 1


def test_invalid_limit_raises(collection: DocumentCollection) -> None:
    with pytest.raises(ValueError):
        keyword_search(collection, "python", limit=0)


def test_empty_collection_returns_empty_list() -> None:
    assert keyword_search(DocumentCollection(), "python") == []

def test_multiple_matching_terms(collection):
    results = keyword_search(collection, "day cats")

    assert results == [SearchResult("d3", 2)]

def test_result_limit_preserves_ranking(collection):
    results = keyword_search(collection, "java python", limit=1)

    assert results == [SearchResult("d2", 2)]
    