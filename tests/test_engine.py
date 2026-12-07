import pytest

from minisearch.bm25 import bm25_search
from minisearch.documents import DocumentCollection
from minisearch.engine import SearchEngine
from minisearch.inverted_index import InvertedIndex
from minisearch.phrase_search import phrase_search
from minisearch.tfidf_search import tfidf_search


@pytest.fixture
def engine():
    search_engine = SearchEngine()
    search_engine.add("1", "python python python database")
    search_engine.add("2", "python programming tutorial")
    search_engine.add("3", "database design tutorial")
    return search_engine


def ids(results):
    return [result.doc_id for result in results]


# --- Adding documents -----------------------------------------------------

def test_add_returns_document_and_stores_it(engine):
    document = engine.add("4", "Rust is fast")

    assert document.doc_id == "4"
    assert engine.get("4") == document
    assert len(engine) == 4


def test_get_missing_document_returns_none(engine):
    assert engine.get("nope") is None


# --- Synchronization: documents added later are searchable ------------------

def test_document_added_after_a_search_is_found(engine):
    # Previously, an index built before this add() would never see doc 4.
    assert engine.bm25_search("rust") == []

    engine.add("4", "Rust is fast")

    assert ids(engine.bm25_search("rust")) == ["4"]
    assert ids(engine.tfidf_search("rust")) == ["4"]
    assert ids(engine.keyword_search("rust")) == ["4"]
    assert ids(engine.phrase_search("rust is fast")) == ["4"]


def test_later_document_joins_existing_results(engine):
    assert set(ids(engine.bm25_search("tutorial"))) == {"2", "3"}

    engine.add("4", "tutorial")

    assert set(ids(engine.bm25_search("tutorial"))) == {"2", "3", "4"}


def test_scores_match_an_index_built_from_scratch(engine):
    # Adding one at a time must give exactly the same scores as building
    # the collection and index in one go.
    engine.add("4", "python tutorial for beginners")

    collection = DocumentCollection()
    collection.add("1", "python python python database")
    collection.add("2", "python programming tutorial")
    collection.add("3", "database design tutorial")
    collection.add("4", "python tutorial for beginners")
    index = InvertedIndex(collection)

    assert engine.bm25_search("python tutorial") == bm25_search(
        collection, index, "python tutorial"
    )
    assert engine.tfidf_search("python tutorial") == tfidf_search(
        collection, index, "python tutorial"
    )
    assert engine.phrase_search("python tutorial") == phrase_search(
        collection, "python tutorial"
    )


# --- Rejected documents leave the engine unchanged --------------------------

def test_duplicate_id_is_rejected(engine):
    with pytest.raises(ValueError, match="duplicate"):
        engine.add("1", "banana")

    assert engine.get("1").text == "python python python database"
    assert len(engine) == 3


def test_rejected_duplicate_is_not_indexed(engine):
    # If the index were updated before the duplicate check, "banana"
    # would point to doc 1, whose text doesn't contain it.
    with pytest.raises(ValueError):
        engine.add("1", "banana")

    assert engine.bm25_search("banana") == []
    assert engine.tfidf_search("banana") == []
    assert engine.keyword_search("banana") == []


@pytest.mark.parametrize("doc_id, text", [
    ("", "banana"),
    ("   ", "banana"),
    ("4", ""),
    ("4", "   "),
])
def test_blank_id_or_text_is_rejected(engine, doc_id, text):
    with pytest.raises(ValueError):
        engine.add(doc_id, text)

    assert len(engine) == 3
    assert engine.keyword_search("banana") == []


def test_engine_still_works_after_a_rejected_add(engine):
    with pytest.raises(ValueError):
        engine.add("1", "duplicate")

    engine.add("4", "banana bread")

    assert ids(engine.bm25_search("banana")) == ["4"]


# --- Edge cases -------------------------------------------------------------

def test_empty_engine_returns_no_results():
    empty = SearchEngine()

    assert len(empty) == 0
    assert empty.keyword_search("python") == []
    assert empty.tfidf_search("python") == []
    assert empty.bm25_search("python") == []
    assert empty.phrase_search("python") == []


def test_empty_query_returns_no_results(engine):
    assert engine.bm25_search("") == []
    assert engine.tfidf_search("") == []
    assert engine.keyword_search("") == []
    assert engine.phrase_search("") == []


def test_document_with_only_punctuation_is_stored_but_not_matched():
    search_engine = SearchEngine()
    search_engine.add("1", "!!! ???")
    search_engine.add("2", "python")

    assert len(search_engine) == 2
    assert ids(search_engine.bm25_search("python")) == ["2"]


def test_non_english_document_is_searchable():
    search_engine = SearchEngine()
    search_engine.add("1", "Café Müller in Berlin")

    assert ids(search_engine.bm25_search("MÜLLER")) == ["1"]


def test_search_options_are_passed_through(engine):
    assert len(engine.bm25_search("python", limit=1)) == 1
    assert len(engine.tfidf_search("python", limit=1)) == 1

    with pytest.raises(ValueError):
        engine.bm25_search("python", k1=0)

    with pytest.raises(ValueError):
        engine.phrase_search("python", limit=0)