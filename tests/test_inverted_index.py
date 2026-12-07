import pytest

from minisearch.documents import DocumentCollection
from minisearch.inverted_index import InvertedIndex


def test_index_finds_documents():
    docs = DocumentCollection()
    docs.add("1", "Python programming")
    docs.add("2", "Java Python")
    docs.add("3", "Cats sleep")

    index = InvertedIndex(docs)

    assert index.lookup("python") == {"1", "2"}
    assert index.lookup("java") == {"2"}
    assert index.lookup("cats") == {"3"}


def test_missing_word():
    docs = DocumentCollection()
    docs.add("1", "Python programming")

    index = InvertedIndex(docs)

    assert index.lookup("banana") == set()


def test_case_insensitive_lookup():
    docs = DocumentCollection()
    docs.add("1", "Python programming")

    index = InvertedIndex(docs)

    assert index.lookup("PYTHON") == {"1"}


def test_repeated_words_only_index_once():
    docs = DocumentCollection()
    docs.add("1", "python python python")

    index = InvertedIndex(docs)

    assert index.lookup("python") == {"1"}


def test_lookup_cannot_modify_index():
    docs = DocumentCollection()
    docs.add("1", "Python programming")

    index = InvertedIndex(docs)

    result = index.lookup("python")
    result.clear()

    assert index.lookup("python") == {"1"}


# --- Cached statistics for ranking --------------------------------------------


def test_postings_store_term_counts():
    docs = DocumentCollection()
    docs.add("1", "python python java")
    docs.add("2", "Python")

    index = InvertedIndex(docs)

    assert index.postings("python") == {"1": 2, "2": 1}
    assert index.postings("PYTHON") == {"1": 2, "2": 1}
    assert index.postings("java") == {"1": 1}
    assert index.postings("banana") == {}


def test_document_lengths_and_totals():
    docs = DocumentCollection()
    docs.add("1", "python python java")
    docs.add("2", "Hello, world!")

    index = InvertedIndex(docs)

    assert index.doc_length("1") == 3
    assert index.doc_length("2") == 2
    assert index.document_count() == 2
    assert index.total_length() == 5


def test_document_without_tokens_is_counted_with_length_zero():
    docs = DocumentCollection()
    docs.add("1", "python")
    docs.add("2", "!!! ???")

    index = InvertedIndex(docs)

    assert index.document_count() == 2
    assert index.doc_length("2") == 0
    assert index.total_length() == 1


def test_add_document_updates_statistics():
    docs = DocumentCollection()
    docs.add("1", "python java")
    index = InvertedIndex(docs)

    index.add_document("2", "python python python")

    assert index.postings("python") == {"1": 1, "2": 3}
    assert index.document_count() == 2
    assert index.total_length() == 5


def test_adding_same_document_twice_is_rejected():
    docs = DocumentCollection()
    docs.add("1", "python")
    index = InvertedIndex(docs)

    with pytest.raises(ValueError, match="already indexed"):
        index.add_document("1", "python")

    assert index.postings("python") == {"1": 1}
    assert index.total_length() == 1


def test_postings_cannot_modify_index():
    docs = DocumentCollection()
    docs.add("1", "python")
    index = InvertedIndex(docs)

    result = index.postings("python")
    result["1"] = 99
    result["2"] = 1

    assert index.postings("python") == {"1": 1}


def test_unicode_lookup_and_postings():
    docs = DocumentCollection()
    docs.add("1", "Straße")

    index = InvertedIndex(docs)

    assert index.lookup("STRASSE") == {"1"}
    assert index.lookup("Straße") == {"1"}
    assert index.postings("Straße") == {"1": 1}
