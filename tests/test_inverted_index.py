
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
