import pytest

from minisearch.documents import DocumentCollection


def test_add_and_get_document() -> None:
    collection = DocumentCollection()
    collection.add("d1", "Python is fun")

    document = collection.get("d1")
    assert document is not None
    assert document.text == "Python is fun"
    assert len(collection) == 1


def test_get_missing_document_returns_none() -> None:
    assert DocumentCollection().get("nope") is None


def test_iteration_keeps_insertion_order() -> None:
    collection = DocumentCollection()
    collection.add("b", "second letter")
    collection.add("a", "first letter")

    assert [document.doc_id for document in collection] == ["b", "a"]


def test_duplicate_id_is_rejected() -> None:
    collection = DocumentCollection()
    collection.add("d1", "original")

    with pytest.raises(ValueError, match="duplicate"):
        collection.add("d1", "replacement")
    assert collection.get("d1").text == "original"  # unchanged


@pytest.mark.parametrize("doc_id, text", [("", "text"), ("   ", "text"), ("d1", ""), ("d1", "  ")])
def test_blank_id_or_text_is_rejected(doc_id: str, text: str) -> None:
    with pytest.raises(ValueError):
        DocumentCollection().add(doc_id, text)