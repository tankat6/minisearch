"""Documents and the collection that stores them."""

from collections.abc import Iterator
from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    """A single searchable document. Frozen, so it can't be changed after creation."""

    doc_id: str
    text: str


class DocumentCollection:
    """Stores documents by ID and remembers the order they were added."""

    def __init__(self) -> None:
        # Python dicts keep insertion order, so this is both a hash map
        # (O(1) lookup by ID) and an ordered list of documents.
        self._documents: dict[str, Document] = {}

    def add(self, doc_id: str, text: str) -> Document:
        """Add a document. Raises ValueError for blank input or a duplicate ID."""
        if not doc_id.strip():
            raise ValueError("doc_id must not be empty")
        if not text.strip():
            raise ValueError(f"document {doc_id!r} has no text")
        if doc_id in self._documents:
            raise ValueError(f"duplicate doc_id: {doc_id!r}")

        document = Document(doc_id=doc_id, text=text)
        self._documents[doc_id] = document
        return document

    def get(self, doc_id: str) -> Document | None:
        """Return the document with this ID, or None if it doesn't exist."""
        return self._documents.get(doc_id)

    def __len__(self) -> int:
        return len(self._documents)

    def __iter__(self) -> Iterator[Document]:
        return iter(self._documents.values())