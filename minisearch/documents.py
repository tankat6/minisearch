
"""Document storage."""

from collections.abc import Iterator
from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    """A searchable document with a unique ID."""

    doc_id: str
    text: str


class DocumentCollection:
    """Stores documents by ID."""

    def __init__(self) -> None:
        self._documents: dict[str, Document] = {}

    def add(self, doc_id: str, text: str) -> Document:
        """Add a document if its ID and text are valid."""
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
        return self._documents.get(doc_id)

    def __len__(self) -> int:
        return len(self._documents)

    def __iter__(self) -> Iterator[Document]:
        return iter(self._documents.values())
