
"""Search engine for managing documents and running searches."""

from minisearch.bm25 import bm25_search
from minisearch.documents import Document, DocumentCollection
from minisearch.indexed_search import indexed_keyword_search
from minisearch.inverted_index import InvertedIndex
from minisearch.keyword import SearchResult
from minisearch.phrase_search import phrase_search
from minisearch.tfidf_search import tfidf_search


class SearchEngine:
    def __init__(self) -> None:
        self._collection = DocumentCollection()
        self._index = InvertedIndex(self._collection)

    def add(self, doc_id: str, text: str) -> Document:
        document = self._collection.add(doc_id, text)
        self._index.add_document(document.doc_id, document.text)
        return document

    def get(self, doc_id: str) -> Document | None:
        return self._collection.get(doc_id)

    def __len__(self) -> int:
        return len(self._collection)

    def keyword_search(self, query: str, limit: int = 10) -> list[SearchResult]:
        return indexed_keyword_search(self._index, query, limit)

    def tfidf_search(self, query: str, limit: int = 10) -> list[SearchResult]:
        return tfidf_search(self._collection, self._index, query, limit)

    def bm25_search(
        self,
        query: str,
        limit: int = 10,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> list[SearchResult]:
        return bm25_search(self._collection, self._index, query, limit, k1, b)

    def phrase_search(self, phrase: str, limit: int = 10) -> list[SearchResult]:
        return phrase_search(self._collection, phrase, limit)
