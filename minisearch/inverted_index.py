
from minisearch.documents import DocumentCollection
from minisearch.tokenizer import tokenize


class InvertedIndex:
    def __init__(self, collection: DocumentCollection) -> None:
        self.index: dict[str, set[str]] = {}

        for document in collection:
            self.add_document(document.doc_id, document.text)

    def add_document(self, doc_id: str, text: str) -> None:
        words = set(tokenize(text))

        for word in words:
            if word not in self.index:
                self.index[word] = set()

            self.index[word].add(doc_id)

    def lookup(self, word: str) -> set[str]:
        return set(self.index.get(word.lower(), set()))
