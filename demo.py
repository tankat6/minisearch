from minisearch.phrase_search import phrase_search
from minisearch.documents import DocumentCollection
from minisearch.inverted_index import InvertedIndex
from minisearch.tfidf_search import tfidf_search
def main() -> None:
    docs = DocumentCollection()

    docs.add("1", "Python is a programming language")
    docs.add("2", "Java and Python are popular languages")
    docs.add("3", "Cats sleep during the day")

    index = InvertedIndex(docs)

    print("MiniSearch")
    print("Type 'quit' to exit.")

    while True:
        query = input("\nSearch: ").strip()

        if query.lower() == "quit":
            break

        if query.startswith('"') and query.endswith('"'):
            results = phrase_search(docs, query[1:-1])
        else:
            results = tfidf_search(docs, index, query)
        if not results:
            print("No results found.")
            continue

        for result in results:
            document = docs.get(result.doc_id)
            if document is not None:
                print(f"[Score: {result.score:.3f}] {document.text}")


if __name__ == "__main__":
    main()