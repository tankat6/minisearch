from minisearch.documents import DocumentCollection
from minisearch.keyword import keyword_search


def main() -> None:
    docs = DocumentCollection()

    docs.add("1", "Python is a programming language")
    docs.add("2", "Java and Python are popular languages")
    docs.add("3", "Cats sleep during the day")

    print("MiniSearch")
    print("Type 'quit' to exit.")

    while True:
        query = input("\nSearch: ").strip()

        if query.lower() == "quit":
            break

        results = keyword_search(docs, query)

        if not results:
            print("No results found.")
            continue

        for result in results:
            document = docs.get(result.doc_id)
            if document is not None:
                print(f"[Score: {result.score}] {document.text}")


if __name__ == "__main__":
    main()