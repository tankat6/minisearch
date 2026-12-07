from minisearch.engine import SearchEngine
from minisearch.query import run_search


def main() -> None:
    engine = SearchEngine()

    engine.add("1", "Python is a programming language")
    engine.add("2", "Java and Python are popular languages")
    engine.add("3", "Cats sleep during the day")

    print("MiniSearch")
    print("Type 'quit' to exit.")

    while True:
        try:
            query = input("\nSearch: ").strip()
        except (EOFError, KeyboardInterrupt):
            # Ctrl-D or Ctrl-C: exit cleanly instead of showing a traceback.
            print()
            break

        if query.lower() == "quit":
            break

        _, results = run_search(engine, query)

        if not results:
            print("No results found.")
            continue

        for result in results:
            document = engine.get(result.doc_id)
            print(f"[Score: {result.score:.3f}] {document.text}")


if __name__ == "__main__":
    main()