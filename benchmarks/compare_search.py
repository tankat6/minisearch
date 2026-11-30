from time import perf_counter

from minisearch.documents import DocumentCollection
from minisearch.inverted_index import InvertedIndex
from minisearch.indexed_search import indexed_keyword_search
from minisearch.keyword import keyword_search


def measure(search_fn, rounds=100):
    start = perf_counter()

    for _ in range(rounds):
        search_fn()

    return (perf_counter() - start) / rounds * 1000


def main():
    docs = DocumentCollection()

    for i in range(5000):
        docs.add(
            str(i),
            f"Document {i} about programming and databases"
        )

    docs.add("special", "neural networks and embeddings")

    index = InvertedIndex(docs)
    query = "neural embeddings"

    old = lambda: keyword_search(docs, query)
    new = lambda: indexed_keyword_search(index, query)

    assert old() == new()

    old()  # Warm up
    new()

    old_ms = measure(old)
    new_ms = measure(new)

    print(f"Linear search:  {old_ms:.4f} ms")
    print(f"Indexed search: {new_ms:.4f} ms")
    print(f"Speedup: {old_ms / new_ms:.2f}x")


if __name__ == "__main__":
    main()