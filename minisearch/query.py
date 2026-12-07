"""Turn a raw query string into a search, shared by the API and the demo."""

from minisearch.engine import SearchEngine
from minisearch.keyword import SearchResult

BM25 = "bm25"
PHRASE = "phrase"


def parse_query(raw_query: str) -> tuple[str, str]:
    """Decide how to search for `raw_query`. Returns (mode, text).

    A query wrapped in one pair of double quotes, like "machine learning",
    is an exact phrase search for the text inside the quotes.

    Anything else uses BM25, including a query with several quoted parts,
    like "machine" and "data". Treating that as one phrase would search
    for the words `machine and data` in a row, which is almost never what
    the user meant. The tokenizer ignores the quote marks, so BM25 simply
    searches for all the words.
    """
    query = raw_query.strip()

    is_one_quoted_phrase = (
        len(query) >= 2
        and query.startswith('"')
        and query.endswith('"')
        and query.count('"') == 2
    )

    if is_one_quoted_phrase:
        return PHRASE, query[1:-1]
    return BM25, query


def run_search(
    engine: SearchEngine, raw_query: str, limit: int = 10
) -> tuple[str, list[SearchResult]]:
    """Parse `raw_query` and run the matching search. Returns (mode, results)."""
    mode, text = parse_query(raw_query)

    if mode == PHRASE:
        return mode, engine.phrase_search(text, limit)
    return mode, engine.bm25_search(text, limit)