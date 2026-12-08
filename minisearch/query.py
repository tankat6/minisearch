
"""Query handling for the API and demo."""

from minisearch.engine import SearchEngine
from minisearch.keyword import SearchResult

BM25 = "bm25"
PHRASE = "phrase"


def parse_query(raw_query: str) -> tuple[str, str]:
    """Use phrase search for a fully quoted query, otherwise BM25."""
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
    """Run the search and return its mode and results."""
    mode, text = parse_query(raw_query)

    if mode == PHRASE:
        return mode, engine.phrase_search(text, limit)
    return mode, engine.bm25_search(text, limit)
