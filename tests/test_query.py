import pytest

from minisearch.engine import SearchEngine
from minisearch.query import BM25, PHRASE, parse_query, run_search


# --- parse_query ------------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ('"machine learning"', (PHRASE, "machine learning")),
    ('  "machine learning"  ', (PHRASE, "machine learning")),
    ('"python"', (PHRASE, "python")),
    ('""', (PHRASE, "")),
])
def test_one_quoted_section_is_a_phrase(raw, expected):
    assert parse_query(raw) == expected


@pytest.mark.parametrize("raw, expected", [
    ("python", (BM25, "python")),
    ("  java python  ", (BM25, "java python")),
    ("", (BM25, "")),
    ("   ", (BM25, "")),
])
def test_unquoted_query_uses_bm25(raw, expected):
    assert parse_query(raw) == expected


@pytest.mark.parametrize("raw", [
    '"machine" and "data"',         # several quoted sections
    '"machine learning" "data"',    # two phrases side by side
    '"machine learning" python',    # phrase plus extra words
    'python "machine learning"',
    '"machine learning',            # unbalanced quotes
    'machine learning"',
    '"',                            # a lone quote mark
    '"a "b" c"',                    # nested quotes
])
def test_anything_else_with_quotes_uses_bm25(raw):
    mode, _ = parse_query(raw)
    assert mode == BM25


# --- run_search ---------------------------------------------------------------

@pytest.fixture
def engine():
    search_engine = SearchEngine()
    search_engine.add("1", "Python is a programming language")
    search_engine.add("2", "Java and Python are popular languages")
    search_engine.add("3", "Machine learning uses data and algorithms")
    search_engine.add("4", "learning about a machine")
    return search_engine


def ids(results):
    return [result.doc_id for result in results]


def test_phrase_query_runs_phrase_search(engine):
    mode, results = run_search(engine, '"machine learning"')

    assert mode == PHRASE
    assert ids(results) == ["3"]  # doc 4 has both words, but not in order


def test_plain_query_runs_bm25(engine):
    mode, results = run_search(engine, "machine learning")

    assert mode == BM25
    assert set(ids(results)) == {"3", "4"}
    assert results == engine.bm25_search("machine learning")


def test_several_quoted_sections_search_all_words(engine):
    # Regression: this used to become the phrase `machine" and "data`,
    # which matched nothing.
    mode, results = run_search(engine, '"machine" and "data"')

    assert mode == BM25
    assert results == engine.bm25_search("machine and data")
    assert "3" in ids(results)


def test_limit_is_passed_to_both_searches(engine):
    _, bm25_results = run_search(engine, "python", limit=1)
    _, phrase_results = run_search(engine, '"python"', limit=1)

    assert len(bm25_results) == 1
    assert len(phrase_results) == 1


def test_empty_queries_return_no_results(engine):
    assert run_search(engine, "") == (BM25, [])
    assert run_search(engine, '""') == (PHRASE, [])
    assert run_search(engine, '"') == (BM25, [])