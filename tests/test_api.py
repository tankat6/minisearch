
import pytest
from fastapi.testclient import TestClient

from minisearch.api import app


client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_search():
    response = client.get("/search", params={"q": "python"})
    assert response.status_code == 200
    assert len(response.json()["results"]) == 2


def test_phrase_search():
    response = client.get(
        "/search", params={"q": '"machine learning"'}
    )
    assert response.status_code == 200
    assert response.json()["results"][0]["doc_id"] == "3"


def test_no_results():
    response = client.get("/search", params={"q": "banana"})
    assert response.status_code == 200
    assert response.json()["results"] == []


def test_missing_query():
    response = client.get("/search")
    assert response.status_code == 422


# --- Search mode ----------------------------------------------------------------

def test_response_includes_bm25_mode():
    response = client.get("/search", params={"q": "python"})
    assert response.json()["mode"] == "bm25"


def test_response_includes_phrase_mode():
    response = client.get("/search", params={"q": '"machine learning"'})
    body = response.json()

    assert body["mode"] == "phrase"
    assert body["query"] == '"machine learning"'


def test_result_fields():
    response = client.get("/search", params={"q": "python"})
    first = response.json()["results"][0]

    assert first == {
        "doc_id": "1",
        "score": 0.4963,
        "text": "Python is a programming language",
    }


def test_several_quoted_sections_use_bm25():
    # Regression: this used to be treated as one phrase and found nothing.
    response = client.get("/search", params={"q": '"machine" and "data"'})
    body = response.json()

    assert response.status_code == 200
    assert body["mode"] == "bm25"
    assert body["results"][0]["doc_id"] == "3"


# --- Result limit -----------------------------------------------------------------

def test_limit_caps_results():
    response = client.get("/search", params={"q": "python", "limit": 1})

    assert response.status_code == 200
    assert [r["doc_id"] for r in response.json()["results"]] == ["1"]


def test_limit_applies_to_phrase_search():
    response = client.get("/search", params={"q": '"python"', "limit": 1})

    assert len(response.json()["results"]) == 1


def test_default_limit_returns_all_matches_in_sample_data():
    response = client.get("/search", params={"q": "and"})
    assert len(response.json()["results"]) == 2


def test_maximum_limit_is_accepted():
    response = client.get("/search", params={"q": "python", "limit": 100})
    assert response.status_code == 200


@pytest.mark.parametrize("limit", [0, -1, 101, "abc", "1.5"])
def test_invalid_limit_is_rejected(limit):
    response = client.get("/search", params={"q": "python", "limit": limit})
    assert response.status_code == 422


# --- Query validation ---------------------------------------------------------------

@pytest.mark.parametrize("q", ["", "   ", "\t\n"])
def test_blank_query_is_rejected(q):
    response = client.get("/search", params={"q": q})
    assert response.status_code == 422


def test_query_at_maximum_length_is_accepted():
    response = client.get("/search", params={"q": "a" * 200})
    assert response.status_code == 200


def test_too_long_query_is_rejected():
    response = client.get("/search", params={"q": "a" * 201})
    assert response.status_code == 422


@pytest.mark.parametrize("q", ["!!!", '"', '""'])
def test_query_without_words_returns_no_results(q):
    response = client.get("/search", params={"q": q})

    assert response.status_code == 200
    assert response.json()["results"] == []


def test_surrounding_spaces_are_ignored():
    padded = client.get("/search", params={"q": "  python  "}).json()
    plain = client.get("/search", params={"q": "python"}).json()

    assert padded["results"] == plain["results"]