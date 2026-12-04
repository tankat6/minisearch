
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
