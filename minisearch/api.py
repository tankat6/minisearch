
from fastapi import FastAPI, Query

from minisearch.engine import SearchEngine
from minisearch.query import run_search

MAX_QUERY_LENGTH = 200
DEFAULT_LIMIT = 10
MAX_LIMIT = 100


app = FastAPI(
    title="MiniSearch",
    telemetry={
        "tracing": False,
        "metrics": False,
        "logs": False,
    },
)

engine = SearchEngine()
engine.add("1", "Python is a programming language")
engine.add("2", "Java and Python are popular languages")
engine.add("3", "Machine learning uses data and algorithms")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/search")
def search(
    q: str = Query(
        min_length=1,
        max_length=MAX_QUERY_LENGTH,
        pattern=r"\S",  # at least one character that isn't whitespace
        description='Search words, or one "quoted phrase" for exact matching.',
    ),
    limit: int = Query(
        DEFAULT_LIMIT,
        ge=1,
        le=MAX_LIMIT,
        description="Maximum number of results to return.",
    ),
):
    mode, results = run_search(engine, q, limit)

    return {
        "query": q,
        "mode": mode,
        "results": [
            {
                "doc_id": result.doc_id,
                "score": round(result.score, 4),
                "text": engine.get(result.doc_id).text,
            }
            for result in results
        ],
    }