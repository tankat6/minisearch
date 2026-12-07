
from fastapi import FastAPI, Query

from minisearch.engine import SearchEngine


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
def search(q: str = Query(min_length=1)):
    query = q.strip()

    if query.startswith('"') and query.endswith('"'):
        results = engine.phrase_search(query[1:-1])
    else:
        results = engine.bm25_search(query)

    return {
        "query": q,
        "results": [
            {
                "doc_id": result.doc_id,
                "score": round(result.score, 4),
                "text": engine.get(result.doc_id).text,
            }
            for result in results
        ],
    }