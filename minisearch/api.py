
from fastapi import FastAPI, Query

from minisearch.bm25 import bm25_search
from minisearch.documents import DocumentCollection
from minisearch.inverted_index import InvertedIndex
from minisearch.phrase_search import phrase_search


app = FastAPI(
    title="MiniSearch",
    telemetry={
        "tracing": False,
        "metrics": False,
        "logs": False,
    },
)

docs = DocumentCollection()
docs.add("1", "Python is a programming language")
docs.add("2", "Java and Python are popular languages")
docs.add("3", "Machine learning uses data and algorithms")

index = InvertedIndex(docs)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/search")
def search(q: str = Query(min_length=1)):
    query = q.strip()

    if query.startswith('"') and query.endswith('"'):
        results = phrase_search(docs, query[1:-1])
    else:
        results = bm25_search(docs, index, query)

    return {
        "query": q,
        "results": [
            {
                "doc_id": result.doc_id,
                "score": round(result.score, 4),
                "text": docs.get(result.doc_id).text,
            }
            for result in results
        ],
    }
