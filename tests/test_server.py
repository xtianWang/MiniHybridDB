from fastapi.testclient import TestClient

from minihybriddb import HybridEngine
from minihybriddb.server import create_app


def test_api():
    client = TestClient(create_app(HybridEngine(dim=8)))
    assert client.get("/health").json() == {"status": "ok"}
    assert client.post("/upsert", json={"doc_id": "x", "text": "graph"}).json()["ok"]
    assert client.post("/search", json={"query_text": "graph"}).json()["results"][0]["doc_id"] == "x"
    assert client.get("/stats").json()["doc_count"] == 1
    assert client.post("/search", json={"query_vector": [1]}).status_code == 422
    assert client.delete("/delete/x").json()["deleted"]
    assert not client.post("/delete", json={"doc_id": "x"}).json()["deleted"]


def test_batch_upsert_and_compact():
    client = TestClient(create_app(HybridEngine(dim=8)))
    response = client.post("/upsert/batch", json={"documents": [{"doc_id": "a"}, {"doc_id": "a"}]})
    assert response.status_code == 200 and response.json() == {"upserted": 2}
    assert client.post("/upsert/batch", json={"documents": [{"doc_id": "bad", "vector": [0]}]}).status_code == 422
    response = client.post("/compact")
    assert response.status_code == 200
    assert response.json() == {"reclaimed_tombstones": 1, "active_vectors": 1}
