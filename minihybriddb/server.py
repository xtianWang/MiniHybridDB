from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .engine import HybridEngine
from .types import EngineStats, SearchResult


class DeleteRequest(BaseModel):
    doc_id: str = Field(min_length=1)


class UpsertRequest(DeleteRequest):
    text: str = ""
    vector: list[float] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class BatchUpsertRequest(BaseModel):
    documents: list[UpsertRequest]


class SearchRequest(BaseModel):
    query_text: str | None = None
    query_vector: list[float] | None = None
    k: int = Field(default=10, ge=1)
    mode: Literal["hybrid", "vector", "bm25"] = "hybrid"
    filters: dict[str, Any] | None = None
    ef_search: int | None = Field(default=None, ge=1)
    rrf_k: int = Field(default=60, ge=0)
    vector_weight: float = Field(default=1, ge=0)
    bm25_weight: float = Field(default=1, ge=0)


class SearchResponse(BaseModel):
    results: list[SearchResult]


def create_app(engine: HybridEngine | None = None) -> FastAPI:
    db = engine if engine is not None else HybridEngine(data_dir="data")
    api = FastAPI(title="MiniHybridDB")

    @api.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @api.get("/stats")
    def stats() -> EngineStats:
        return db.stats()

    @api.post("/upsert")
    def upsert(request: UpsertRequest) -> dict[str, bool]:
        try:
            db.upsert(**request.model_dump())
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        return {"ok": True}

    @api.post("/upsert/batch")
    def upsert_batch(request: BatchUpsertRequest) -> dict[str, int]:
        try:
            return {"upserted": db.upsert_batch([doc.model_dump() for doc in request.documents])}
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @api.post("/compact")
    def compact() -> dict[str, int]:
        return db.compact()

    @api.post("/search")
    def search(request: SearchRequest) -> SearchResponse:
        try:
            return SearchResponse(results=db.search(**request.model_dump()))
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @api.delete("/delete/{doc_id}")
    def delete(doc_id: str) -> dict[str, bool]:
        return {"deleted": db.delete(doc_id)}

    @api.post("/delete")
    def delete_body(request: DeleteRequest) -> dict[str, bool]:
        return delete(request.doc_id)

    return api


app = create_app()
