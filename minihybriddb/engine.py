"""Thread-safe orchestration of the vector, lexical and document stores."""
import json
import threading
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterator, Literal

import numpy as np

from .bm25 import BM25Index
from .embedder import DeterministicEmbedder
from .hnsw import HNSWIndex
from .hybrid import matches_filter, rrf_fuse
from .types import Document, EngineStats, SearchResult
from .wal import WALManager


class RWLock:
    def __init__(self):
        self.condition = threading.Condition()
        self.readers = 0
        self.waiting = 0
        self.writing = False

    @contextmanager
    def read_lock(self) -> Iterator[None]:
        with self.condition:
            self.condition.wait_for(lambda: not self.writing and not self.waiting)
            self.readers += 1
        try:
            yield
        finally:
            with self.condition:
                self.readers -= 1
                if not self.readers:
                    self.condition.notify_all()

    @contextmanager
    def write_lock(self) -> Iterator[None]:
        with self.condition:
            self.waiting += 1
            try:
                self.condition.wait_for(lambda: not self.writing and not self.readers)
                self.writing = True
            finally:
                self.waiting -= 1
        try:
            yield
        finally:
            with self.condition:
                self.writing = False
                self.condition.notify_all()


class HybridEngine:
    def __init__(self, dim: int = 128, metric: Literal["cosine", "l2"] = "cosine",
                 data_dir: str | Path | None = None, auto_snapshot_every: int = 1000,
                 M: int = 16, ef_construction: int = 200, ef_search: int = 64,
                 seed: int = 42):
        self.lock = RWLock()
        self.hnsw = HNSWIndex(dim, metric, M, ef_construction, ef_search, seed)
        self.bm25 = BM25Index()
        self.docs: dict[str, Document] = {}
        self.wal = WALManager(data_dir) if data_dir is not None else None
        self.auto_snapshot_every = auto_snapshot_every
        self.seed = seed
        self.seq = 0
        if self.wal:
            state, self.seq = self.wal.load_snapshot()
            if state is not None:
                self.hnsw = HNSWIndex.from_dict(state["graph"])
                self.bm25 = BM25Index.from_dict(state["lexical"])
                self.docs = state["docs"]
                self.seed = state["seed"]
            for record in self.wal.replay():
                if record["seq"] > self.seq:
                    self._apply(record["op"], record["payload"])
                    self.seq = record["seq"]
        self.embedder = DeterministicEmbedder(self.hnsw.dim, self.seed)

    def _apply(self, op: str, payload: dict) -> None:
        doc_id = payload["doc_id"]
        if op == "delete":
            self.docs.pop(doc_id, None)
            self.hnsw.delete(doc_id)
            self.bm25.delete(doc_id)
        else:
            doc = Document(doc_id, payload["text"], np.array(payload["vector"], np.float32),
                           payload["metadata"])
            self.hnsw.add(doc_id, doc.vector)
            self.bm25.add(doc_id, doc.text)
            self.docs[doc_id] = doc

    def _write(self, operations: list[tuple[str, dict]]) -> None:
        self.seq = self.wal.append_batch(operations) if self.wal else self.seq + len(operations)
        for op, payload in operations:
            self._apply(op, payload)
        if self.wal and 0 < self.auto_snapshot_every <= self.wal.entries:
            self._snapshot()

    def upsert(self, doc_id: str, text: str = "", vector: list[float] | np.ndarray | None = None,
               metadata: dict[str, Any] | None = None) -> None:
        self.upsert_batch([dict(doc_id=doc_id, text=text, vector=vector, metadata=metadata)])

    def upsert_batch(self, items: list[dict[str, Any]]) -> int:
        if not items:
            return 0
        with self.lock.write_lock():
            operations = [("upsert", self._prepare_upsert(**item)) for item in items]
            self._write(operations)
        return len(operations)

    def _prepare_upsert(self, doc_id: str, text: str = "", vector=None, metadata=None) -> dict:
        if not isinstance(doc_id, str) or not doc_id or not isinstance(text, str):
            raise ValueError("Expected nonempty document ID and string text")
        value = self.embedder.embed(text) if vector is None else np.asarray(vector, np.float32)
        self.hnsw.prepare(value)
        fields = json.loads(json.dumps(metadata or {}, allow_nan=False))
        return dict(doc_id=doc_id, text=text, vector=value.tolist(), metadata=fields)

    def delete(self, doc_id: str) -> bool:
        with self.lock.write_lock():
            if doc_id not in self.docs:
                return False
            self._write([("delete", {"doc_id": doc_id})])
            return True

    def search(self, query_text: str | None = None, query_vector: list[float] | np.ndarray | None = None,
               k: int = 10, mode: Literal["hybrid", "vector", "bm25"] = "hybrid",
               filters: dict[str, Any] | None = None, ef_search: int | None = None,
               rrf_k: int = 60, vector_weight: float = 1., bm25_weight: float = 1.) -> list[SearchResult]:
        if mode not in ("hybrid", "vector", "bm25") or k < 1:
            raise ValueError("Invalid mode or k")
        if query_text is None and (query_vector is None or mode == "bm25"):
            raise ValueError("Missing query for selected mode")
        with self.lock.read_lock():
            predicate = (lambda doc: matches_filter(self.docs[doc].metadata, filters)) if filters else None
            depth = max(32, k * 3) if mode == "hybrid" else k
            vector_hits, lexical_hits = [], []
            if mode != "bm25":
                query = self.embedder.embed(query_text or "") if query_vector is None else np.asarray(query_vector)
                vector_hits = self.hnsw.search(query, depth, ef_search, predicate)
            if mode != "vector" and query_text:
                lexical_hits = self.bm25.search(query_text, depth, predicate)
            if mode == "hybrid":
                rows = rrf_fuse(vector_hits, lexical_hits, k, rrf_k, vector_weight, bm25_weight)
            elif mode == "vector":
                rows = [(doc, score, score, None) for doc, score in vector_hits]
            else:
                rows = [(doc, score, None, score) for doc, score in lexical_hits]
            return [SearchResult(doc, score, self.docs[doc].text, deepcopy(self.docs[doc].metadata), vs, bs)
                    for doc, score, vs, bs in rows]

    def _snapshot(self) -> int:
        if self.wal:
            state = dict(graph=self.hnsw.to_dict(), lexical=self.bm25.to_dict(),
                         docs=self.docs, seed=self.seed)
            self.wal.save_snapshot(state, self.seq)
        return self.seq

    def compact(self) -> dict[str, int]:
        with self.lock.write_lock():
            reclaimed = self.hnsw.compact()
            self._snapshot()
            return {"reclaimed_tombstones": reclaimed, "active_vectors": len(self.hnsw.active)}

    def snapshot(self) -> int:
        with self.lock.write_lock():
            return self._snapshot()

    def stats(self) -> EngineStats:
        with self.lock.read_lock():
            n = len(self.hnsw.active)
            return EngineStats(len(self.docs), n, len(self.hnsw.ids) - n, len(self.bm25.postings),
                               self.wal.entries if self.wal else 0, self.hnsw.metric, self.hnsw.dim)

    def get(self, doc_id: str) -> Document | None:
        with self.lock.read_lock():
            return deepcopy(self.docs.get(doc_id))
