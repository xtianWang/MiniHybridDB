from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Document:
    doc_id: str
    text: str = ""
    vector: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchResult:
    doc_id: str
    score: float
    text: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    vector_score: float | None = None
    bm25_score: float | None = None


@dataclass
class EngineStats:
    doc_count: int
    active_vectors: int
    deleted_vectors: int
    bm25_vocab_size: int
    wal_entries: int
    metric: str
    dim: int
