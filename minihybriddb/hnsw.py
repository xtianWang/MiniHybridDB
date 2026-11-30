"""Hierarchical proximity graph with stable internal IDs and soft deletion."""
import heapq
import math
import random
from copy import deepcopy
from typing import Callable, Literal

import numpy as np


class HNSWIndex:
    """Cosine scores are dot products. L2 scores are negative Euclidean distances."""

    def __init__(self, dim: int, metric: Literal["cosine", "l2"] = "cosine",
                 M: int = 16, ef_construction: int = 200, ef_search: int = 64,
                 seed: int = 42):
        if dim < 1 or M < 2 or min(ef_construction, ef_search) < 1:
            raise ValueError("Invalid graph dimensions or search parameters")
        if metric not in ("cosine", "l2"):
            raise ValueError("Unknown distance metric")
        self.dim, self.metric, self.M = dim, metric, M
        self.ef_construction, self.ef_search = ef_construction, ef_search
        self.rng = random.Random(seed)
        self._vec_matrix = np.empty((256, dim), np.float32)
        self.ids: list[str] = []
        self.active: dict[str, int] = {}
        self.links: list[list[list[int]]] = []
        self.entry: int | None = None

    def prepare(self, vector: np.ndarray) -> np.ndarray:
        value = np.asarray(vector, dtype=np.float32)
        if value.shape != (self.dim,) or not np.isfinite(value).all():
            raise ValueError(f"Expected {self.dim} finite vector components")
        if self.metric == "cosine":
            norm = float(np.linalg.norm(value.astype(np.float64)))
            if norm:
                value = (value.astype(np.float64) / norm).astype(np.float32)
        return value

    def _distances(self, query: np.ndarray, nodes: list[int]) -> np.ndarray:
        rows = self._vec_matrix[nodes]
        if self.metric == "cosine":
            return 1.0 - (rows @ query)
        diff = rows.astype(np.float64) - query
        return np.linalg.norm(diff, axis=1)

    def _search_layer(self, query: np.ndarray, entry: int, level: int, ef: int,
                      accept: Callable[[int], bool] | None = None) -> list[tuple[float, int]]:
        distance = float(self._distances(query, [entry])[0])
        candidates = [(distance, entry)]
        best = [(-distance, entry)] if accept is None or accept(entry) else []
        visited = {entry}
        while candidates:
            dist, node = heapq.heappop(candidates)
            if len(best) == ef and dist > -best[0][0]:
                break
            fresh = [i for i in self.links[node][level] if i not in visited]
            if not fresh:
                continue
            visited.update(fresh)
            for neighbor, raw in zip(fresh, self._distances(query, fresh)):
                d = float(raw)
                if len(best) < ef or d < -best[0][0]:
                    heapq.heappush(candidates, (d, neighbor))
                    if accept is None or accept(neighbor):
                        heapq.heappush(best, (-d, neighbor))
                        if len(best) > ef:
                            heapq.heappop(best)
        return sorted((-d, i) for d, i in best)

    def add(self, doc_id: str, vector: np.ndarray) -> None:
        query = self.prepare(vector)
        self._add_prepared(doc_id, query)

    def _add_prepared(self, doc_id: str, query: np.ndarray) -> None:
        level = math.floor(-math.log(1 - self.rng.random()) / math.log(self.M))
        node = len(self.ids)
        if node == len(self._vec_matrix):
            grown = np.empty((max(1, node * 2), self.dim), np.float32)
            grown[:node] = self._vec_matrix
            self._vec_matrix = grown
        self._vec_matrix[node] = query
        self.ids.append(doc_id)
        self.active[doc_id] = node
        self.links.append([[] for _ in range(level + 1)])
        entry = self.entry
        if entry is None:
            self.entry = node
            return
        top = len(self.links[entry]) - 1
        for layer in range(top, level, -1):
            entry = self._search_layer(query, entry, layer, 1)[0][1]
        for layer in range(min(level, top), -1, -1):
            hits = self._search_layer(query, entry, layer, self.ef_construction)
            entry = hits[0][1]
            limit = self.M if layer else 2 * self.M
            for _, neighbor in hits[:self.M]:
                edges = self.links[neighbor][layer]
                edges.append(node)
                if len(edges) > limit:
                    distances = self._distances(self._vec_matrix[neighbor], edges)
                    removed = edges.pop(int(np.argmax(distances)))
                    if removed == node:
                        continue
                    self.links[removed][layer].remove(neighbor)
                self.links[node][layer].append(neighbor)
            # Keep an incoming route even when every full neighbor rejected the node.
            if not self.links[node][layer]:
                edges = self.links[entry][layer]
                removed = edges.pop(int(np.argmax(self._distances(self._vec_matrix[entry], edges))))
                self.links[removed][layer].remove(entry)
                edges.append(node)
                self.links[node][layer].append(entry)
        if level > top:
            self.entry = node

    def delete(self, doc_id: str) -> bool:
        return self.active.pop(doc_id, None) is not None

    def search(self, query: np.ndarray, k: int = 10, ef_search: int | None = None,
               filter_fn: Callable[[str], bool] | None = None) -> list[tuple[str, float]]:
        query = self.prepare(query)
        entry = self.entry
        if entry is None or k < 1:
            return []
        for layer in range(len(self.links[entry]) - 1, 0, -1):
            entry = self._search_layer(query, entry, layer, 1)[0][1]

        def accept(node: int) -> bool:
            doc = self.ids[node]
            return self.active.get(doc) == node and (filter_fn is None or filter_fn(doc))

        hits = self._search_layer(query, entry, 0, max(k, ef_search or self.ef_search), accept)
        return [(self.ids[i], max(-1., min(1., 1 - d)) if self.metric == "cosine" else -d)
                for d, i in hits[:k]]

    @property
    def deleted_vectors(self) -> int:
        return len(self.ids) - len(self.active)

    def compact(self) -> int:
        reclaimed = self.deleted_vectors
        fresh = HNSWIndex(self.dim, self.metric, self.M, self.ef_construction, self.ef_search)
        fresh.rng.setstate(self.rng.getstate())
        fresh._vec_matrix = np.empty((len(self.active), self.dim), np.float32)
        for doc_id, node in self.active.items():
            fresh._add_prepared(doc_id, self._vec_matrix[node])
        vars(self).update(vars(fresh))
        return reclaimed

    def to_dict(self) -> dict:
        state = dict(vars(self))
        state["vectors"] = state.pop("_vec_matrix")[:len(self.ids)]
        return deepcopy(state)

    @classmethod
    def from_dict(cls, state: dict) -> "HNSWIndex":
        index = cls(state["dim"])
        fields = deepcopy(state)
        index._vec_matrix = np.ascontiguousarray(fields.pop("vectors"), dtype=np.float32).reshape(-1, index.dim)
        vars(index).update(fields)
        return index
