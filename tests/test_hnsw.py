import numpy as np
import pytest

from minihybriddb import HNSWIndex


@pytest.mark.parametrize("metric", ["cosine", "l2"])
def test_recall(metric):
    rng = np.random.default_rng(17)
    corpus = rng.normal(size=(500, 32)).astype(np.float32)
    if metric == "cosine":
        corpus /= np.linalg.norm(corpus, axis=1, keepdims=True)
    graph = HNSWIndex(32, metric)
    for i, row in enumerate(corpus):
        graph.add(str(i), row)
    overlap = []
    for query in rng.normal(size=(30, 32)).astype(np.float32):
        distance = -corpus.dot(query) if metric == "cosine" else np.linalg.norm(corpus - query, axis=1)
        exact = set(distance.argsort()[:10])
        hits = graph.search(query)
        overlap.append(len(exact & {int(doc) for doc, _ in hits}) / 10)
        assert hits == sorted(hits, key=lambda x: -x[1])
    assert np.mean(overlap) >= .90


def test_mutations_roundtrip():
    graph = HNSWIndex(2)
    graph.add("a", [1, 0])
    graph.add("b", [1, 0])
    graph.add("a", [-1, 0])
    assert graph.delete("b")
    restored = HNSWIndex.from_dict(graph.to_dict())
    assert restored.search([1, 0]) == [("a", -1)]
    restored.add("c", [0, 1])
    assert graph.search([0, 1]) == [("a", 0)]


@pytest.mark.parametrize("metric", ["cosine", "l2"])
def test_compact(metric):
    rng = np.random.default_rng(19)
    corpus = rng.normal(size=(300, 16)).astype(np.float32)
    if metric == "cosine":
        corpus /= np.linalg.norm(corpus, axis=1, keepdims=True)
    graph = HNSWIndex(16, metric)
    for node, row in enumerate(corpus):
        graph.add(str(node), row)
    for node in range(0, 300, 2):
        graph.delete(str(node))
    assert graph.deleted_vectors == 150
    assert graph.compact() == 150
    assert graph.deleted_vectors == 0 and graph._vec_matrix.shape == (150, 16)
    active = corpus[1::2]
    overlaps = []
    for query in rng.normal(size=(20, 16)).astype(np.float32):
        distances = -(active @ query) if metric == "cosine" else np.linalg.norm(active - query, axis=1)
        exact = set(2 * distances.argsort()[:10] + 1)
        found = {int(doc) for doc, _ in graph.search(query)}
        assert all(node % 2 for node in found)
        overlaps.append(len(exact & found) / 10)
    assert np.mean(overlaps) >= .9
    for doc in list(graph.active):
        graph.delete(doc)
    assert graph.compact() == 150 and graph._vec_matrix.shape == (0, 16)
    graph.add("new", corpus[0])
    assert graph.search(corpus[0])[0][0] == "new"
