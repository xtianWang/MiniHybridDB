from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from minihybriddb import HybridEngine, DeterministicEmbedder


def test_embedder():
    a = DeterministicEmbedder(32)
    rows = a.embed_batch(["offline 数据", "second"])
    np.testing.assert_array_equal(rows[0], DeterministicEmbedder(32).embed("offline 数据"))
    np.testing.assert_allclose(np.linalg.norm(rows, axis=1), 1, atol=1e-6)
    assert rows.dtype == np.float32
    assert a.embed_batch([]).shape == (0, 32)


def test_lifecycle(tmp_path):
    db = HybridEngine(dim=8, data_dir=tmp_path, auto_snapshot_every=2)
    db.upsert("a", "索引", metadata={"year": 2024})
    db.upsert("b", "索引", metadata={"year": 2022})
    assert db.stats().wal_entries == 0
    for mode in ["vector", "bm25", "hybrid"]:
        hits = db.search("索引", mode=mode, filters={"year": {"$gte": 2024}})
        assert [hit.doc_id for hit in hits] == ["a"]
    assert db.delete("a")
    with pytest.raises(ValueError):
        db.upsert("bad", vector=[1])
    restored = HybridEngine(data_dir=tmp_path)
    assert restored.get("a") is None
    assert restored.get("b").metadata == {"year": 2022}
    assert restored.search("索引")[0].doc_id == "b"
    assert restored.stats().wal_entries == 1


def test_concurrent_read_write():
    db = HybridEngine(dim=16)
    def worker(i):
        doc = str(i)
        db.upsert(doc, "graph")
        assert db.search("graph", k=1)
        if i % 2:
            assert db.delete(doc)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(worker, range(80)))
    assert db.stats().doc_count == db.stats().active_vectors == 40
    assert db.stats().deleted_vectors == 40


def test_batch_commit_and_compact_recovery(tmp_path, monkeypatch):
    import os
    from unittest.mock import Mock

    db = HybridEngine(dim=8, data_dir=tmp_path)
    sync = Mock(wraps=os.fsync)
    monkeypatch.setattr(os, "fsync", sync)
    with pytest.raises(ValueError):
        db.upsert_batch([{"doc_id": "ignored"}, {"doc_id": "bad", "vector": [1]}])
    assert db.upsert_batch([]) == 0
    sync.assert_not_called()
    assert db.upsert_batch([{"doc_id": "a"}, {"doc_id": "b"},
                            {"doc_id": "a", "text": "updated", "metadata": {"rev": 2}}]) == 3
    sync.assert_called_once()
    db = HybridEngine(dim=8, data_dir=tmp_path)
    assert db.seq == 3 and db.get("ignored") is None
    assert db.delete("b")
    assert db.compact() == {"reclaimed_tombstones": 2, "active_vectors": 1}
    assert db.wal.path.read_bytes() == b""
    db.upsert_batch([{"doc_id": "c", "text": "later"}])
    restored = HybridEngine(data_dir=tmp_path)
    assert restored.seq == 5 and restored.stats().deleted_vectors == 0
    assert restored.get("b") is None and restored.get("c").text == "later"
    assert restored.get("a").metadata == {"rev": 2}
    for mode in ("bm25", "vector"):
        assert restored.search("updated", mode=mode)[0].doc_id == "a"
