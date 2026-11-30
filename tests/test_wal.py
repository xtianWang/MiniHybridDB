import pytest

from minihybriddb.wal import WALManager


@pytest.mark.parametrize("tail", [b'{"seq":', b'{"seq":2,"op":"delete","payload":{},"crc":0}\n'])
def test_repair_tail(tmp_path, tail):
    wal = WALManager(tmp_path)
    assert wal.append("delete", {"doc_id": "a"}) == 1
    size = wal.path.stat().st_size
    with wal.path.open("ab") as stream:
        stream.write(tail)
    recovered = WALManager(tmp_path)
    assert list(recovered.replay()) == [{"seq": 1, "op": "delete", "payload": {"doc_id": "a"}}]
    assert wal.path.stat().st_size == size
    assert recovered.append("delete", {}) == 2


def test_partial_rotation(tmp_path):
    wal = WALManager(tmp_path)
    wal.append("delete", {})
    wal.append("upsert", {"doc_id": "b"})
    wal.save_snapshot({"example": 123}, 1)
    reopened = WALManager(tmp_path)
    assert reopened.load_snapshot() == ({"example": 123}, 1)
    assert [r["seq"] for r in reopened.replay()] == [2]
    assert reopened.append("delete", {}) == 3


def test_failed_batch_sync_then_retry(tmp_path, monkeypatch):
    import os

    wal = WALManager(tmp_path)
    wal.append("delete", {"doc_id": "initial"})
    sync = os.fsync

    def fail_once(fd):
        monkeypatch.setattr(os, "fsync", sync)
        raise OSError("sync failed")

    monkeypatch.setattr(os, "fsync", fail_once)
    with pytest.raises(OSError, match="sync failed"):
        wal.append("delete", {"doc_id": "failed"})
    wal.append("delete", {"doc_id": "retried"})
    assert [(r["seq"], r["payload"]["doc_id"]) for r in wal.replay()] == [
        (1, "initial"), (2, "retried")]


def test_failed_rollback_blocks_writes_and_rotation(tmp_path, monkeypatch):
    import os

    wal = WALManager(tmp_path)

    def fail(fd):
        raise OSError("disk error")

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fail)
        with pytest.raises(OSError):
            wal.append("delete", {})
    with pytest.raises(OSError, match="Reopen"):
        wal.append("delete", {})
    with pytest.raises(OSError, match="Reopen"):
        wal.save_snapshot({}, 0)
    assert WALManager(tmp_path).append("delete", {}) == 1


def test_snapshot_barrier_failure_preserves_wal(tmp_path, monkeypatch):
    wal = WALManager(tmp_path)
    wal.append("delete", {"doc_id": "a"})
    before = wal.path.read_bytes()

    def fail():
        raise OSError("snapshot directory sync failed")

    monkeypatch.setattr(wal, "_sync_directory", fail)
    with pytest.raises(OSError, match="directory sync"):
        wal.save_snapshot({}, 1)
    assert wal.path.read_bytes() == before
