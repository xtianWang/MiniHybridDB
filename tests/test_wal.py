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
