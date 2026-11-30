"""Single-owner durable journal. Snapshot files must come from a trusted directory."""
import json
import os
import pickle
import zlib
from pathlib import Path
from typing import Iterator


def _encoded(value: dict) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


class WALManager:
    def __init__(self, data_dir: str | Path):
        self.directory = Path(data_dir)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "wal.log"
        self.path.touch()
        self.snapshot_path = self.directory / "snapshot.pkl"
        self.seq = 0
        self.entries = 0
        if self.snapshot_path.exists():
            with self.snapshot_path.open("rb") as stream:
                self.seq = pickle.load(stream)
        for record in self.replay():
            self.seq = max(self.seq, record["seq"])
            self.entries += 1

    def append(self, op: str, payload: dict) -> int:
        return self.append_batch([(op, payload)])

    def append_batch(self, operations: list[tuple[str, dict]]) -> int:
        if not operations:
            return self.seq
        lines = []
        for seq, (op, payload) in enumerate(operations, self.seq + 1):
            if op not in ("upsert", "delete"):
                raise ValueError("Unknown journal operation")
            record = dict(seq=seq, op=op, payload=payload)
            record["crc"] = zlib.crc32(_encoded(record))
            lines.append(_encoded(record) + b"\n")
        with self.path.open("ab") as stream:
            stream.writelines(lines)
            stream.flush()
            os.fsync(stream.fileno())
        self.entries += len(lines)
        self.seq += len(lines)
        return self.seq

    def replay(self) -> Iterator[dict]:
        with self.path.open("rb+") as stream:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                try:
                    record = json.loads(line)
                    crc = record.pop("crc")
                    if not line.endswith(b"\n") or crc != zlib.crc32(_encoded(record)):
                        raise ValueError("Incomplete or damaged record")
                except (ValueError, KeyError, TypeError, AttributeError) as error:
                    if stream.read(1):
                        raise ValueError(f"Damaged interior WAL record at {offset}") from error
                    stream.truncate(offset)
                    stream.flush()
                    os.fsync(stream.fileno())
                    break
                yield record

    def save_snapshot(self, state: dict, last_seq: int) -> None:
        tmp = self.snapshot_path.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            pickle.dump(last_seq, stream)
            pickle.dump(state, stream, protocol=pickle.HIGHEST_PROTOCOL)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, self.snapshot_path)
        kept = 0
        tmp = self.path.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            for record in self.replay():
                if record["seq"] > last_seq:
                    record["crc"] = zlib.crc32(_encoded(record))
                    stream.write(_encoded(record) + b"\n")
                    kept += 1
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, self.path)
        self.entries = kept
        self.seq = max(self.seq, last_seq)

    def load_snapshot(self) -> tuple[dict | None, int]:
        if not self.snapshot_path.exists():
            return None, 0
        with self.snapshot_path.open("rb") as stream:
            seq = pickle.load(stream)
            return pickle.load(stream), seq
