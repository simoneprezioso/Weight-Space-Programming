import json
import os
import tempfile
from pathlib import Path
from typing import Any

from wsp.errors import WspError
from wsp.utils.hashing import canonical_json


def private_directory(path: Path) -> None:
    # Python >=3.11.10 honors 0700 with an owner/admin ACL on Windows too.
    path.mkdir(mode=0o700, exist_ok=False)


def atomic_write(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def write_json(path: Path, value: Any) -> None:
    data = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
    atomic_write(path, (data + "\n").encode("utf-8"))


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError):
        raise WspError(f"Cannot read JSON artifact: {path.name}.") from None


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    lines = path.read_bytes().split(b"\n")
    rows = []
    for line_no, line in enumerate(lines[:-1], 1):
        try:
            rows.append(json.loads(line))
        except ValueError:
            raise WspError(f"Corrupt JSONL artifact {path.name}, line {line_no}.") from None
    return rows


def append_jsonl(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    payload = b"".join(canonical_json(row) + b"\n" for row in rows)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o600)
    with os.fdopen(fd, "r+b") as stream:
        length = stream.seek(0, os.SEEK_END)
        if length:
            stream.seek(-1, os.SEEK_END)
            if stream.read(1) != b"\n":
                # A crash can tear the final record. Never append to its partial bytes.
                stream.seek(0)
                stream.truncate(stream.read().rfind(b"\n") + 1)
                stream.seek(0, os.SEEK_END)
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
