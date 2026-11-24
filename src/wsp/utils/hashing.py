import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def fingerprint(value: Any) -> str:
    return sha256_bytes(canonical_json(value))


def source_fingerprint(root: Path) -> str:
    paths = sorted([*root.glob("src/wsp/**/*.py"), root / "pyproject.toml", root / "uv.lock"])
    # Normalize CRLF vs LF for source checkouts across platforms.
    return fingerprint(
        {
            p.relative_to(root).as_posix(): sha256_bytes(p.read_bytes().replace(b"\r\n", b"\n"))
            for p in paths
        }
    )
