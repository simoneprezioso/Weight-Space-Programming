from pathlib import Path

from wsp.utils.files import append_jsonl
from wsp.utils.reproducibility import utc_now


def event(path: Path, name: str, **fields) -> None:
    """Write only explicit, structured operational metadata; never payloads."""
    append_jsonl(path, [{"time": utc_now(), "event": name, **fields}])
