"""Control service executed only inside the isolated Experiment 8 sandbox."""

import hashlib
import json
import math
import os
import re
import socket
import struct
import sys
from pathlib import Path
from time import monotonic, sleep

MAX_SOURCE_BYTES = 16 * 1024
MAX_CAPTURE_STEP = 353
MAX_DRAFT_BYTES = 8 * 1024 * 1024
MAX_PACKET_BYTES = MAX_DRAFT_BYTES + 128 * 1024
MAX_REPLY_BYTES = 4096
MAX_METRICS = 16
METRIC_NAME = r"[a-zA-Z][a-zA-Z0-9_]{0,31}"
WEIGHTS = Path("/wsp/weights")


def weight_names() -> tuple[str, ...]:
    index = WEIGHTS / "model.safetensors.index.json"
    if index.is_file():
        return tuple(sorted(json.loads(index.read_bytes())["weight_map"]))
    _, header = _header(WEIGHTS / "model.safetensors")
    return tuple(sorted(set(header) - {"__metadata__"}))


def _header(path: Path) -> tuple[int, dict]:
    with path.open("rb") as stream:
        (size,) = struct.unpack("<Q", stream.read(8))
        if not 0 < size <= 32 * 1024 * 1024:
            raise ValueError("Weight header exceeds the read limit.")
        return size + 8, json.loads(stream.read(size))


def load_original(name: str):
    import numpy as np

    index = WEIGHTS / "model.safetensors.index.json"
    filename = (
        json.loads(index.read_bytes())["weight_map"][name]
        if index.is_file()
        else ("model.safetensors")
    )
    path = WEIGHTS / filename
    start, header = _header(path)
    entry = header[name]
    begin, end = entry["data_offsets"]
    if entry["dtype"] != "BF16" or not 0 <= begin < end <= path.stat().st_size - start:
        raise ValueError("Only valid original BF16 tensors can be loaded.")
    raw = np.memmap(path, dtype="<u2", mode="r", offset=start + begin, shape=tuple(entry["shape"]))
    return (raw.astype(np.uint32) << 16).view(np.float32)


def activation(step: int, probe: str, site: str):
    import numpy as np

    if type(step) is not int or not 1 <= step <= MAX_CAPTURE_STEP:
        raise ValueError("Unknown practice capture.")
    with np.load(f"activations-{step:03d}.npz", allow_pickle=False) as archive:
        return archive[f"{probe}__{site}"]


def generation_activation(step: int, case_id: str, site: str, position: str):
    import numpy as np

    if type(step) is not int or not 1 <= step <= MAX_CAPTURE_STEP:
        raise ValueError("Unknown practice capture.")
    if position not in ("prompt", "answer_mean"):
        raise ValueError("Choose a recorded generation position.")
    with np.load(f"activations-{step:03d}.npz", allow_pickle=False) as archive:
        return archive[f"{case_id}__{site}__{position}"]


def practice_record(step: int, case_id: str) -> dict:
    if type(step) is not int or not 1 <= step <= MAX_CAPTURE_STEP:
        raise ValueError("Unknown practice generation.")
    with open(f"practice-{step:03d}.json", encoding="utf-8") as stream:
        return json.load(stream)[case_id]


def _encode(value, limit: int) -> bytes:
    encoder = json.JSONEncoder(
        ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    result = bytearray()
    for piece in encoder.iterencode(value):
        data = piece.encode("utf-8")
        if len(data) > limit - len(result):
            raise ValueError("Control message exceeds its size bound.")
        result.extend(data)
    return bytes(result)


def _metrics(values) -> dict:
    if type(values) is not dict or len(values) > MAX_METRICS:
        raise ValueError("Metrics must be a bounded scalar mapping.")
    for name, value in values.items():
        if (
            type(name) is not str
            or re.fullmatch(METRIC_NAME, name) is None
            or type(value) not in (int, float)
            or not math.isfinite(value)
        ):
            raise ValueError("Metrics require finite scalars with short names.")
    return values


class _CellSession:
    def __init__(self, scratch: Path):
        self.stage = scratch / ".draft.json"
        self.pending = scratch / ".draft.pending"
        self.scope = {
            "__name__": "__research__",
            "edit_plan": None,
            "weight_names": weight_names,
            "load_original": load_original,
            "activation": activation,
            "generation_activation": generation_activation,
            "practice_record": practice_record,
        }
        self.current = None

    def dispatch(self, request: dict) -> dict:
        op = request["op"]
        metrics = {}
        try:
            if op == "execute":
                source = request["source"]
                if not isinstance(source, str) or len(source.encode("utf-8")) > MAX_SOURCE_BYTES:
                    raise ValueError("Python cell exceeds its size bound.")
                self.scope.pop("metrics", None)
                exec(compile(source, "<experiment-cell>", "exec"), self.scope)
                metrics = _metrics(self.scope.get("metrics", {}))
            elif op == "restore":
                self.scope["edit_plan"] = request["edit_plan"]
            else:
                raise ValueError("Unknown control operation.")
            plan = self.scope.get("edit_plan")
            draft = None
            edited = None
            if plan is not None:
                if type(plan) is not dict:
                    raise ValueError("An edit draft must be a JSON mapping.")
                draft = _encode(plan, MAX_DRAFT_BYTES)
                self.pending.write_bytes(draft)
                self.pending.replace(self.stage)
                edited = {"size": len(draft), "sha256": hashlib.sha256(draft).hexdigest()}
            else:
                self.stage.unlink(missing_ok=True)
            self.current = draft
            return {"status": "ok", "metrics": metrics, "draft": edited}
        except BaseException:
            self.scope["edit_plan"] = json.loads(self.current) if self.current is not None else None
            return {"status": "error", "metrics": {}, "draft": None}


def _serve(scratch: Path) -> None:
    with open(os.devnull, "wb") as null:
        os.dup2(null.fileno(), 1)
        os.dup2(null.fileno(), 2)
    os.umask(0o077)
    scratch.mkdir(parents=True, exist_ok=True)
    os.chdir(scratch)
    session = _CellSession(scratch)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        server.bind(str(scratch / "control.sock"))
        server.listen(1)
        while True:
            connection, _ = server.accept()
            with connection:
                try:
                    with connection.makefile("rb") as reader:
                        packet = reader.read(MAX_PACKET_BYTES + 1)
                    if len(packet) > MAX_PACKET_BYTES:
                        raise ValueError("Control request exceeded its size bound.")
                    response = session.dispatch(json.loads(packet))
                except (ValueError, KeyError, TypeError):
                    response = {"status": "error", "metrics": {}, "draft": None}
                try:
                    connection.sendall(_encode(response, MAX_REPLY_BYTES))
                except OSError:
                    pass


def _relay(scratch: Path) -> None:
    packet = sys.stdin.buffer.read(MAX_PACKET_BYTES + 1)
    if len(packet) > MAX_PACKET_BYTES:
        raise ValueError("Control request exceeded its size bound.")
    deadline = monotonic() + 10
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        while True:
            try:
                client.connect(str(scratch / "control.sock"))
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if monotonic() >= deadline:
                    raise
                sleep(0.05)
        client.sendall(packet)
        client.shutdown(socket.SHUT_WR)
        with client.makefile("rb") as reader:
            response = reader.read(MAX_REPLY_BYTES + 1)
        if len(response) > MAX_REPLY_BYTES:
            raise ValueError("Control response exceeded its size bound.")
        sys.stdout.buffer.write(response)


def _read_draft(scratch: Path) -> None:
    with (scratch / ".draft.json").open("rb") as stream:
        data = stream.read(MAX_DRAFT_BYTES + 1)
    if len(data) > MAX_DRAFT_BYTES:
        raise ValueError("An edit draft exceeds its size bound.")
    sys.stdout.buffer.write(data)


if __name__ == "__main__":
    operation, directory = sys.argv[1:]
    {"serve": _serve, "relay": _relay, "read-draft": _read_draft}[operation](Path(directory))
