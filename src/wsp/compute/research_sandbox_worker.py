"""Control service executed only inside the isolated Experiment 8 sandbox."""

import hashlib
import json
import math
import os
import re
import socket
import sys
from pathlib import Path
from time import monotonic, sleep

MAX_SOURCE_BYTES = 16 * 1024
MAX_DRAFT_BYTES = 8 * 1024 * 1024
MAX_PACKET_BYTES = MAX_DRAFT_BYTES + 128 * 1024
MAX_REPLY_BYTES = 4096
MAX_METRICS = 16
METRIC_NAME = r"[a-zA-Z][a-zA-Z0-9_]{0,31}"


def _encode(value, limit: int) -> bytes:
    encoder = json.JSONEncoder(ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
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


def _serve(scratch: Path) -> None:
    with open(os.devnull, "wb") as null:
        os.dup2(null.fileno(), 1)
        os.dup2(null.fileno(), 2)
    os.umask(0o077)
    scratch.mkdir(parents=True, exist_ok=True)
    os.chdir(scratch)
    stage = scratch / ".draft.json"
    pending = scratch / ".draft.pending"
    scope = {"__name__": "__research__", "edit_plan": None}
    current = None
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
                    request = json.loads(packet)
                    op = request["op"]
                    metrics = {}
                    if op == "execute":
                        source = request["source"]
                        if not isinstance(source, str) or len(source.encode("utf-8")) > MAX_SOURCE_BYTES:
                            raise ValueError("Python cell exceeds its size bound.")
                        scope.pop("metrics", None)
                        exec(compile(source, "<experiment-cell>", "exec"), scope)
                        metrics = _metrics(scope.get("metrics", {}))
                    elif op == "restore":
                        scope["edit_plan"] = request["edit_plan"]
                    else:
                        raise ValueError("Unknown control operation.")
                    plan = scope.get("edit_plan")
                    draft = None
                    edited = None
                    if plan is not None:
                        if type(plan) is not dict:
                            raise ValueError("An edit draft must be a JSON mapping.")
                        draft = _encode(plan, MAX_DRAFT_BYTES)
                        pending.write_bytes(draft)
                        pending.replace(stage)
                        edited = {"size": len(draft), "sha256": hashlib.sha256(draft).hexdigest()}
                    else:
                        stage.unlink(missing_ok=True)
                    current = draft
                    response = {"status": "ok", "metrics": metrics, "draft": edited}
                except BaseException:
                    scope["edit_plan"] = json.loads(current) if current is not None else None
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
