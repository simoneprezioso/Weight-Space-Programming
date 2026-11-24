import json
import os
import tempfile
from pathlib import Path

from wsp.schemas import Checkpoint, CheckpointFile, ModelId, Revision, Schema
from wsp.utils.files import write_json
from wsp.utils.hashing import fingerprint, sha256_file

CACHE_PATH = "/checkpoints"
MANIFEST = "wsp-checkpoint.json"
ALLOW = (
    "*.safetensors",
    "*.safetensors.index.json",
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
)


class SnapshotRequest(Schema):
    model_id: ModelId
    revision: Revision | None


def snapshot_path(root: Path, request: SnapshotRequest) -> Path:
    if request.revision is None:
        raise ValueError("A resolved commit is required for a cache path.")
    return root / fingerprint(request.model_id) / request.revision


def checkpoint_inventory(path: Path) -> list[CheckpointFile]:
    files = sorted(p for p in path.iterdir() if p.is_file() and p.name != MANIFEST)
    return [
        CheckpointFile(name=p.name, size=p.stat().st_size, sha256=sha256_file(p)) for p in files
    ]


def build_checkpoint(path: Path, request: SnapshotRequest) -> Checkpoint:
    names = {p.name for p in path.iterdir() if p.is_file()}
    index = path / "model.safetensors.index.json"
    shards = (
        set(json.loads(index.read_bytes())["weight_map"].values())
        if index.exists()
        else {"model.safetensors"}
    )
    if (
        not shards
        or any(not s.endswith(".safetensors") for s in shards)
        or not (shards | {"config.json", "tokenizer_config.json"}) <= names
        or not names.intersection({"tokenizer.json", "tokenizer.model", "vocab.json"})
    ):
        raise ValueError("Incomplete checkpoint; safetensor and tokenizer files are required.")
    files = checkpoint_inventory(path)
    return Checkpoint(
        model_id=request.model_id,
        revision=request.revision,
        files=files,
        fingerprint=fingerprint([f.model_dump(mode="json") for f in files]),
    )


def read_checkpoint(path: Path, request: SnapshotRequest, *, rehash: bool = False) -> Checkpoint:
    checkpoint = Checkpoint.model_validate_json((path / MANIFEST).read_bytes())
    if (
        checkpoint.model_id != request.model_id
        or checkpoint.revision != request.revision
        or checkpoint.fingerprint
        != fingerprint([f.model_dump(mode="json") for f in checkpoint.files])
    ):
        raise ValueError("Checkpoint metadata mismatch.")
    names = {p.name for p in path.iterdir() if p.is_file() and p.name != MANIFEST}
    if names != {f.name for f in checkpoint.files} or len(names) != len(checkpoint.files):
        raise ValueError("Checkpoint file inventory changed.")
    for f in checkpoint.files:
        p = path / f.name
        if p.is_symlink() or p.stat().st_size != f.size or (rehash and sha256_file(p) != f.sha256):
            raise ValueError("Checkpoint integrity check failed.")
    return checkpoint


def hydrate_snapshot(root: Path, request: SnapshotRequest) -> Checkpoint:
    """CPU-only writer. Each published Hub commit is a content-verified snapshot."""
    from huggingface_hub import HfApi, snapshot_download

    token = os.getenv("HF_TOKEN") or False
    if request.revision is None:
        sha = HfApi(token=token).model_info(request.model_id, timeout=30).sha
        if sha is None:
            raise ValueError("The Hub did not return a resolved commit.")
        request = SnapshotRequest(model_id=request.model_id, revision=sha)
    dest = snapshot_path(root, request)
    if dest.exists():
        return read_checkpoint(dest, request, rehash=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    # HF tracks downloads in its own directory alongside weights. Publish only the selected
    # files, not HF's local download state. An interrupted download cannot become a cache hit.
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".staging-") as tmp:
        stage = Path(tmp)
        incoming = stage / "incoming"
        publish = stage / "publish"
        publish.mkdir()
        snapshot_download(
            request.model_id,
            revision=request.revision,
            token=token,
            local_dir=incoming,
            allow_patterns=list(ALLOW),
            max_workers=4,
        )
        for file in incoming.iterdir():
            if file.is_file() and not file.is_symlink():
                file.rename(publish / file.name)
        proof = build_checkpoint(publish, request)
        write_json(publish / MANIFEST, proof.model_dump(mode="json"))
        try:
            publish.rename(dest)
        except OSError:
            if not dest.exists():
                raise
            existing = read_checkpoint(dest, request, rehash=True)
            if existing != proof:
                raise ValueError("Concurrent checkpoint write did not match the expected content.")
    return proof
