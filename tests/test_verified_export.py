import os

import pytest
from filelock import FileLock

from wsp.compute.storage import MANIFEST, SnapshotRequest, read_checkpoint
from wsp.compute.verified_export import (
    STAGING_DIRECTORY,
    export_verified_checkpoint,
    receive_verified_file,
)
from wsp.errors import WspError
from wsp.schemas import Checkpoint, CheckpointFile
from wsp.utils.hashing import fingerprint, sha256_bytes


def test_receive_checks_stream_digest_and_never_overwrites(tmp_path):
    destination = tmp_path / "private.bin"
    digest = sha256_bytes(b"expected")
    with pytest.raises(WspError, match="size and digest"):
        receive_verified_file(destination, 8, digest, lambda: [b"bad"])
    with pytest.raises(WspError, match="exceeded"):
        receive_verified_file(destination, 8, digest, lambda: [b"expected", b"extra"])
    assert not destination.exists()
    assert receive_verified_file(destination, 8, digest, lambda: [b"ex", b"pected"]) == destination
    assert (
        receive_verified_file(destination, 8, digest, lambda: pytest.fail("refetched"))
        == destination
    )
    with pytest.raises(WspError, match="existing file differs"):
        receive_verified_file(destination, 8, "0" * 64, lambda: pytest.fail("replaced"))
    assert destination.read_bytes() == b"expected"


def proof_for(contents):
    files = [
        CheckpointFile(name=name, size=len(data), sha256=sha256_bytes(data))
        for name, data in sorted(contents.items())
    ]
    return Checkpoint(
        model_id="example/toy",
        revision="a" * 40,
        files=files,
        fingerprint=fingerprint([file.model_dump(mode="json") for file in files]),
    )


def test_checkpoint_export_resumes_existing_files_and_publishes_manifest_last(tmp_path):
    contents = {
        "config.json": b"{}",
        "model.safetensors": b"toy",
        "tokenizer.json": b"toy metadata",
    }
    proof = proof_for(contents)
    destination = tmp_path / "candidate"
    requests = []

    def remote(name):
        requests.append(name)
        yield contents[name][:1]
        if name == "model.safetensors" and requests.count(name) == 1:
            raise OSError("connection interrupted")
        yield contents[name][1:]

    with pytest.raises(WspError, match="Cannot persist"):
        export_verified_checkpoint(destination, proof, remote)
    assert sorted(file.name for file in destination.iterdir()) == ["config.json"]
    assert export_verified_checkpoint(destination, proof, remote) == destination
    assert requests == ["config.json", "model.safetensors", "model.safetensors", "tokenizer.json"]
    assert (destination / MANIFEST).is_file()
    assert (
        read_checkpoint(
            destination,
            SnapshotRequest(model_id=proof.model_id, revision=proof.revision),
            rehash=True,
        )
        == proof
    )
    export_verified_checkpoint(destination, proof, lambda _: pytest.fail("refetched"))
    (destination / "config.json").write_bytes(b"[]")
    with pytest.raises(WspError, match="verify the checkpoint export"):
        export_verified_checkpoint(destination, proof, lambda _: pytest.fail("replaced"))


def test_export_rejects_paths_outside_a_checkpoint(tmp_path):
    with pytest.raises(WspError, match="invalid inventory"):
        export_verified_checkpoint(
            tmp_path / "candidate",
            proof_for({"../evil": b"data"}),
            lambda _: pytest.fail("fetched"),
        )


def test_checkpoint_recovery_cleans_only_its_own_abandoned_shard(tmp_path):
    evaluations = tmp_path / "evaluations"
    evaluations.mkdir()
    destination = evaluations / "candidate"
    shard = "model.safetensors"
    proof = proof_for({shard: b"verified"})
    staging = tmp_path / STAGING_DIRECTORY
    staging.mkdir()
    key = fingerprint(os.path.normcase(str(destination / shard)))
    orphan = staging / f"{key}.part"
    orphan.write_bytes(b"partial shard")
    other = staging / "unrelated.part"
    other.write_bytes(b"unrelated transfer")
    with FileLock(staging / f"{key}.lock"):
        with pytest.raises(WspError, match="Another process"):
            export_verified_checkpoint(destination, proof, lambda _: pytest.fail("refetched"))
        assert orphan.read_bytes() == b"partial shard"
    assert (
        export_verified_checkpoint(destination, proof, lambda _: [b"ver", b"ified"]) == destination
    )
    assert (destination / shard).read_bytes() == b"verified"
    assert not orphan.exists() and other.read_bytes() == b"unrelated transfer"
    assert sorted(child.name for child in evaluations.iterdir()) == ["candidate"]
