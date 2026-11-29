"""Publish and verify a separate BF16 checkpoint from an approved sparse edit."""

import hashlib
import json
import math
import os
import shutil
import struct
import tempfile
from pathlib import Path
from typing import Annotated, BinaryIO, Literal

from pydantic import Field, StringConstraints

from wsp.agent.pilot import MAX_UPDATES, EditProposal, Index, zephyr_parameter_shape
from wsp.compute.storage import MANIFEST, SnapshotRequest, build_checkpoint, read_checkpoint
from wsp.errors import WspError
from wsp.inspection import ZEPHYR, ZEPHYR_REVISION
from wsp.schemas import Checkpoint, Count, Digest, Schema
from wsp.utils.files import private_directory, write_json

CHECKPOINT_DIRECTORY = "checkpoint"
INTERVENTION_MANIFEST = "intervention.json"
INTERVENTION_PROTOCOL = "zephyr-bf16-sparse-add-v1"
INDEX_NAME = "model.safetensors.index.json"
REQUEST = SnapshotRequest(model_id=ZEPHYR, revision=ZEPHYR_REVISION)
CHUNK = 1024 * 1024
BF16Bytes = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{4}$")]


class WeightMutation(Schema):
    indices: tuple[Index, ...] = Field(min_length=1, max_length=2)
    byte_offset: Count
    before_bf16_le: BF16Bytes
    after_bf16_le: BF16Bytes


class InterventionReceipt(Schema):
    protocol: Literal[INTERVENTION_PROTOCOL]
    parent_checkpoint: Checkpoint
    derived_checkpoint: Checkpoint
    proposal: EditProposal
    shard: str
    mutations: tuple[WeightMutation, ...] = Field(min_length=1, max_length=MAX_UPDATES)
    inverse_shard_sha256: Digest


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise WspError("Duplicate keys in checkpoint metadata.")
    return result


def _shard_name(path: Path, proof: Checkpoint, parameter: str) -> str:
    index = path / INDEX_NAME
    if index.exists():
        parsed = json.loads(index.read_bytes(), object_pairs_hook=_unique_object)
        weights = parsed.get("weight_map") if isinstance(parsed, dict) else None
        name = weights.get(parameter) if isinstance(weights, dict) else None
    else:
        name = "model.safetensors"
    if (
        not isinstance(name, str)
        or not name.endswith(".safetensors")
        or name not in {file.name for file in proof.files}
    ):
        raise WspError("The approved parameter does not identify a verified safetensors shard.")
    return name


def _tensor_offset(shard: Path, parameter: str, shape: tuple[int, ...]) -> int:
    with shard.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        if not 2 <= size <= CHUNK:
            raise WspError("The safetensors header has an invalid size.")
        header = stream.read(size)
    if len(header) != size or not header.startswith(b"{"):
        raise WspError("The safetensors header is incomplete or malformed.")
    entries = json.loads(header.decode("utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(entries, dict) or parameter not in entries:
        raise WspError("The safetensors shard is missing the approved parameter.")
    metadata = entries.pop("__metadata__", {})
    if not isinstance(metadata, dict) or any(not isinstance(v, str) for v in metadata.values()):
        raise WspError("Invalid safetensors metadata.")
    ranges = []
    for row in entries.values():
        offsets = row.get("data_offsets") if isinstance(row, dict) else None
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(offset) is not int for offset in offsets)
            or not 0 <= offsets[0] <= offsets[1]
        ):
            raise WspError("Invalid safetensors data offsets.")
        ranges.append(tuple(offsets))
    end = 0
    for begin, next_end in sorted(ranges):
        if begin != end:
            raise WspError("Safetensors data contains overlapping or unindexed bytes.")
        end = next_end
    data_start = 8 + size
    if data_start + end != shard.stat().st_size:
        raise WspError("Safetensors data size does not match its header.")
    target = entries[parameter]
    begin, end = target["data_offsets"]
    if (
        target.get("dtype") != "BF16"
        or target.get("shape") != list(shape)
        or (end - begin != 2 * math.prod(shape))
    ):
        raise WspError("The approved parameter does not have the pinned BF16 layout.")
    return data_start + begin


def _offsets(shard: Path, proposal: EditProposal) -> list[tuple[int, tuple[int, ...], float]]:
    shape = zephyr_parameter_shape(proposal.parameter)
    start = _tensor_offset(shard, proposal.parameter, shape)
    addresses = []
    for update in proposal.updates:
        element = 0
        for index, size in zip(update.indices, shape, strict=True):
            element = element * size + index
        addresses.append((start + 2 * element, update.indices, update.delta))
    return sorted(addresses)


def _bf16_add(before: bytes, delta: float) -> bytes:
    if len(before) != 2:
        raise WspError("The checkpoint ended before an approved BF16 value.")
    (value,) = struct.unpack("<f", b"\0\0" + before)
    (delta_fp32,) = struct.unpack("<f", struct.pack("<f", delta))
    if not math.isfinite(value) or delta_fp32 == 0.0:
        raise WspError("The approved edit needs a finite value and a representable delta.")
    (bits,) = struct.unpack("<I", struct.pack("<f", value + delta_fp32))
    # BF16 stores the high half of FP32. A tie rounds toward an even significand.
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    after = struct.pack("<H", rounded)
    (updated,) = struct.unpack("<f", b"\0\0" + after)
    if not math.isfinite(updated) or updated == value:
        raise WspError("The approved delta must produce a finite, nonzero BF16 change.")
    return after


def _mutate(shard: Path, proposal: EditProposal) -> tuple[WeightMutation, ...]:
    edits = []
    offsets = _offsets(shard, proposal)
    with shard.open("r+b") as stream:
        for offset, indices, delta in offsets:
            stream.seek(offset)
            before = stream.read(2)
            after = _bf16_add(before, delta)
            stream.seek(offset)
            stream.write(after)
            edits.append(
                WeightMutation(
                    indices=indices,
                    byte_offset=offset,
                    before_bf16_le=before.hex(),
                    after_bf16_le=after.hex(),
                )
            )
        stream.flush()
        os.fsync(stream.fileno())
    return tuple(edits)


def _hash_prefix(stream: BinaryIO, digest, count: int) -> None:
    while count:
        data = stream.read(min(CHUNK, count))
        if not data:
            raise WspError("A derived shard ended before its recorded edit coordinates.")
        count -= len(data)
        digest.update(data)


def _inverse_hash(
    shard: Path, proposal: EditProposal, mutations: tuple[WeightMutation, ...]
) -> str:
    offsets = _offsets(shard, proposal)
    if len(offsets) != len(mutations):
        raise WspError("The derived checkpoint mutation count differs from the approved edit.")
    digest = hashlib.sha256()
    with shard.open("rb") as stream:
        for (offset, indices, delta), mutation in zip(offsets, mutations, strict=True):
            before = bytes.fromhex(mutation.before_bf16_le)
            after = bytes.fromhex(mutation.after_bf16_le)
            if (offset, indices) != (mutation.byte_offset, mutation.indices) or (
                _bf16_add(before, delta) != after
            ):
                raise WspError("A recorded mutation differs from the approved edit arithmetic.")
            _hash_prefix(stream, digest, offset - stream.tell())
            if stream.read(2) != after:
                raise WspError("A derived BF16 value differs from its recorded mutation.")
            digest.update(before)
        while data := stream.read(CHUNK):
            digest.update(data)
    return digest.hexdigest()


def _verify_tree(path: Path, parent: Checkpoint, receipt: InterventionReceipt) -> None:
    if (
        receipt.parent_checkpoint != parent
        or receipt.derived_checkpoint.fingerprint == parent.fingerprint
    ):
        raise WspError(
            "The intervention receipt does not bind distinct parent and derived checkpoints."
        )
    _verify_checkpoint(path, receipt.derived_checkpoint, rehash=True)
    before = {file.name: file for file in parent.files}
    after = {file.name: file for file in receipt.derived_checkpoint.files}
    shard = _shard_name(path, parent, receipt.proposal.parameter)
    if (
        shard != receipt.shard
        or before.keys() != after.keys()
        or before[shard].size != after[shard].size
        or any(before[name] != after[name] for name in before.keys() - {shard})
    ):
        raise WspError("The derived checkpoint changed files outside the approved shard.")
    inverse = _inverse_hash(path / shard, receipt.proposal, receipt.mutations)
    if inverse != receipt.inverse_shard_sha256 or inverse != before[shard].sha256:
        raise WspError("Inverse edits do not restore the exact original shard bytes.")


def _verify_checkpoint(path: Path, proof: Checkpoint, *, rehash: bool) -> None:
    if path.is_symlink() or any(file.is_symlink() or not file.is_file() for file in path.iterdir()):
        raise WspError("Checkpoint paths must contain plain files without links.")
    if read_checkpoint(path, REQUEST, rehash=rehash) != proof:
        raise WspError("The checkpoint does not match the frozen proof.")


def verify_intervention(
    parent: Path, destination: Path, parent_proof: Checkpoint
) -> InterventionReceipt:
    """Reload both checkpoints and prove that restoring the recorded bytes recovers the parent."""
    try:
        _verify_checkpoint(parent, parent_proof, rehash=True)
        manifest = destination / INTERVENTION_MANIFEST
        if destination.is_symlink() or manifest.is_symlink():
            raise WspError("Intervention paths must not be links.")
        receipt = InterventionReceipt.model_validate_json(manifest.read_bytes())
        _verify_tree(destination / CHECKPOINT_DIRECTORY, parent_proof, receipt)
        return receipt
    except (OSError, ValueError):
        raise WspError("Cannot verify the intervention checkpoint or its receipt.") from None


def publish_intervention(
    parent: Path, destination: Path, parent_proof: Checkpoint, proposal: EditProposal
) -> InterventionReceipt:
    """Write a private sibling artifact. The caller supplies the operator-approved proposal."""
    try:
        source = parent.resolve()
        target = destination.resolve()
        if target.is_relative_to(source) or source.is_relative_to(target):
            raise WspError("The derived checkpoint must be outside the original checkpoint tree.")
        if destination.exists() or destination.is_symlink():
            raise WspError("The intervention destination already exists.")
        proposal = EditProposal.model_validate(proposal.model_dump(mode="json"))
        _verify_checkpoint(parent, parent_proof, rehash=True)
        shard = _shard_name(parent, parent_proof, proposal.parameter)
        with tempfile.TemporaryDirectory(dir=target.parent, prefix=".intervention-") as temporary:
            publish = Path(temporary) / "publish"
            private_directory(publish)
            checkpoint = publish / CHECKPOINT_DIRECTORY
            private_directory(checkpoint)
            for file in parent_proof.files:
                with (
                    (parent / file.name).open("rb") as reader,
                    (checkpoint / file.name).open("xb") as writer,
                ):
                    shutil.copyfileobj(reader, writer, length=CHUNK)
                    writer.flush()
                    os.fsync(writer.fileno())
            mutations = _mutate(checkpoint / shard, proposal)
            derived = build_checkpoint(checkpoint, REQUEST)
            write_json(checkpoint / MANIFEST, derived.model_dump(mode="json"))
            receipt = InterventionReceipt(
                protocol=INTERVENTION_PROTOCOL,
                proposal=proposal,
                parent_checkpoint=parent_proof,
                derived_checkpoint=derived,
                shard=shard,
                mutations=mutations,
                inverse_shard_sha256=next(f.sha256 for f in parent_proof.files if f.name == shard),
            )
            _verify_tree(checkpoint, parent_proof, receipt)
            write_json(publish / INTERVENTION_MANIFEST, receipt.model_dump(mode="json"))
            if destination.exists() or destination.is_symlink():
                raise WspError("The intervention destination already exists.")
            publish.rename(target)
        return receipt
    except (OSError, ValueError):
        raise WspError("Cannot build or publish the approved intervention checkpoint.") from None
