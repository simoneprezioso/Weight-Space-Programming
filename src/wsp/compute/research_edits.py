"""Bounded declarative Zephyr edits and bit-exact checkpoint provenance."""

import hashlib
import math
import os
import shutil
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, FiniteFloat, StringConstraints, model_validator

from wsp.agent.pilot import MAX_DELTA, Index, WeightDelta, zephyr_parameter_shape
from wsp.compute.intervention import (
    CHECKPOINT_DIRECTORY,
    CHUNK,
    REQUEST,
    _hash_prefix,
    _shard_name,
    _tensor_offset,
    _verify_checkpoint,
)
from wsp.compute.storage import MANIFEST, build_checkpoint
from wsp.errors import WspError
from wsp.inspection import ParameterName
from wsp.schemas import Checkpoint, Count, Digest, Schema
from wsp.utils.files import atomic_write, private_directory, write_json
from wsp.utils.hashing import canonical_json, fingerprint

RESEARCH_EDIT_MANIFEST = "research-edit.json"
RESEARCH_EDIT_PROTOCOL = "zephyr-decoder-tensor-edits-v1"
MAX_EDIT_PLAN_BYTES = 8 * 1024 * 1024
MAX_EDIT_RECEIPT_BYTES = 16 * 1024 * 1024
MAX_EDIT_ELEMENTS = 262_144
MAX_SPARSE_ELEMENTS = 8192
MAX_EDIT_TENSORS = 8
MAX_EDIT_ROUNDS = 10
MAX_RANK = 8
MAX_AXIS = 14_336

Axis = Annotated[int, Field(ge=1, le=MAX_AXIS, strict=True)]
Factor = Annotated[FiniteFloat, Field(ge=-1, le=1, strict=True)]
RankRow = Annotated[tuple[Factor, ...], Field(min_length=1, max_length=MAX_RANK)]
ColumnRow = Annotated[tuple[Factor, ...], Field(min_length=1, max_length=MAX_AXIS)]
Round = Annotated[int, Field(ge=1, le=MAX_EDIT_ROUNDS, strict=True)]
BF16Region = Annotated[
    str,
    StringConstraints(
        min_length=4, max_length=4 * MAX_EDIT_ELEMENTS, pattern=r"^(?:[0-9a-f]{4})+$"
    ),
]


def _decoder_shape(parameter: str) -> tuple[int, ...]:
    if not parameter.startswith("model.layers."):
        raise ValueError("Research edits are restricted to named Zephyr decoder-layer tensors.")
    return zephyr_parameter_shape(parameter)


def _check_region(parameter: str, starts: tuple[int, ...], size: tuple[int, ...]) -> None:
    shape = _decoder_shape(parameter)
    if (
        len(starts) != len(shape)
        or len(size) != len(shape)
        or any(start + count > dim for start, count, dim in zip(starts, size, shape, strict=True))
    ):
        raise ValueError("The research edit region is outside the pinned tensor shape.")
    if size == shape:
        raise ValueError("Whole-tensor edits are outside the bounded research protocol.")


class SparseAdd(Schema):
    kind: Literal["sparse_add"]
    parameter: ParameterName
    updates: tuple[WeightDelta, ...] = Field(min_length=1, max_length=MAX_SPARSE_ELEMENTS)

    @model_validator(mode="after")
    def check_coordinates(self):
        shape = _decoder_shape(self.parameter)
        coordinates = {entry.indices for entry in self.updates}
        if len(coordinates) != len(self.updates) or any(
            len(item) != len(shape) or any(index >= dim for index, dim in zip(item, shape))
            for item in coordinates
        ):
            raise ValueError(
                "Sparse coordinates must be unique and within the pinned tensor shape."
            )
        if len(coordinates) == math.prod(shape) or any(entry.delta == 0 for entry in self.updates):
            raise ValueError("Sparse edits must use nonzero deltas on a strict tensor subset.")
        return self


class ReplaceBlock(Schema):
    kind: Literal["replace_block"]
    parameter: ParameterName
    starts: tuple[Index, ...] = Field(min_length=1, max_length=2)
    shape: tuple[Axis, ...] = Field(min_length=1, max_length=2)
    values: tuple[Annotated[FiniteFloat, Field(strict=True)], ...] = Field(
        min_length=1,
        max_length=MAX_EDIT_ELEMENTS,
    )

    @model_validator(mode="after")
    def check_block(self):
        _check_region(self.parameter, self.starts, self.shape)
        if math.prod(self.shape) != len(self.values):
            raise ValueError("Replacement values must exactly fill the row-major region.")
        return self


class LowRankAdd(Schema):
    kind: Literal["low_rank_add"]
    parameter: ParameterName
    starts: tuple[Index, ...] = Field(min_length=2, max_length=2)
    left: tuple[RankRow, ...] = Field(min_length=1, max_length=MAX_AXIS)
    right: tuple[ColumnRow, ...] = Field(min_length=1, max_length=MAX_RANK)
    scale: Factor

    @model_validator(mode="after")
    def check_factors(self):
        rank = len(self.right)
        rows, columns = self.shape
        _check_region(self.parameter, self.starts, self.shape)
        if (
            self.scale == 0
            or rank > min(rows, columns)
            or (
                any(len(row) != rank for row in self.left)
                or any(len(row) != columns for row in self.right)
            )
        ):
            raise ValueError("Low-rank factors must be rectangular and use a nonzero scale.")
        return self

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.left), len(self.right[0])


TensorEdit = SparseAdd | ReplaceBlock | LowRankAdd


class ResearchEditPlan(Schema):
    edits: tuple[TensorEdit, ...] = Field(min_length=1, max_length=MAX_EDIT_TENSORS)

    @model_validator(mode="after")
    def check_budget(self):
        touched = sum(
            len(edit.updates) if isinstance(edit, SparseAdd) else math.prod(edit.shape)
            for edit in self.edits
        )
        if (
            touched > MAX_EDIT_ELEMENTS
            or len({edit.parameter for edit in self.edits}) != len(self.edits)
            or len(canonical_json(self.model_dump(mode="json"))) > MAX_EDIT_PLAN_BYTES
        ):
            raise ValueError("The research edit exceeds the parameter, element or byte limit.")
        return self


class ByteMutation(Schema):
    byte_offset: Count
    before_bf16_le: BF16Region
    after_bf16_le: BF16Region


class ShardEdits(Schema):
    shard: str
    inverse_shard_sha256: Digest
    mutations: tuple[ByteMutation, ...] = Field(min_length=1, max_length=MAX_EDIT_ELEMENTS)


class ResearchEditReceipt(Schema):
    protocol: Literal[RESEARCH_EDIT_PROTOCOL]
    round_number: Round
    original_checkpoint: Checkpoint
    parent_checkpoint: Checkpoint
    derived_checkpoint: Checkpoint
    previous_receipt_sha256: Digest | None
    plan: ResearchEditPlan
    changed_elements: int = Field(ge=1, le=MAX_EDIT_ELEMENTS, strict=True)
    shards: tuple[ShardEdits, ...] = Field(min_length=1, max_length=MAX_EDIT_TENSORS)


@dataclass(frozen=True)
class _Span:
    offset: int
    replace: bool
    values: tuple[float, ...]


def _planned(path: Path, proof: Checkpoint, plan: ResearchEditPlan) -> dict[str, list[_Span]]:
    result: dict[str, list[_Span]] = {}
    for edit in plan.edits:
        shape = _decoder_shape(edit.parameter)
        name = _shard_name(path, proof, edit.parameter)
        start = _tensor_offset(path / name, edit.parameter, shape)
        spans = result.setdefault(name, [])
        if isinstance(edit, SparseAdd):
            for update in edit.updates:
                index = (
                    update.indices[0]
                    if len(shape) == 1
                    else (update.indices[0] * shape[1] + update.indices[1])
                )
                spans.append(_Span(start + 2 * index, False, (update.delta,)))
        elif len(shape) == 1:
            spans.append(_Span(start + 2 * edit.starts[0], True, edit.values))
        else:
            rows, columns = edit.shape
            index = edit.starts[0] * shape[1] + edit.starts[1]
            values_by_row = (
                (edit.values[i : i + columns] for i in range(0, len(edit.values), columns))
                if isinstance(edit, ReplaceBlock)
                else (
                    tuple(
                        edit.scale * math.fsum(a * b for a, b in zip(left, right))
                        for right in zip(*edit.right)
                    )
                    for left in edit.left
                )
            )
            for row, values in zip(range(rows), values_by_row, strict=True):
                spans.append(
                    _Span(
                        start + 2 * (index + row * shape[1]), isinstance(edit, ReplaceBlock), values
                    )
                )
    return {
        name: sorted(spans, key=lambda item: item.offset) for name, spans in sorted(result.items())
    }


def _transform(before: bytes, span: _Span) -> tuple[bytes, int]:
    if len(before) != 2 * len(span.values):
        raise WspError("A research edit does not match its original BF16 span.")
    after = bytearray(before)
    changed = 0
    for i, requested in enumerate(span.values):
        offset = 2 * i
        (value,) = struct.unpack("<f", b"\0\0" + before[offset : offset + 2])
        if (
            not math.isfinite(value)
            or abs(requested - value if span.replace else requested) > MAX_DELTA
        ):
            raise WspError(
                "Each research edit must preserve finite BF16 values within the delta cap."
            )
        (fp32,) = struct.unpack("<f", struct.pack("<f", requested))
        (bits,) = struct.unpack("<I", struct.pack("<f", fp32 if span.replace else value + fp32))
        rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
        new = struct.pack("<H", rounded)
        (updated,) = struct.unpack("<f", b"\0\0" + new)
        if not math.isfinite(updated) or abs(updated - value) > MAX_DELTA:
            raise WspError("BF16 rounding would exceed the research edit delta cap.")
        if updated != value:
            after[offset : offset + 2] = new
            changed += 1
    return bytes(after), changed


def _apply(
    path: Path, original: Checkpoint, plan: ResearchEditPlan
) -> tuple[tuple[ShardEdits, ...], int]:
    hashes = {file.name: file.sha256 for file in original.files}
    results = []
    changed_count = 0
    for name, spans in _planned(path, original, plan).items():
        mutations = []
        with (path / name).open("r+b") as stream:
            for span in spans:
                stream.seek(span.offset)
                before = stream.read(2 * len(span.values))
                after, changed = _transform(before, span)
                stream.seek(span.offset)
                stream.write(after)
                changed_count += changed
                mutations.append(
                    ByteMutation(
                        byte_offset=span.offset,
                        before_bf16_le=before.hex(),
                        after_bf16_le=after.hex(),
                    )
                )
            stream.flush()
            os.fsync(stream.fileno())
        results.append(
            ShardEdits(shard=name, mutations=mutations, inverse_shard_sha256=hashes[name])
        )
    if not changed_count:
        raise WspError("The proposed edits produced no effective BF16 changes.")
    return tuple(results), changed_count


def _verify_round(path: Path, parent: Checkpoint, receipt: ResearchEditReceipt) -> None:
    _verify_checkpoint(path, receipt.derived_checkpoint, rehash=True)
    source = {file.name: file for file in parent.files}
    derived = {file.name: file for file in receipt.derived_checkpoint.files}
    expected = _planned(path, parent, receipt.plan)
    if (
        tuple(edited.shard for edited in receipt.shards) != tuple(expected)
        or source.keys() != derived.keys()
        or any(source[name].size != derived[name].size for name in expected)
        or any(source[name] != derived[name] for name in source.keys() - expected.keys())
        or receipt.derived_checkpoint.fingerprint == parent.fingerprint
    ):
        raise WspError("The derived checkpoint files differ from the authorized tensor layout.")
    changed_count = 0
    for edited in receipt.shards:
        spans = expected[edited.shard]
        if len(spans) != len(edited.mutations):
            raise WspError("The private edit manifest does not cover the complete plan.")
        digest = hashlib.sha256()
        with (path / edited.shard).open("rb") as stream:
            for span, mutation in zip(spans, edited.mutations, strict=True):
                before, after = map(
                    bytes.fromhex, (mutation.before_bf16_le, mutation.after_bf16_le)
                )
                checked, changed = _transform(before, span)
                if (
                    span.offset != mutation.byte_offset
                    or span.offset < stream.tell()
                    or after != checked
                ):
                    raise WspError(
                        "A recorded tensor mutation does not match the frozen edit plan."
                    )
                _hash_prefix(stream, digest, span.offset - stream.tell())
                if stream.read(len(after)) != after:
                    raise WspError("A derived BF16 span differs from its verified edit record.")
                digest.update(before)
                changed_count += changed
            while data := stream.read(CHUNK):
                digest.update(data)
        if (
            digest.hexdigest() != edited.inverse_shard_sha256
            or edited.inverse_shard_sha256 != source[edited.shard].sha256
        ):
            raise WspError("The inverse tensor spans do not restore the original shard exactly.")
    if changed_count != receipt.changed_elements:
        raise WspError("The derived byte-change count differs from the recorded edit.")


def _lineage(
    parent: Checkpoint, round_number: int, previous: ResearchEditReceipt | None
) -> tuple[Checkpoint, str | None]:
    if not 1 <= round_number <= MAX_EDIT_ROUNDS:
        raise WspError("The research edit round is outside the fixed iteration limit.")
    if previous is None:
        return parent, None
    if previous.round_number + 1 != round_number or previous.derived_checkpoint != parent:
        raise WspError("The prior research receipt does not bind this parent checkpoint and round.")
    return previous.original_checkpoint, fingerprint(previous.model_dump(mode="json"))


def publish_research_edits(
    parent: Path,
    destination: Path,
    parent_proof: Checkpoint,
    plan: ResearchEditPlan,
    *,
    round_number: int | None = None,
    previous: ResearchEditReceipt | None = None,
) -> ResearchEditReceipt:
    """Publish a private immutable derived checkpoint from one bounded draft."""
    if round_number is None:
        round_number = previous.round_number + 1 if previous is not None else 1
    original, previous_sha = _lineage(parent_proof, round_number, previous)
    try:
        source, target = parent.resolve(), destination.resolve()
        if target.is_relative_to(source) or source.is_relative_to(target):
            raise WspError("A research checkpoint must be outside its immutable parent tree.")
        if destination.exists() or destination.is_symlink():
            raise WspError("The research checkpoint destination already exists.")
        plan = ResearchEditPlan.model_validate(plan.model_dump(mode="json"))
        _verify_checkpoint(parent, parent_proof, rehash=True)
        with tempfile.TemporaryDirectory(dir=target.parent, prefix=".research-edit-") as temporary:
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
            changed_shards, changed = _apply(checkpoint, parent_proof, plan)
            derived = build_checkpoint(checkpoint, REQUEST)
            write_json(checkpoint / MANIFEST, derived.model_dump(mode="json"))
            receipt = ResearchEditReceipt(
                protocol=RESEARCH_EDIT_PROTOCOL,
                round_number=round_number,
                original_checkpoint=original,
                parent_checkpoint=parent_proof,
                derived_checkpoint=derived,
                previous_receipt_sha256=previous_sha,
                plan=plan,
                shards=changed_shards,
                changed_elements=changed,
            )
            _verify_round(checkpoint, parent_proof, receipt)
            blob = canonical_json(receipt.model_dump(mode="json")) + b"\n"
            if len(blob) > MAX_EDIT_RECEIPT_BYTES:
                raise WspError("The private research edit receipt exceeds its byte limit.")
            atomic_write(publish / RESEARCH_EDIT_MANIFEST, blob)
            if destination.exists() or destination.is_symlink():
                raise WspError("The research checkpoint destination already exists.")
            publish.rename(target)
        return receipt
    except (OSError, ValueError):
        raise WspError("Cannot stage the verified research edit.") from None


def verify_research_edits(
    parent: Path,
    destination: Path,
    parent_proof: Checkpoint,
    *,
    previous: ResearchEditReceipt | None = None,
) -> ResearchEditReceipt:
    """Reload the derivative and stream the inverse of every edited shard."""
    try:
        _verify_checkpoint(parent, parent_proof, rehash=True)
        manifest = destination / RESEARCH_EDIT_MANIFEST
        if (
            destination.is_symlink()
            or manifest.is_symlink()
            or manifest.stat().st_size > MAX_EDIT_RECEIPT_BYTES
        ):
            raise WspError("The private research edit receipt is not a bounded plain file.")
        receipt = ResearchEditReceipt.model_validate_json(manifest.read_bytes())
        expected = _lineage(parent_proof, receipt.round_number, previous)
        if (
            receipt.parent_checkpoint != parent_proof
            or (receipt.original_checkpoint, receipt.previous_receipt_sha256) != expected
        ):
            raise WspError("The staged derivative does not match the verified checkpoint lineage.")
        _verify_round(destination / CHECKPOINT_DIRECTORY, parent_proof, receipt)
        return receipt
    except (OSError, ValueError):
        raise WspError("Cannot independently verify the staged research edit.") from None
