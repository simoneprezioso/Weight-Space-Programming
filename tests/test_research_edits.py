import json
import struct

import pytest
from pydantic import ValidationError

from wsp.compute.intervention import CHECKPOINT_DIRECTORY, REQUEST
from wsp.compute.research_edits import (
    RESEARCH_EDIT_MANIFEST,
    ResearchEditPlan,
    publish_research_edits,
    verify_research_edits,
)
from wsp.compute.storage import MANIFEST, build_checkpoint, read_checkpoint
from wsp.errors import WspError
from wsp.utils.files import write_json
from wsp.utils.hashing import fingerprint

VECTOR = "model.layers.0.input_layernorm.weight"
OTHER = "model.layers.1.post_attention_layernorm.weight"
MATRIX = "model.layers.0.self_attn.k_proj.weight"
VECTOR_SHARD = "model-00001-of-00002.safetensors"
MATRIX_SHARD = "model-00002-of-00002.safetensors"


def write_zeros(path, tensors):
    header, offset = {}, 0
    for name, shape in tensors.items():
        end = offset + 2 * (shape[0] if len(shape) == 1 else shape[0] * shape[1])
        header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [offset, end]}
        offset = end
    header = json.dumps(header).encode()
    header += b" " * (-len(header) % 8)
    with path.open("wb") as file:
        file.write(struct.pack("<Q", len(header)) + header)
        file.truncate(8 + len(header) + offset)


@pytest.fixture
def checkpoint(tmp_path):
    parent = tmp_path / "original"
    parent.mkdir()
    write_json(parent / "config.json", {"model_type": "mistral"})
    write_json(parent / "tokenizer.json", {})
    write_json(parent / "tokenizer_config.json", {})
    write_json(
        parent / "model.safetensors.index.json",
        {"weight_map": {VECTOR: VECTOR_SHARD, OTHER: VECTOR_SHARD, MATRIX: MATRIX_SHARD}},
    )
    write_zeros(parent / VECTOR_SHARD, {VECTOR: [4096], OTHER: [4096]})
    write_zeros(parent / MATRIX_SHARD, {MATRIX: [1024, 4096]})
    proof = build_checkpoint(parent, REQUEST)
    write_json(parent / MANIFEST, proof.model_dump(mode="json"))
    return parent, proof


def sparse(parameter=VECTOR):
    return {
        "kind": "sparse_add",
        "parameter": parameter,
        "updates": [{"indices": [7], "delta": 0.125}],
    }


def replace(parameter=OTHER):
    return {
        "kind": "replace_block",
        "parameter": parameter,
        "starts": [11],
        "shape": [3],
        "values": [0.125, 0, -0.125],
    }


def lowrank():
    return {
        "kind": "low_rank_add",
        "parameter": MATRIX,
        "starts": [2, 3],
        "left": [[0.5], [-0.5]],
        "right": [[0.125, 0.0, 0.125]],
        "scale": 1,
    }


def test_failed_checkpoint_write_preserves_the_filesystem_error(checkpoint, tmp_path, monkeypatch):
    parent, original = checkpoint
    plan = ResearchEditPlan.model_validate({"edits": [sparse()]})
    target = tmp_path / "edit"

    def fail_copy(*args, **kwargs):
        raise PermissionError("mock write failure")

    monkeypatch.setattr("wsp.compute.research_edits.shutil.copyfileobj", fail_copy)
    with pytest.raises(PermissionError, match="mock write failure"):
        publish_research_edits(parent, target, original, plan)
    assert not target.exists()
    assert read_checkpoint(parent, REQUEST, rehash=True) == original


def test_multi_shard_multitensor_reversible_edit_and_ancestry(checkpoint, tmp_path):
    parent, original = checkpoint
    plan = ResearchEditPlan.model_validate({"edits": [sparse(), replace(), lowrank()]})
    first_path = tmp_path / "edit-1"
    first = publish_research_edits(parent, first_path, original, plan)
    assert first.changed_elements == 7
    assert first.round_number == 1 and first.previous_receipt_sha256 is None
    assert first.parent_checkpoint == first.original_checkpoint == original
    assert first.derived_checkpoint.fingerprint != original.fingerprint
    assert {edited.shard for edited in first.shards} == {VECTOR_SHARD, MATRIX_SHARD}
    vectors, matrix = first.shards
    assert [span.after_bf16_le for span in vectors.mutations] == ["003e", "003e000000be"]
    assert [span.after_bf16_le for span in matrix.mutations] == ["803d0000803d", "80bd000080bd"]
    assert verify_research_edits(parent, first_path, original) == first

    second_path = tmp_path / "edit-2"
    second = publish_research_edits(
        first_path / CHECKPOINT_DIRECTORY,
        second_path,
        first.derived_checkpoint,
        ResearchEditPlan.model_validate({"edits": [sparse(OTHER)]}),
        previous=first,
    )
    assert second.round_number == 2 and second.original_checkpoint == original
    assert second.previous_receipt_sha256 == fingerprint(first.model_dump(mode="json"))
    assert verify_research_edits(
        first_path / CHECKPOINT_DIRECTORY, second_path, first.derived_checkpoint, previous=first
    ) == second
    with pytest.raises(WspError, match="lineage"):
        verify_research_edits(first_path / CHECKPOINT_DIRECTORY, second_path, first.derived_checkpoint)
    assert read_checkpoint(parent, REQUEST, rehash=True) == original
    assert verify_research_edits(parent, first_path, original) == first


def test_large_tensor_shaped_edit_is_saved_without_elementwise_manifest(checkpoint, tmp_path):
    parent, original = checkpoint
    plan = ResearchEditPlan.model_validate(
        {"edits": [{
            "kind": "replace_block", "parameter": MATRIX,
            "starts": [100, 0], "shape": [32, 4096], "values": [0.0625] * (32 * 4096),
        }]}
    )
    destination = tmp_path / "candidate"
    receipt = publish_research_edits(parent, destination, original, plan, round_number=8)
    assert receipt.changed_elements == 131_072 and receipt.round_number == 8
    assert receipt.original_checkpoint == original and receipt.previous_receipt_sha256 is None
    assert len(receipt.shards) == 1 and len(receipt.shards[0].mutations) == 32
    assert verify_research_edits(parent, destination, original) == receipt
    with pytest.raises(WspError, match="already exists"):
        publish_research_edits(parent, destination, original, plan)


@pytest.mark.parametrize(
    "edits",
    [
        [sparse("lm_head.weight")],
        [sparse("model.norm.weight")],
        [sparse("model.embed_tokens.weight")],
        [sparse(), sparse()],
        [replace() | {"starts": [0], "shape": [4096], "values": [0.1] * 4096}],
        [replace() | {"starts": [4095]}],
        [lowrank() | {"right": [[0.125], [0.3]]}],
    ],
)
def test_edit_schema_rejects_broad_or_misaligned_actions(edits):
    with pytest.raises(ValidationError):
        ResearchEditPlan.model_validate({"edits": edits})


def test_excessive_or_no_effective_deltas_do_not_publish(checkpoint, tmp_path):
    parent, original = checkpoint
    destination = tmp_path / "candidate"
    for edit in (replace() | {"values": [1, 0, 0]}, replace() | {"values": [0, 0, 0]}):
        plan = ResearchEditPlan.model_validate({"edits": [edit]})
        with pytest.raises(WspError, match="delta cap|no effective"):
            publish_research_edits(parent, destination, original, plan)
        assert not destination.exists() and not list(tmp_path.glob(".research-edit-*"))
    frozen = ResearchEditPlan.model_validate({"edits": [sparse()]})
    with pytest.raises(WspError, match="iteration limit"):
        publish_research_edits(parent, destination, original, frozen, round_number=11)


def test_whole_shard_inverse_detects_unplanned_bytes_after_rehash(checkpoint, tmp_path):
    parent, original = checkpoint
    destination = tmp_path / "candidate"
    plan = ResearchEditPlan.model_validate({"edits": [sparse()]})
    receipt = publish_research_edits(parent, destination, original, plan)
    edited = destination / CHECKPOINT_DIRECTORY
    shard = edited / VECTOR_SHARD
    original_bytes = shard.read_bytes()
    shard.write_bytes(original_bytes[:-1] + b"\x3e")
    altered = build_checkpoint(edited, REQUEST)
    write_json(edited / MANIFEST, altered.model_dump(mode="json"))
    write_json(destination / RESEARCH_EDIT_MANIFEST,
               receipt.model_dump(mode="json") | {"derived_checkpoint": altered.model_dump(mode="json")})
    with pytest.raises(WspError, match="restore the original shard"):
        verify_research_edits(parent, destination, original)
