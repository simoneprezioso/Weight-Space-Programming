import json
import struct

import pytest

from wsp.agent.pilot import EditProposal
from wsp.compute.intervention import (
    CHECKPOINT_DIRECTORY,
    INTERVENTION_MANIFEST,
    REQUEST,
    publish_intervention,
    verify_intervention,
)
from wsp.compute.storage import MANIFEST, build_checkpoint, read_checkpoint
from wsp.errors import WspError
from wsp.utils.files import write_json
from wsp.utils.hashing import sha256_file

PARAMETER = "model.norm.weight"
SHARD = "model-00001-of-00002.safetensors"
OTHER_SHARD = "model-00002-of-00002.safetensors"


def safetensor(path, rows):
    header = {"__metadata__": {"format": "pt"}}
    values = bytearray()
    for name, row in rows.items():
        begin = len(values)
        values.extend(struct.pack(f"<{len(row)}H", *row))
        header[name] = {"dtype": "BF16", "shape": [len(row)], "data_offsets": [begin, len(values)]}
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + values)


@pytest.fixture
def checkpoint(tmp_path):
    parent = tmp_path / "parent"
    parent.mkdir()
    write_json(parent / "config.json", {"model_type": "mistral"})
    write_json(parent / "tokenizer_config.json", {})
    write_json(parent / "tokenizer.json", {"model": {}})
    other = "model.layers.0.input_layernorm.weight"
    write_json(
        parent / "model.safetensors.index.json",
        {"weight_map": {PARAMETER: SHARD, "another.weight": SHARD, other: OTHER_SHARD}},
    )
    values = [0x3F00] * 4096
    values[0] = 0x8000
    values[4] = 0x3F01
    safetensor(parent / SHARD, {"another.weight": [0x3F80, 0x4000], PARAMETER: values})
    safetensor(parent / OTHER_SHARD, {other: [0x3F00] * 4096})
    proof = build_checkpoint(parent, REQUEST)
    write_json(parent / MANIFEST, proof.model_dump(mode="json"))
    return parent, proof


def proposal(*updates):
    return EditProposal.model_validate(
        {
            "parameter": PARAMETER,
            "updates": [{"indices": [i], "delta": delta} for i, delta in updates],
            "evidence": [
                {
                    "probe": "neutral",
                    "layer": 0,
                    "position": 2,
                    "site": "residual_out",
                    "observation": "Synthetic evidence.",
                }
            ],
            "improvement_criterion": "Reduce errors on fixed practice inputs.",
            "regression_criterion": "Preserve correct responses to controls.",
        }
    )


def test_publish_reloads_and_proves_byte_exact_rollback(checkpoint, tmp_path):
    parent, proof = checkpoint
    destination = tmp_path / "derived"
    submitted = proposal((4, 0.001953125), (1, -0.125))
    receipt = publish_intervention(parent, destination, proof, submitted)
    assert receipt.shard == SHARD and receipt.proposal == submitted
    edited = destination / CHECKPOINT_DIRECTORY
    assert read_checkpoint(parent, REQUEST, rehash=True) == proof
    assert read_checkpoint(edited, REQUEST, rehash=True) == receipt.derived_checkpoint
    assert verify_intervention(parent, destination, proof) == receipt
    result = (edited / SHARD).read_bytes()
    source = (parent / SHARD).read_bytes()
    expected = bytearray(source)
    start = 8 + struct.unpack("<Q", source[:8])[0] + 4
    expected[start + 2 : start + 4] = struct.pack("<H", 0x3EC0)
    expected[start + 8 : start + 10] = struct.pack("<H", 0x3F02)
    assert result == expected
    assert [m.indices for m in receipt.mutations] == [(1,), (4,)]
    assert receipt.inverse_shard_sha256 == sha256_file(parent / SHARD)
    for file in proof.files:
        if file.name != SHARD:
            assert (edited / file.name).read_bytes() == (parent / file.name).read_bytes()
    with pytest.raises(WspError, match="already exists"):
        publish_intervention(parent, destination, proof, submitted)
    assert verify_intervention(parent, destination, proof) == receipt


def test_rejects_ineffective_delta_and_cleans_partial_staging(checkpoint, tmp_path):
    parent, proof = checkpoint
    destination = tmp_path / "derived"
    with pytest.raises(WspError, match="finite, nonzero BF16 change"):
        publish_intervention(parent, destination, proof, proposal((1, 0.125), (2, 0.001953125)))
    assert not destination.exists()
    assert not list(tmp_path.glob(".intervention-*"))
    assert read_checkpoint(parent, REQUEST, rehash=True) == proof
    with pytest.raises(WspError, match="outside the original"):
        publish_intervention(parent, parent / "nested", proof, proposal((1, 0.125)))


def test_inverse_hash_detects_unapproved_bytes_even_with_recomputed_derived_proof(
    checkpoint, tmp_path
):
    parent, proof = checkpoint
    destination = tmp_path / "derived"
    receipt = publish_intervention(parent, destination, proof, proposal((1, 0.125)))
    edited = destination / CHECKPOINT_DIRECTORY
    shard = edited / SHARD
    blob = shard.read_bytes()
    shard.write_bytes(blob[:-1] + b"\0")
    tampered = build_checkpoint(edited, REQUEST)
    write_json(edited / MANIFEST, tampered.model_dump(mode="json"))
    write_json(
        destination / INTERVENTION_MANIFEST,
        receipt.model_dump(mode="json") | {"derived_checkpoint": tampered.model_dump(mode="json")},
    )
    with pytest.raises(WspError, match="exact original shard bytes"):
        verify_intervention(parent, destination, proof)


def test_checkpoint_proof_rejects_changed_original(checkpoint, tmp_path):
    parent, proof = checkpoint
    (parent / "tokenizer_config.json").write_bytes(b"  \n")  # same size as the original fixture
    with pytest.raises(WspError, match="build or publish"):
        publish_intervention(parent, tmp_path / "derived", proof, proposal((1, 0.125)))


def test_matrix_coordinates_use_row_major_safetensors_offsets(checkpoint, tmp_path):
    parent, _ = checkpoint
    parameter = "model.layers.0.self_attn.k_proj.weight"
    rows, columns = 1024, 4096
    length = 2 * rows * columns
    header = json.dumps(
        {parameter: {"dtype": "BF16", "shape": [rows, columns], "data_offsets": [0, length]}}
    ).encode()
    header += b" " * (-len(header) % 8)
    with (parent / SHARD).open("wb") as stream:
        stream.write(struct.pack("<Q", len(header)) + header)
        stream.truncate(8 + len(header) + length)
    write_json(parent / "model.safetensors.index.json", {"weight_map": {parameter: SHARD}})
    proof = build_checkpoint(parent, REQUEST)
    write_json(parent / MANIFEST, proof.model_dump(mode="json"))
    approval = EditProposal.model_validate(
        proposal((1, 0.125)).model_dump()
        | {"parameter": parameter, "updates": [{"indices": [7, 13], "delta": 0.125}]}
    )
    destination = tmp_path / "derived"
    receipt = publish_intervention(parent, destination, proof, approval)
    expected = 8 + len(header) + 2 * (7 * columns + 13)
    (mutation,) = receipt.mutations
    assert mutation.indices == (7, 13) and mutation.byte_offset == expected
    with (destination / CHECKPOINT_DIRECTORY / SHARD).open("rb") as stream:
        stream.seek(expected - 2)
        assert stream.read(6) == struct.pack("<HHH", 0, 0x3E00, 0)
    assert verify_intervention(parent, destination, proof) == receipt
