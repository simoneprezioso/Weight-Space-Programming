"""Reviewable Sol pilot decisions and an in-memory rollback proof."""

from __future__ import annotations

import re
import struct
from collections.abc import Collection
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import Field, FiniteFloat, StringConstraints, model_validator

from wsp.errors import WspError
from wsp.inspection import (
    MAX_SEQUENCE,
    VOCAB_SIZE,
    CatalogRead,
    Layer,
    ParameterName,
    Probe,
    ProposedForward,
    WeightRead,
)
from wsp.schemas import Schema
from wsp.utils.hashing import sha256_bytes

if TYPE_CHECKING:
    from wsp.agent.researcher import ResearchForwardEvidence

MAX_UPDATES = 16
MAX_DELTA = 0.125
Narrative = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1200)]
Index = Annotated[int, Field(ge=0, lt=VOCAB_SIZE, strict=True)]

# Tensor layout of the pinned Mistral checkpoint. The pilot validates names and
# coordinates locally without loading any original weights.
HIDDEN, INTERMEDIATE, KV = 4096, 14336, 1024
LAYERS = 32
_MODEL_SHAPES = {
    "model.embed_tokens.weight": (VOCAB_SIZE, HIDDEN),
    "model.norm.weight": (HIDDEN,),
    "lm_head.weight": (VOCAB_SIZE, HIDDEN),
}
_LAYER_SHAPES = {
    "self_attn.q_proj.weight": (HIDDEN, HIDDEN),
    "self_attn.k_proj.weight": (KV, HIDDEN),
    "self_attn.v_proj.weight": (KV, HIDDEN),
    "self_attn.o_proj.weight": (HIDDEN, HIDDEN),
    "mlp.gate_proj.weight": (INTERMEDIATE, HIDDEN),
    "mlp.up_proj.weight": (INTERMEDIATE, HIDDEN),
    "mlp.down_proj.weight": (HIDDEN, INTERMEDIATE),
    "input_layernorm.weight": (HIDDEN,),
    "post_attention_layernorm.weight": (HIDDEN,),
}


def zephyr_parameter_shape(parameter: str) -> tuple[int, ...]:
    if parameter in _MODEL_SHAPES:
        return _MODEL_SHAPES[parameter]
    layer = re.fullmatch(r"model\.layers\.(0|[1-9][0-9]?)\.(.+)", parameter)
    if layer and int(layer[1]) < LAYERS and layer[2] in _LAYER_SHAPES:
        return _LAYER_SHAPES[layer[2]]
    raise ValueError("The parameter is outside the frozen Zephyr tensor layout.")


class WeightDelta(Schema):
    indices: tuple[Index, ...] = Field(min_length=1, max_length=2)
    delta: FiniteFloat = Field(ge=-MAX_DELTA, le=MAX_DELTA, strict=True)


def _validate_coordinates(updates: tuple[WeightDelta, ...], shape: tuple[int, ...]) -> None:
    coordinates = {update.indices for update in updates}
    if len(coordinates) != len(updates):
        raise ValueError("Edit coordinates must be unique.")
    if any(
        len(indices) != len(shape) or any(i >= size for i, size in zip(indices, shape))
        for indices in coordinates
    ):
        raise ValueError("An edit coordinate is outside the target tensor shape.")
    if any(update.delta == 0 for update in updates):
        raise ValueError("Each proposed delta must be nonzero.")


class EvidenceReference(Schema):
    probe: Probe
    layer: Layer
    position: int = Field(ge=0, lt=MAX_SEQUENCE, strict=True)
    site: Literal["residual_out", "mlp_write", "attention_write", "mlp_input"]
    observation: Narrative


ObservationKey = tuple[Probe, int, int, str]


class EditProposal(Schema):
    parameter: ParameterName
    updates: tuple[WeightDelta, ...] = Field(min_length=1, max_length=MAX_UPDATES)
    evidence: tuple[EvidenceReference, ...] = Field(min_length=1, max_length=8)
    improvement_criterion: Narrative
    regression_criterion: Narrative

    @model_validator(mode="after")
    def check_edit(self):
        _validate_coordinates(self.updates, zephyr_parameter_shape(self.parameter))
        return self


class PilotDecision(Schema):
    outcome: Literal["propose_edit", "request_evidence", "keep_original"]
    reason: Narrative
    proposal: EditProposal | None
    evidence_request: ProposedForward | CatalogRead | WeightRead | None

    @model_validator(mode="after")
    def check_outcome(self):
        if (self.proposal is not None) != (self.outcome == "propose_edit") or (
            self.evidence_request is not None
        ) != (self.outcome == "request_evidence"):
            raise ValueError("The pilot outcome and its payload must agree.")
        if isinstance(self.evidence_request, WeightRead):
            request = self.evidence_request
            shape = zephyr_parameter_shape(request.parameter)
            if len(request.spans) != len(shape) or any(
                span.start + span.count > size for span, size in zip(request.spans, shape)
            ):
                raise ValueError("The requested slice is outside the target tensor shape.")
        return self


def validate_decision(
    decision: PilotDecision,
    *,
    evidence: ResearchForwardEvidence | None = None,
    contrast_references: Collection[ObservationKey] = (),
) -> PilotDecision:
    """Verify proposed evidence references against the bounded diagnostic supplied to Sol."""
    from wsp.agent.researcher import ResearchForwardEvidence

    if decision.proposal is not None:
        if not isinstance(evidence, ResearchForwardEvidence):
            raise WspError("A Sol edit proposal requires an approved forward observation.")
        observed = {
            (probe.probe, activation.layer, activation.position, activation.site)
            for probe in evidence.probes
            for activation in probe.activations
        }.union(contrast_references)
        if any(
            (ref.probe, ref.layer, ref.position, ref.site) not in observed
            for ref in decision.proposal.evidence
        ):
            raise WspError("The Sol proposal cites an activation outside the approved evidence.")
    return decision


def toy_edit_rollback() -> dict:
    """Prove copy, sparse edit and byte-exact rollback on one fixed synthetic BF16 tensor."""
    rows, columns = 2, 3
    original = struct.pack(">6H", 0x8000, 0x3F00, 0x3F80, 0xBF00, 0x4000, 0x3E80)
    zero_copy = bytes(bytearray(original))
    updates = (
        WeightDelta(indices=(0, 1), delta=0.125),
        WeightDelta(indices=(1, 2), delta=-0.125),
    )
    _validate_coordinates(updates, (rows, columns))
    edited = bytearray(zero_copy)
    originals = {}
    for update in updates:
        row, column = update.indices
        offset = 2 * (row * columns + column)
        originals[offset] = bytes(edited[offset : offset + 2])
        (value,) = struct.unpack(">f", originals[offset] + b"\x00\x00")
        edited[offset : offset + 2] = struct.pack(">f", value + update.delta)[:2]
    changed = [
        divmod(offset // 2, columns)
        for offset in range(0, len(original), 2)
        if edited[offset : offset + 2] != original[offset : offset + 2]
    ]
    edited_hash = sha256_bytes(edited)
    for offset, value in originals.items():
        edited[offset : offset + 2] = value
    if (
        zero_copy != original
        or changed != [update.indices for update in updates]
        or edited != original
    ):
        raise WspError("The synthetic edit and rollback proof failed.")
    return {
        "dtype": "bfloat16",
        "shape": [rows, columns],
        "changed_indices": [list(indices) for indices in changed],
        "original_sha256": sha256_bytes(original),
        "zero_edit_sha256": sha256_bytes(zero_copy),
        "edited_sha256": edited_hash,
        "rollback_sha256": sha256_bytes(edited),
    }
