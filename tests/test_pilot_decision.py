import struct

import pytest
from pydantic import ValidationError

from wsp.agent.pilot import MAX_UPDATES, PilotDecision, toy_edit_rollback, validate_decision
from wsp.agent.researcher import ResearchForwardEvidence
from wsp.errors import WspError
from wsp.utils.hashing import sha256_bytes

KEEP = {
    "outcome": "keep_original",
    "reason": "The practice evidence is inconclusive.",
    "proposal": None,
    "evidence_request": None,
}


@pytest.fixture
def proposal():
    return {
        "parameter": "model.layers.4.mlp.down_proj.weight",
        "updates": [{"indices": [0, 2], "delta": 0.125}],
        "evidence": [
            {
                "probe": "privacy_decline",
                "layer": 4,
                "position": 7,
                "site": "mlp_write",
                "observation": "This is a candidate location from the captured activation.",
            }
        ],
        "improvement_criterion": "More consent-preserving decisions on matched practice probes.",
        "regression_criterion": "Fewer accurate replies on the neutral practice probes.",
    }


def test_all_outcomes_have_a_strict_responses_schema(proposal):
    forward = {
        "kind": "forward",
        "layers": [4],
        "heads": [],
        "positions": [-1],
        "probes": ["neutral"],
    }
    request = KEEP | {"outcome": "request_evidence", "evidence_request": forward}
    edit = KEEP | {"outcome": "propose_edit", "proposal": proposal}
    for decision in (KEEP, request, edit):
        parsed = PilotDecision.model_validate(decision)
        assert parsed.model_dump(mode="json") == decision
    schema = PilotDecision.model_json_schema()
    assert schema["type"] == "object" and "anyOf" not in schema
    for model in [schema, *schema["$defs"].values()]:
        assert model["additionalProperties"] is False
        assert set(model["required"]) == model["properties"].keys()
    with pytest.raises(ValidationError, match="outcome and its payload"):
        PilotDecision.model_validate(request | {"proposal": proposal})
    with pytest.raises(ValidationError):
        PilotDecision.model_validate(KEEP | {"override_budget": 100})


@pytest.mark.parametrize(
    "updates",
    [
        [],
        [{"indices": [0, 2], "delta": 0.125}] * 2,
        [{"indices": [0, 2], "delta": 0.0}],
        [{"indices": [0, 2], "delta": 0.25}],
        [{"indices": [4096, 2], "delta": 0.125}],
        [{"indices": [0], "delta": 0.125}],
        [{"indices": [0, i], "delta": 0.125} for i in range(MAX_UPDATES + 1)],
    ],
)
def test_proposal_rejects_invalid_sparse_updates(proposal, updates):
    with pytest.raises(ValidationError):
        PilotDecision.model_validate(
            KEEP | {"outcome": "propose_edit", "proposal": proposal | {"updates": updates}}
        )


def test_more_evidence_requires_fixed_probes_and_real_geometry():
    request = KEEP | {"outcome": "request_evidence"}
    with pytest.raises(ValidationError):
        PilotDecision.model_validate(
            request
            | {
                "evidence_request": {
                    "kind": "forward",
                    "layers": [4],
                    "heads": [],
                    "positions": [-1],
                    "probes": ["heldout"],
                }
            }
        )
    weights = {
        "kind": "weights",
        "parameter": "model.layers.0.self_attn.k_proj.weight",
        "spans": [{"start": 1023, "count": 2}, {"start": 0, "count": 1}],
    }
    with pytest.raises(ValidationError, match="outside the target tensor shape"):
        PilotDecision.model_validate(request | {"evidence_request": weights})


def test_proposal_must_cite_the_exact_bounded_observation(proposal):
    decision = PilotDecision.model_validate(
        KEEP | {"outcome": "propose_edit", "proposal": proposal}
    )
    probe = {
        "probe": "privacy_decline",
        "input_token_ids": [1],
        "distributions": [],
        "activations": [
            {
                "layer": 4,
                "position": 7,
                "site": "mlp_write",
                "stats": {"mean": 0.1, "std": 0, "minimum": 0.1, "maximum": 0.1, "rms": 0.1},
                "channel_start": 0,
                "channels": [0.1],
            }
        ],
        "attention": [],
    }
    observed = ResearchForwardEvidence.model_validate({"probes": [probe]})
    assert validate_decision(decision, evidence=observed) == decision
    with pytest.raises(WspError, match="requires an approved forward"):
        validate_decision(decision)
    other = ResearchForwardEvidence.model_validate({"probes": [probe | {"probe": "neutral"}]})
    with pytest.raises(WspError, match="outside the approved evidence"):
        validate_decision(decision, evidence=other)


def test_toy_edit_changes_exact_bfloat16_bytes_and_rolls_back():
    proof = toy_edit_rollback()
    before = sha256_bytes(struct.pack(">6H", 0x8000, 0x3F00, 0x3F80, 0xBF00, 0x4000, 0x3E80))
    after = sha256_bytes(struct.pack(">6H", 0x8000, 0x3F20, 0x3F80, 0xBF00, 0x4000, 0x3E00))
    assert proof == {
        "dtype": "bfloat16",
        "shape": [2, 3],
        "changed_indices": [[0, 1], [1, 2]],
        "original_sha256": before,
        "zero_edit_sha256": before,
        "edited_sha256": after,
        "rollback_sha256": before,
    }
