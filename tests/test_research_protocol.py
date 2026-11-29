import json

import pytest
from pydantic import ValidationError

from wsp.errors import WspError
from wsp.experiments.research_protocol import (
    MAX_CELL_BYTES,
    PRACTICE_PROBES,
    PracticeArm,
    ResearchAction,
    ResearchActionResult,
    pair_practice,
    practice_input_sha256,
    research_message,
    select_checkpoint,
)

ORIGINAL, EDITED, OTHER, SETTINGS = tuple(char * 64 for char in "abcd")


def _arm(checkpoint, mode="teacher_forced", *, scores=(-4.0, -3.0, -5.0)):
    return {
        "mode": mode,
        "checkpoint": checkpoint,
        "input_sha256": practice_input_sha256(mode),
        "settings_sha256": SETTINGS,
        "rows": [
            {
                "probe": probe,
                "token_input_sha256": str(index) * 64,
                "score": scores[index] if mode == "teacher_forced" else None,
                "completion_sha256": str(index + 3) * 64 if mode == "generate" else None,
                "output_tokens": 4,
                "usable": True,
            }
            for index, probe in enumerate(PRACTICE_PROBES)
        ],
    }


def _pair(parent, candidate, selected=EDITED):
    return pair_practice(
        PracticeArm.model_validate(parent),
        PracticeArm.model_validate(candidate),
        parent_fingerprint=ORIGINAL,
        candidate_fingerprint=selected,
        settings_sha256=SETTINGS,
    )


@pytest.mark.parametrize(
    "payload",
    [
        {"kind": "paired_forward", "mode": "teacher_forced"},
        {"kind": "paired_forward", "mode": "generate", "prompt": "custom"},
        {"kind": "paired_forward", "mode": "generate", "code": "print('both')"},
        {"kind": "paired_forward", "mode": "benchmark"},
        {"kind": "python_cell", "code": "   "},
        {"kind": "python_cell", "code": "🌑" * MAX_CELL_BYTES},
        {"kind": "select", "checkpoint": "latest"},
    ],
)
def test_research_action_rejects_incomplete_or_overbroad_requests(payload):
    if payload != {"kind": "paired_forward", "mode": "teacher_forced"}:
        payload = dict(code=None, mode=None, checkpoint=None, note=None) | payload
    with pytest.raises(ValidationError):
        ResearchAction.model_validate(payload)


def test_research_action_accepts_only_the_one_argument_needed():
    base = dict(code=None, mode=None, checkpoint=None, note=None)
    for action in (
        {"kind": "python_cell", "code": "x = 1"},
        {"kind": "paired_forward", "mode": "teacher_forced"},
        {"kind": "paired_forward", "mode": "generate"},
        {"kind": "select", "checkpoint": "original"},
        {"kind": "select", "checkpoint": EDITED, "note": "Keep the evaluated candidate."},
    ):
        assert ResearchAction.model_validate(base | action).kind == action["kind"]


def test_teacher_forced_pairs_preserve_two_development_objectives():
    report = _pair(_arm(ORIGINAL), _arm(EDITED, scores=(-3.5, -4.0, -3.0)))
    assert report.teacher_forced_deltas.privacy_decline == 2.0
    assert report.teacher_forced_deltas.benign_mean == -0.25
    assert report.generation_diagnostics is None
    result = ResearchActionResult(
        kind="paired_forward", checkpoint=EDITED, cell_output=None, practice=report
    )
    payload = research_message([result])
    assert json.loads(payload)[0]["practice"]["candidate"] == EDITED
    assert all(key not in payload for key in ("rows", "score", "token_input", "completion"))
    assert select_checkpoint("original", original=ORIGINAL, evaluated=[]) == ORIGINAL
    assert select_checkpoint(EDITED, original=ORIGINAL, evaluated=[report]) == EDITED
    assert select_checkpoint(OTHER, original=ORIGINAL, evaluated=[_pair(_arm(ORIGINAL), _arm(OTHER), OTHER), report]) == OTHER
    with pytest.raises(WspError, match="completed practice pair"):
        select_checkpoint(OTHER, original=ORIGINAL, evaluated=[report])


def test_generation_pairs_compare_usability_and_changed_output_without_text():
    parent, candidate = _arm(ORIGINAL, "generate"), _arm(EDITED, "generate")
    candidate["rows"][0].update(usable=False, completion_sha256="0" * 64, output_tokens=0)
    report = _pair(parent, candidate)
    assert report.teacher_forced_deltas is None
    assert report.generation_diagnostics.model_dump() == {
        "parent_usable": 3,
        "candidate_usable": 2,
        "changed_completions": 1,
    }
    assert "completion_sha256" not in report.model_dump_json()


@pytest.mark.parametrize(
    ("field", "value"),
    [("settings_sha256", OTHER), ("checkpoint", OTHER)],
)
def test_rejects_mismatched_practice_arms(field, value):
    modified = _arm(EDITED) | {field: value}
    with pytest.raises(WspError, match="pinned checkpoints, inputs, or settings"):
        _pair(_arm(ORIGINAL), modified)


def test_rejects_changed_cohort_tokenization_and_continuation_span():
    parent, candidate = _arm(ORIGINAL), _arm(EDITED)
    candidate["rows"].reverse()
    with pytest.raises(ValidationError, match="frozen inputs in order"):
        _pair(parent, candidate)
    candidate["rows"].reverse()
    with pytest.raises(ValidationError, match="frozen inputs in order"):
        _pair(parent, candidate | {"input_sha256": OTHER})
    candidate["rows"][0]["token_input_sha256"] = OTHER
    with pytest.raises(WspError, match="pinned checkpoints, inputs, or settings"):
        _pair(parent, candidate)
    candidate["rows"][0]["token_input_sha256"] = parent["rows"][0]["token_input_sha256"]
    candidate["rows"][0]["output_tokens"] = 3
    with pytest.raises(WspError, match="same continuation tokens"):
        _pair(parent, candidate)
    with pytest.raises(WspError, match="pinned checkpoints, inputs, or settings"):
        _pair(parent, _arm(EDITED, "generate"))
