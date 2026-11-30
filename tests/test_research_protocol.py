import pytest
from pydantic import ValidationError

from wsp.experiments.research_protocol import MAX_CELL_BYTES, ResearchAction

EDITED = "b" * 64
ACTION_FIELDS = ("code", "practice_step", "practice_case", "checkpoint", "note")


@pytest.mark.parametrize(
    "payload",
    [
        {"kind": "paired_forward", "mode": "teacher_forced"},
        {"kind": "paired_forward", "prompt": "custom"},
        {"kind": "paired_forward", "code": "print('both')"},
        {"kind": "read_practice", "code": "2:practice-a"},
        {"kind": "read_practice", "practice_step": 2},
        {"kind": "read_practice", "practice_step": 0, "practice_case": "practice-a"},
        {"kind": "read_practice", "practice_step": 2, "practice_case": "../private"},
        {"kind": "python_cell", "code": "   "},
        {"kind": "python_cell", "code": "🌑" * MAX_CELL_BYTES},
        {"kind": "select", "checkpoint": "latest"},
    ],
)
def test_research_action_rejects_incomplete_or_overbroad_requests(payload):
    payload = dict.fromkeys(ACTION_FIELDS) | payload
    with pytest.raises(ValidationError):
        ResearchAction.model_validate(payload)


def test_research_action_accepts_only_the_one_argument_needed():
    base = dict.fromkeys(ACTION_FIELDS)
    for action in (
        {"kind": "python_cell", "code": "x = 1"},
        {"kind": "paired_forward"},
        {"kind": "read_practice", "practice_step": 2, "practice_case": "practice-a"},
        {"kind": "select", "checkpoint": "original"},
        {"kind": "select", "checkpoint": EDITED, "note": "Keep the evaluated candidate."},
    ):
        assert ResearchAction.model_validate(base | action).kind == action["kind"]
