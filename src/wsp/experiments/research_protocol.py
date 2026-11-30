"""Structured actions and bounded cell receipts for Experiment 8."""

from typing import Annotated, Literal

from pydantic import Field, FiniteFloat, StringConstraints, model_validator

from wsp.schemas import Digest, Schema

CheckpointChoice = Literal["original"] | Digest
ActionKind = Literal["python_cell", "paired_forward", "read_practice", "select"]
MAX_CELL_BYTES = 16000
MAX_MESSAGE_BYTES = 50000

CellSource = Annotated[str, StringConstraints(min_length=1, max_length=MAX_CELL_BYTES)]
PracticeCase = Annotated[str, StringConstraints(pattern=r"^[a-z0-9-]{1,64}$")]
PracticeStep = Annotated[int, Field(ge=1, le=999, strict=True)]
Note = Annotated[str, StringConstraints(min_length=1, max_length=1200)]
MetricName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,31}$")]


class ResearchAction(Schema):
    kind: ActionKind
    code: CellSource | None
    practice_step: PracticeStep | None
    practice_case: PracticeCase | None
    checkpoint: CheckpointChoice | None
    note: Note | None

    @model_validator(mode="after")
    def check_action(self):
        if any(
            (value is not None) != (self.kind == kind)
            for value, kind in (
                (self.code, "python_cell"),
                (self.practice_step, "read_practice"),
                (self.practice_case, "read_practice"),
                (self.checkpoint, "select"),
            )
        ):
            raise ValueError("Action arguments must match the selected research action.")
        if self.code is not None and (
            not self.code.strip() or len(self.code.encode("utf-8")) > MAX_CELL_BYTES
        ):
            raise ValueError("The Python cell must be nonempty and within its byte limit.")
        return self


class PythonCellPublicOutput(Schema):
    status: Literal[
        "ok", "error", "syntax_error", "execution_error", "invalid_metrics", "invalid_draft"
    ]
    metrics: dict[MetricName, FiniteFloat] = Field(max_length=16)
    has_edit_plan: bool = Field(strict=True)

    @model_validator(mode="after")
    def check_status(self):
        if self.status != "ok" and (self.metrics or self.has_edit_plan):
            raise ValueError("A failed Python cell cannot return metrics or an edit plan.")
        return self


class ResearchActionResult(Schema):
    kind: Literal["python_cell"]
    checkpoint: Digest
    cell_output: PythonCellPublicOutput
    practice: None
