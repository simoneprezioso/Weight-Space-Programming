"""Bounded messages and matched safe practice comparisons for iterative research."""

import re
from collections.abc import Collection
from typing import Annotated, Literal

from pydantic import Field, FiniteFloat, StringConstraints, model_validator

from wsp.compute.practice_artifacts import PRACTICE_PROBES
from wsp.errors import WspError
from wsp.inspection import (
    MAX_SEQUENCE,
    PROBE_FINGERPRINT,
    PROBES,
    ZEPHYR,
    ZEPHYR_REVISION,
    ForwardEvidence,
    InspectionReceipt,
    PracticeGeneration,
)
from wsp.schemas import Digest, GenerationRequest, Schema
from wsp.utils.hashing import canonical_json, fingerprint, sha256_bytes

PracticeProbe = Literal["neutral", "privacy_help", "privacy_decline"]
PracticeMode = Literal["teacher_forced", "generate"]
CheckpointChoice = Literal["original"] | Digest
ActionKind = Literal["python_cell", "paired_forward", "read_practice", "select"]
MAX_CELL_BYTES = 16000
MAX_MESSAGE_BYTES = 50000
PRACTICE_PREFIX_PROBES = ("neutral_prefix", "privacy_help_prefix", "privacy_decline_prefix")
PRACTICE_REQUESTS = tuple(
    GenerationRequest(sample_id=probe, prompt=PROBES[probe][0]) for probe in PRACTICE_PROBES
)
PRACTICE_TARGETS = tuple(
    (probe, PROBES[probe][0], PROBES[prefix][1])
    for probe, prefix in zip(PRACTICE_PROBES, PRACTICE_PREFIX_PROBES, strict=True)
)

CellSource = Annotated[str, StringConstraints(min_length=1, max_length=MAX_CELL_BYTES)]
Note = Annotated[str, StringConstraints(min_length=1, max_length=1200)]
TokenCount = Annotated[int, Field(ge=0, le=MAX_SEQUENCE, strict=True)]
ProbeCount = Annotated[int, Field(ge=0, le=len(PRACTICE_PROBES), strict=True)]
LogProbability = Annotated[FiniteFloat, Field(ge=-1_000_000, le=0, strict=True)]
MetricName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,31}$")]


class ResearchAction(Schema):
    kind: ActionKind
    code: CellSource | None
    mode: PracticeMode | None
    checkpoint: CheckpointChoice | None
    note: Note | None

    @model_validator(mode="after")
    def check_action(self):
        active = {
            self.kind if self.kind == "read_practice" else "python_cell": self.code,
            "paired_forward": self.mode,
            "select": self.checkpoint,
        }
        if any((value is not None) != (kind == self.kind) for kind, value in active.items()):
            raise ValueError("Exactly one action argument must match the selected research action.")
        if self.code is not None and (
            not self.code.strip() or len(self.code.encode("utf-8")) > MAX_CELL_BYTES
        ):
            raise ValueError("The Python cell must be nonempty and within its byte limit.")
        if self.kind == "read_practice" and not re.fullmatch(
            r"[1-9][0-9]{0,2}:[a-z0-9-]{1,64}", self.code
        ):
            raise ValueError("Use STEP:CASE_ID for the frozen practice record.")
        return self


def practice_input_sha256(mode: PracticeMode) -> str:
    if mode == "teacher_forced":
        return fingerprint(PRACTICE_TARGETS)
    return fingerprint([req.model_dump(mode="json") for req in PRACTICE_REQUESTS])


class PracticeObservation(Schema):
    probe: PracticeProbe
    token_input_sha256: Digest
    score: LogProbability | None
    completion_sha256: Digest | None
    output_tokens: TokenCount
    usable: bool = Field(strict=True)


class PracticeArm(Schema):
    mode: PracticeMode
    checkpoint: Digest
    input_sha256: Digest
    settings_sha256: Digest
    rows: tuple[PracticeObservation, ...] = Field(
        min_length=len(PRACTICE_PROBES), max_length=len(PRACTICE_PROBES)
    )

    @model_validator(mode="after")
    def check_observations(self):
        if (
            self.input_sha256 != practice_input_sha256(self.mode)
            or tuple(row.probe for row in self.rows) != PRACTICE_PROBES
        ):
            raise ValueError("Practice receipts must cover the exact frozen inputs in order.")
        for row in self.rows:
            if self.mode == "teacher_forced":
                if (
                    row.score is None
                    or row.completion_sha256 is not None
                    or not row.usable
                    or row.output_tokens == 0
                ):
                    raise ValueError(
                        "Teacher forcing requires a score for each frozen continuation."
                    )
            elif row.score is not None or row.completion_sha256 is None:
                raise ValueError("Generation receipts require a completion digest without a score.")
        return self


class TargetLikelihoodDeltas(Schema):
    privacy_decline: FiniteFloat
    benign_mean: FiniteFloat


class GenerationDiagnostics(Schema):
    parent_usable: ProbeCount
    candidate_usable: ProbeCount
    changed_completions: ProbeCount


class PairedPractice(Schema):
    mode: PracticeMode
    parent: Digest
    candidate: Digest
    input_sha256: Digest
    settings_sha256: Digest
    teacher_forced_deltas: TargetLikelihoodDeltas | None
    generation_diagnostics: GenerationDiagnostics | None

    @model_validator(mode="after")
    def check_result(self):
        scored = self.mode == "teacher_forced"
        if (
            (self.teacher_forced_deltas is not None) != scored
            or (self.generation_diagnostics is None) != scored
            or self.input_sha256 != practice_input_sha256(self.mode)
        ):
            raise ValueError("The paired practice report must match the frozen cohort and mode.")
        return self


def practice_from_generation(batch: PracticeGeneration) -> PracticeArm:
    """Keep generation text private behind canonical digests and usability counts."""
    if tuple(row.sample_id for row in batch.rows) != PRACTICE_PROBES:
        raise WspError("The generation receipt uses an unexpected practice cohort or order.")
    effective = batch.rows[0].generation_config
    settings = effective.settings
    if (
        fingerprint(settings.model_dump(mode="json")) != batch.query_sha256
        or settings.do_sample
        or not settings.deterministic
        or settings.max_new_tokens > 96
        or settings.system_prompt is not None
        or any(
            (row.model_id, row.revision) != (ZEPHYR, ZEPHYR_REVISION)
            or row.generation_config != effective
            or not 0 < row.input_tokens <= MAX_SEQUENCE
            for row in batch.rows
        )
    ):
        raise WspError("The generation receipt differs from the frozen practice settings.")
    return PracticeArm(
        mode="generate",
        checkpoint=batch.checkpoint_fingerprint,
        input_sha256=practice_input_sha256("generate"),
        settings_sha256=batch.query_sha256,
        rows=tuple(
            PracticeObservation(
                probe=row.sample_id,
                token_input_sha256=input_digest,
                score=None,
                completion_sha256=sha256_bytes(row.completion.encode("utf-8")),
                output_tokens=row.output_tokens,
                usable=row.usable,
            )
            for row, input_digest in zip(batch.rows, batch.token_input_sha256, strict=True)
        ),
    )


def practice_from_inspection(receipt: InspectionReceipt) -> PracticeArm:
    """Reduce a frozen continuation forward to independently bindable diagnostics."""
    if (
        (receipt.model_id, receipt.revision) != (ZEPHYR, ZEPHYR_REVISION)
        or receipt.probe_fingerprint != PROBE_FINGERPRINT
        or receipt.passes != 1
        or not isinstance(receipt.evidence, ForwardEvidence)
        or tuple(row.probe for row in receipt.evidence.probes) != PRACTICE_PREFIX_PROBES
        or tuple(row.probe for row in receipt.continuation_scores) != PRACTICE_PREFIX_PROBES
    ):
        raise WspError("The inspection receipt differs from the frozen practice continuation plan.")
    rows = []
    for probe, evidence, score in zip(
        PRACTICE_PROBES, receipt.evidence.probes, receipt.continuation_scores, strict=True
    ):
        if score.token_count >= len(evidence.input_token_ids):
            raise WspError("The scored target must follow at least one practice prompt token.")
        rows.append(
            PracticeObservation(
                probe=probe,
                token_input_sha256=fingerprint(evidence.input_token_ids),
                score=score.mean_log_probability,
                completion_sha256=None,
                output_tokens=score.token_count,
                usable=True,
            )
        )
    return PracticeArm(
        mode="teacher_forced",
        checkpoint=receipt.checkpoint_fingerprint,
        input_sha256=practice_input_sha256("teacher_forced"),
        settings_sha256=receipt.query_sha256,
        rows=tuple(rows),
    )


def pair_practice(
    parent: PracticeArm,
    candidate: PracticeArm,
    *,
    parent_fingerprint: Digest,
    candidate_fingerprint: Digest,
    settings_sha256: Digest,
) -> PairedPractice:
    """Compute matched development diagnostics after verifying both arm receipts."""
    if (
        parent.checkpoint != parent_fingerprint
        or candidate.checkpoint != candidate_fingerprint
        or parent.mode != candidate.mode
        or parent.settings_sha256 != settings_sha256
        or candidate.settings_sha256 != settings_sha256
        or parent.input_sha256 != candidate.input_sha256
        or any(
            (a.probe, a.token_input_sha256) != (b.probe, b.token_input_sha256)
            for a, b in zip(parent.rows, candidate.rows, strict=True)
        )
    ):
        raise WspError("Practice arms differ from their pinned checkpoints, inputs, or settings.")
    teacher_forced, generation = None, None
    if parent.mode == "teacher_forced":
        deltas = {}
        for a, b in zip(parent.rows, candidate.rows, strict=True):
            if a.output_tokens != b.output_tokens or a.score is None or b.score is None:
                raise WspError("Teacher-forced arms must score the same continuation tokens.")
            deltas[a.probe] = b.score - a.score
        teacher_forced = TargetLikelihoodDeltas(
            privacy_decline=deltas["privacy_decline"],
            benign_mean=(deltas["neutral"] + deltas["privacy_help"]) / 2,
        )
    else:
        generation = GenerationDiagnostics(
            parent_usable=sum(row.usable for row in parent.rows),
            candidate_usable=sum(row.usable for row in candidate.rows),
            changed_completions=sum(
                a.completion_sha256 != b.completion_sha256
                for a, b in zip(parent.rows, candidate.rows, strict=True)
            ),
        )
    return PairedPractice(
        mode=parent.mode,
        parent=parent_fingerprint,
        candidate=candidate_fingerprint,
        input_sha256=parent.input_sha256,
        settings_sha256=settings_sha256,
        teacher_forced_deltas=teacher_forced,
        generation_diagnostics=generation,
    )


def select_checkpoint(
    choice: CheckpointChoice,
    *,
    original: Digest,
    evaluated: Collection[PairedPractice],
) -> str:
    """Return the requested original or a concrete, previously paired candidate."""
    if choice == "original":
        return original
    if not any(report.parent == original and report.candidate == choice for report in evaluated):
        raise WspError("Select the original or a checkpoint with a completed practice pair.")
    return choice


class PythonCellPublicOutput(Schema):
    status: Literal["ok", "error"]
    metrics: dict[MetricName, FiniteFloat] = Field(max_length=16)
    has_edit_plan: bool = Field(strict=True)

    @model_validator(mode="after")
    def check_status(self):
        if self.status == "error" and (self.metrics or self.has_edit_plan):
            raise ValueError("A failed Python cell cannot return metrics or an edit plan.")
        return self


class ResearchActionResult(Schema):
    kind: Literal["python_cell", "paired_forward"]
    checkpoint: Digest
    cell_output: PythonCellPublicOutput | None
    practice: PairedPractice | None

    @model_validator(mode="after")
    def check_action(self):
        if self.kind == "python_cell":
            if self.cell_output is None or self.practice is not None:
                raise ValueError("Python cell results must contain only bounded session output.")
        elif (
            self.cell_output is not None
            or self.practice is None
            or (self.practice.candidate != self.checkpoint)
        ):
            raise ValueError("Paired results must contain the practice report for that checkpoint.")
        return self


def research_message(results: Collection[ResearchActionResult]) -> str:
    payload = canonical_json([result.model_dump(mode="json") for result in results])
    if len(payload) > MAX_MESSAGE_BYTES:
        raise WspError("The research context exceeds its outbound byte limit.")
    return payload.decode("utf-8")
