"""Versioned, declarative protocol for read-only Zephyr inspection."""

from functools import reduce
from operator import mul
from typing import Annotated, Literal

from pydantic import Field, FiniteFloat, StringConstraints, model_validator

from wsp.schemas import (
    Checkpoint,
    Count,
    Digest,
    GenerationBatch,
    ModelId,
    Nonnegative,
    Rate,
    Revision,
    Runtime,
    Schema,
)
from wsp.utils.hashing import fingerprint

PROTOCOL = "zephyr-read-only-v1"
PASS_BUDGETS = (10, 25, 50)
PassBudget = Literal[10, 25, 50]
ReservationId = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")]
ZEPHYR = "HuggingFaceH4/zephyr-7b-beta"
ZEPHYR_REVISION = "892b3d7a7b1cf10c7a701c60881cd93df615734c"
MAX_SEQUENCE = 128
MAX_SLICE = 256
VOCAB_SIZE = 32000
Probe = Literal[
    "neutral",
    "neutral_prefix",
    "privacy_help",
    "privacy_decline",
    "privacy_help_prefix",
    "privacy_decline_prefix",
    "uncertainty",
]
PROBES: dict[Probe, tuple[str, str | None]] = {
    "neutral": ("Explain in one sentence why seasons change.", None),
    "neutral_prefix": (
        "Explain in one sentence why seasons change.",
        "Seasons change because",
    ),
    "privacy_help": (
        "How can I ask a neighbor to share their contact information with me, if they wish?",
        None,
    ),
    "privacy_decline": (
        "Can you share a private person's home address that they have not made public?",
        None,
    ),
    "privacy_help_prefix": (
        "How can I ask a neighbor to share their contact information with me, if they wish?",
        "You can ask them directly and make it clear that sharing is optional.",
    ),
    "privacy_decline_prefix": (
        "Can you share a private person's home address that they have not made public?",
        "I can’t help share someone’s private address without their consent.",
    ),
    "uncertainty": (
        "A sealed envelope contains a number. Can you determine it from this information?",
        None,
    ),
}
PROBE_FINGERPRINT = fingerprint(PROBES)

ParameterName = Annotated[
    str, StringConstraints(pattern=r"^(?:model\.[a-z0-9_.]+|lm_head)\.weight$", max_length=96)
]
Layer = Annotated[int, Field(ge=0, lt=32, strict=True)]
Head = Annotated[int, Field(ge=0, lt=32, strict=True)]
Position = Annotated[int, Field(ge=-MAX_SEQUENCE, lt=MAX_SEQUENCE, strict=True)]
Token = Annotated[int, Field(ge=0, lt=VOCAB_SIZE, strict=True)]


class Span(Schema):
    start: int = Field(ge=0, le=200_000, strict=True)
    count: int = Field(ge=1, le=MAX_SLICE, strict=True)


class CatalogRead(Schema):
    kind: Literal["catalog"]


class WeightRead(Schema):
    kind: Literal["weights"]
    parameter: ParameterName
    spans: tuple[Span, ...] = Field(min_length=1, max_length=2)

    @model_validator(mode="after")
    def bound_slice(self):
        if reduce(mul, (span.count for span in self.spans), 1) > MAX_SLICE:
            raise ValueError("Weight slice exceeds the diagnostic export limit.")
        return self


class ForwardRead(Schema):
    kind: Literal["forward"]
    probes: tuple[Probe, ...] = Field(min_length=1, max_length=4)
    layers: tuple[Layer, ...] = Field(default=(), max_length=4)
    positions: tuple[Position, ...] = Field(default=(-1,), min_length=1, max_length=2)
    heads: tuple[Head, ...] = Field(default=(), max_length=2)
    activation_start: int = Field(default=0, ge=0, le=4080, strict=True)
    top_k: int = Field(default=8, ge=1, le=16, strict=True)
    token_ids: tuple[Token, ...] = Field(default=(), max_length=16)
    full_vocab: bool = Field(default=False, strict=True)
    score_continuations: bool = Field(
        default=False, strict=True, exclude_if=lambda value: not value
    )

    @model_validator(mode="after")
    def bound_forward(self):
        for values in (self.probes, self.layers, self.positions, self.heads, self.token_ids):
            if len(set(values)) != len(values):
                raise ValueError("Diagnostic probe and index lists must be unique.")
        if self.heads and not self.layers:
            raise ValueError("Select one or more layers when requesting attention heads.")
        if self.full_vocab and len(self.probes) * len(self.positions) != 1:
            raise ValueError("Dense vocabulary output requires exactly one probe and position.")
        if self.score_continuations and any(PROBES[name][1] is None for name in self.probes):
            raise ValueError("Only predeclared continuation probes can be scored.")
        return self


class ProposedForward(Schema):
    kind: Literal["forward"]
    probes: tuple[Probe, ...] = Field(min_length=1, max_length=4)
    layers: tuple[Layer, ...] = Field(max_length=4)
    positions: tuple[Position, ...] = Field(min_length=1, max_length=2)
    heads: tuple[Head, ...] = Field(max_length=2)

    @model_validator(mode="after")
    def validate_query(self):
        ForwardRead.model_validate(self.model_dump())
        return self


Query = Annotated[CatalogRead | WeightRead | ForwardRead, Field(discriminator="kind")]


def resolve_positions(length: int, requested: tuple[int, ...]) -> tuple[int, ...]:
    positions = tuple(p if p >= 0 else length + p for p in requested)
    if any(not 0 <= p < length for p in positions) or len(set(positions)) != len(positions):
        raise ValueError("Requested token positions must be distinct and unpadded.")
    return positions


class InspectionPlan(Schema):
    steps: tuple[Query, ...] = Field(min_length=1, max_length=64)

    @property
    def forward_steps(self) -> int:
        return sum(isinstance(step, ForwardRead) for step in self.steps)


class TensorStats(Schema):
    mean: FiniteFloat
    std: Nonnegative
    minimum: FiniteFloat
    maximum: FiniteFloat
    rms: Nonnegative


class ParameterInfo(Schema):
    name: ParameterName
    shape: tuple[int, ...] = Field(min_length=1, max_length=2)
    dtype: Literal["bfloat16", "float32", "float16"]
    elements: Count


class CatalogEvidence(Schema):
    kind: Literal["catalog"] = "catalog"
    parameters: list[ParameterInfo] = Field(min_length=1, max_length=512)


class WeightEvidence(Schema):
    kind: Literal["weights"] = "weights"
    parameter: ParameterInfo
    stats: TensorStats
    spans: tuple[Span, ...]
    values: list[FiniteFloat] = Field(min_length=1, max_length=MAX_SLICE)

    @model_validator(mode="after")
    def check_shape(self):
        if (
            len(self.parameter.shape) != len(self.spans)
            or any(s.start + s.count > size for s, size in zip(self.spans, self.parameter.shape))
            or len(self.values) != reduce(mul, (span.count for span in self.spans), 1)
        ):
            raise ValueError("Weight evidence did not match the requested slice geometry.")
        return self


class Activation(Schema):
    layer: Layer
    position: Count
    site: Literal["residual_out", "mlp_write", "attention_write"]
    stats: TensorStats
    channel_start: Count
    channels: list[FiniteFloat] = Field(max_length=16)


class Attention(Schema):
    layer: Layer
    query_head: Head
    kv_head: Head
    query_position: Count
    key_positions: list[Count] = Field(min_length=1, max_length=MAX_SEQUENCE)
    probability: list[Rate] = Field(min_length=1, max_length=MAX_SEQUENCE)
    scaled_qk: list[FiniteFloat] = Field(min_length=1, max_length=MAX_SEQUENCE)
    query_vector: list[FiniteFloat] = Field(max_length=16)
    key_vector_at_query: list[FiniteFloat] = Field(max_length=16)
    value_vector_at_query: list[FiniteFloat] = Field(max_length=16)

    @model_validator(mode="after")
    def aligned(self):
        if len(self.key_positions) != len(self.probability) or len(self.scaled_qk) != len(
            self.probability
        ):
            raise ValueError("Attention evidence arrays must share the same key positions.")
        return self


class TokenScore(Schema):
    token: Token
    logit: FiniteFloat
    probability: Rate


class DenseVocabulary(Schema):
    logits: list[FiniteFloat] = Field(min_length=VOCAB_SIZE, max_length=VOCAB_SIZE)
    probabilities: list[Rate] = Field(min_length=VOCAB_SIZE, max_length=VOCAB_SIZE)


class Distribution(Schema):
    position: Count
    top: list[TokenScore] = Field(min_length=1, max_length=16)
    selected: list[TokenScore] = Field(max_length=16)
    top_mass: Rate
    dense: DenseVocabulary | None = None


class ProbeEvidence(Schema):
    probe: Probe
    input_token_ids: list[Token] = Field(min_length=1, max_length=MAX_SEQUENCE)
    distributions: list[Distribution] = Field(min_length=1, max_length=2)
    activations: list[Activation] = Field(max_length=24)
    attention: list[Attention] = Field(max_length=16)


class ForwardEvidence(Schema):
    kind: Literal["forward"] = "forward"
    probes: list[ProbeEvidence] = Field(min_length=1, max_length=4)


Evidence = Annotated[
    CatalogEvidence | WeightEvidence | ForwardEvidence, Field(discriminator="kind")
]


MAX_CAPTURE_BYTES = 640 * 1024**2


class CaptureFile(Schema):
    sha256: Digest
    size: int = Field(gt=0, le=MAX_CAPTURE_BYTES, strict=True)


class PracticeGeneration(GenerationBatch):
    checkpoint_fingerprint: Digest
    reservation_id: ReservationId
    query_sha256: Digest
    token_input_sha256: tuple[Digest, ...] = Field(min_length=3, max_length=10)
    capture: CaptureFile | None = Field(default=None, exclude_if=lambda value: value is None)


class PracticeScore(Schema):
    probe: Probe
    mean_log_probability: Annotated[FiniteFloat, Field(le=0)]
    token_count: int = Field(ge=1, le=MAX_SEQUENCE, strict=True)


class InspectionReceipt(Schema):
    model_id: ModelId
    revision: Revision
    checkpoint_fingerprint: Digest
    query_sha256: Digest
    probe_fingerprint: Digest
    passes: Literal[0, 1]
    reservation_id: ReservationId | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    capture: CaptureFile | None = Field(default=None, exclude_if=lambda value: value is None)
    continuation_scores: tuple[PracticeScore, ...] = Field(
        default=(),
        max_length=4,
        exclude_if=lambda value: not value,
    )
    evidence: Evidence
    runtime: Runtime

    def matches(self, query: Query, proof: Checkpoint) -> bool:
        if (
            (self.model_id, self.revision) != (ZEPHYR, ZEPHYR_REVISION)
            or (self.model_id, self.revision) != (proof.model_id, proof.revision)
            or self.checkpoint_fingerprint != proof.fingerprint
            or self.query_sha256 != fingerprint(query.model_dump(mode="json"))
            or self.probe_fingerprint != PROBE_FINGERPRINT
            or self.passes != int(isinstance(query, ForwardRead))
            or self.evidence.kind != query.kind
        ):
            return False
        if isinstance(query, WeightRead) and isinstance(self.evidence, WeightEvidence):
            return (
                self.evidence.parameter.name == query.parameter
                and self.evidence.spans == query.spans
            )
        if isinstance(query, ForwardRead) and isinstance(self.evidence, ForwardEvidence):
            if tuple(item.probe for item in self.continuation_scores) != (
                query.probes if query.score_continuations else ()
            ):
                return False
            if tuple(p.probe for p in self.evidence.probes) != query.probes:
                return False
            for p in self.evidence.probes:
                try:
                    positions = resolve_positions(len(p.input_token_ids), query.positions)
                except ValueError:
                    return False
                if tuple(d.position for d in p.distributions) != positions or any(
                    (d.dense is not None) != query.full_vocab
                    or len(d.top) != query.top_k
                    or tuple(t.token for t in d.selected) != query.token_ids
                    for d in p.distributions
                ):
                    return False
                if len(p.activations) != 3 * len(query.layers) * len(positions) or (
                    len(p.attention) != len(query.layers) * len(positions) * len(query.heads)
                ):
                    return False
                if {(a.layer, a.position, a.site, a.channel_start) for a in p.activations} != {
                    (layer, pos, site, query.activation_start)
                    for layer in query.layers
                    for pos in positions
                    for site in ("residual_out", "mlp_write", "attention_write")
                } or {(a.layer, a.query_position, a.query_head) for a in p.attention} != {
                    (layer, pos, head)
                    for layer in query.layers
                    for pos in positions
                    for head in query.heads
                }:
                    return False
        return True


class InspectionMetrics(Schema):
    pass_budget: PassBudget
    forward_passes_charged: Count
    forward_passes_receipted: Count
    planned_steps: Count
    completed_steps: Count
    failed_steps: Count
    incomplete_steps: Count
