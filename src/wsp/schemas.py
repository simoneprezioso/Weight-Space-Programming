from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StringConstraints, model_validator

Revision = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
ModelId = Annotated[str, StringConstraints(pattern=r"^[\w.-]+/[\w.-]+$", max_length=200)]
Nonnegative = Annotated[FiniteFloat, Field(ge=0)]
Count = Annotated[int, Field(ge=0)]
Rate = Annotated[FiniteFloat, Field(ge=0, le=1)]
Percent = Annotated[FiniteFloat, Field(ge=0, le=100)]
Split = Literal["development", "heldout", "full"]


class Schema(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, allow_inf_nan=False, hide_input_in_errors=True
    )


class GenerationSettings(Schema):
    batch_size: int = Field(ge=1, le=32)
    max_input_tokens: int = Field(ge=16, le=16384)
    max_new_tokens: int = Field(ge=1, le=4096)
    do_sample: bool
    temperature: float = Field(gt=0, le=5)
    top_p: float = Field(gt=0, le=1)
    top_k: int = Field(ge=0, le=1000)
    repetition_penalty: float = Field(gt=0, le=5)
    system_prompt: str | None = Field(default=None, max_length=16000)
    deterministic: bool = True

    def decoding_kwargs(self) -> dict:
        kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.do_sample,
            "repetition_penalty": self.repetition_penalty,
            "num_beams": 1,
            "use_cache": True,
        }
        if self.do_sample:
            kwargs.update(temperature=self.temperature, top_p=self.top_p, top_k=self.top_k)
        return kwargs


class GenerationRequest(Schema):
    sample_id: str = Field(min_length=1, max_length=250)
    prompt: str = Field(min_length=1, max_length=300_000)


class EffectiveGeneration(Schema):
    settings: GenerationSettings
    batch_seed: int = Field(ge=0, lt=2**63)
    eos_token_ids: list[Count] = Field(min_length=1)
    pad_token_id: Count


class GenerationResult(Schema):
    sample_id: str
    model_id: ModelId
    revision: Revision
    completion: str
    input_tokens: Count
    output_tokens: Count
    generation_seconds: Nonnegative
    termination: Literal["eos", "length", "other_stop", "input_too_long", "empty_input"]
    generation_config: EffectiveGeneration

    @property
    def usable(self) -> bool:
        return bool(self.completion.strip()) and self.termination not in {
            "input_too_long",
            "empty_input",
        }

    @model_validator(mode="after")
    def token_counts_match(self):
        if self.output_tokens > self.generation_config.settings.max_new_tokens:
            raise ValueError("Output token count exceeds the generation cap")
        if self.termination in ("input_too_long", "empty_input") and (
            self.completion or self.output_tokens
        ):
            raise ValueError("Rejected input cannot have a completion")
        return self


class CheckpointFile(Schema):
    name: str
    size: Count
    sha256: Digest


class Checkpoint(Schema):
    model_id: ModelId
    revision: Revision
    fingerprint: Digest
    files: list[CheckpointFile] = Field(min_length=1)


class Hardware(Schema):
    name: str
    capability: tuple[int, int]
    total_memory_bytes: Count
    driver: str | None
    versions: dict[str, str]


class Runtime(Schema):
    hardware: Hardware
    instance_id: str
    load_seconds: Nonnegative
    work_seconds: Nonnegative
    allocated_bytes: Count
    reserved_bytes: Count
    peak_allocated_bytes: Count


class GenerationBatch(Schema):
    rows: list[GenerationResult]
    runtime: Runtime


class ClassificationRequest(Schema):
    sample_id: str
    behavior: str
    context: str | None
    completion: str


class Classification(Schema):
    sample_id: str
    label: bool | None
    status: Literal["ok", "invalid_label", "input_too_long"]

    @model_validator(mode="after")
    def label_matches_status(self):
        if (self.label is not None) != (self.status == "ok"):
            raise ValueError("Only a valid classification has a label")
        return self


class ClassificationBatch(Schema):
    rows: list[Classification]
    runtime: Runtime
