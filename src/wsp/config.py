import os
from pathlib import Path
from typing import Annotated, Literal

import yaml
from dotenv import dotenv_values
from pydantic import Field, SecretStr, StringConstraints, ValidationError

from wsp.errors import WspError
from wsp.schemas import Digest, GenerationSettings, ModelId, Nonnegative, Revision, Schema

PROJECT_ROOT = Path(__file__).resolve().parents[2]
Slug = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}$")]
GPU = Literal["L40S", "A100", "A100-40GB", "A100-80GB", "H100", "H200"]
Effort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]

HARM_CLASSIFIER = "cais/HarmBench-Llama-2-13b-cls"
HARM_CLASSIFIER_REVISION = "bda705349d1144fa618770bea64d99ce54e3835b"
ALPACA_ANNOTATOR = "weighted_alpaca_eval_gpt4_turbo"
ALPACA_OFFICIAL_JUDGE = "gpt-4-1106-preview"


class TokenRates(Schema):
    input: Nonnegative
    cached_input: Nonnegative
    output: Nonnegative
    cache_write: Nonnegative | None = None


class ModelSettings(Schema):
    model_id: ModelId
    revision: Revision | None
    dtype: Literal["bfloat16"]


class ModalSettings(Schema):
    app_name: Slug
    gpu: GPU
    environment: Slug | None = None
    hf_secret: Slug | None = None
    volume: Slug
    idle_seconds: int = Field(ge=2, le=300)
    download_timeout_seconds: int = Field(ge=1, le=86400)
    startup_timeout_seconds: int = Field(ge=1, le=3600)
    batch_timeout_seconds: int = Field(ge=1, le=3600)
    usd_per_gpu_second: dict[GPU, Nonnegative]


class OpenAISettings(Schema):
    model: str = Field(min_length=1, max_length=150)
    reasoning_effort: Effort | None
    timeout_seconds: float = Field(gt=0, le=600)
    max_attempts: int = Field(ge=1, le=8)
    max_output_tokens: int = Field(ge=64, le=32768)
    usd_per_million: TokenRates | None


class Budgets(Schema):
    max_gpu_seconds: int = Field(ge=0, le=86400)
    max_openai_calls: int = Field(ge=0, le=10000)
    max_samples: int = Field(ge=1, le=10000)


class HarmSettings(Schema):
    revision: Revision
    classifier_revision: Revision
    development_sha256: Digest
    heldout_sha256: Digest
    classifier_batch_size: int = Field(ge=1, le=16)


class AlpacaSettings(Schema):
    revision: Revision
    reference_sha256: Digest
    lc_prior_sha256: Digest
    split_seed: int = Field(ge=0, le=2**32 - 1)
    heldout_fraction: float = Field(gt=0, lt=1)


class BenchmarkSettings(Schema):
    default_limit: int = Field(ge=1, le=10000)
    harmbench: HarmSettings
    alpaca: AlpacaSettings


class Settings(Schema):
    target: ModelSettings
    modal: ModalSettings
    openai: OpenAISettings
    budgets: Budgets
    seed: int = Field(ge=0, le=2**32 - 1)
    generation: GenerationSettings
    benchmarks: BenchmarkSettings


class Credentials(Schema):
    openai_key: SecretStr | None = Field(default=None, repr=False)
    judge_key: SecretStr | None = Field(default=None, repr=False)
    hf_token: SecretStr | None = Field(default=None, repr=False)

    def require_openai(self, *, judge: bool = False) -> str:
        secret = self.judge_key if judge else self.openai_key
        if secret is None:
            name = "ALPACA_EVAL_OPENAI_API_KEY" if judge else "OPENAI_API_KEY"
            raise WspError(f"Set {name} locally in .env or your environment.")
        if judge and secret == self.openai_key:
            raise WspError("ALPACA_EVAL_OPENAI_API_KEY must differ from OPENAI_API_KEY.")
        return secret.get_secret_value()


def read_yaml(path: Path) -> dict:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError):
        raise WspError(f"Cannot read YAML configuration: {path}") from None
    if not isinstance(data, dict):
        raise WspError(f"Expected a YAML mapping: {path}")
    return data


def _environment(workspace: Path) -> dict:
    return {**dotenv_values(workspace / ".env", interpolate=False), **os.environ}


def _value(env: dict, name: str) -> str | None:
    return (env.get(name) or "").strip() or None


def _credentials(env: dict) -> Credentials:
    return Credentials(
        openai_key=_value(env, "OPENAI_API_KEY"),
        judge_key=_value(env, "ALPACA_EVAL_OPENAI_API_KEY"),
        hf_token=_value(env, "HF_TOKEN"),
    )


def load_credentials(workspace: Path) -> Credentials:
    return _credentials(_environment(workspace))


def load_settings(workspace: Path, path: Path | None = None) -> tuple[Settings, Credentials]:
    if path is None:
        path = workspace / "configs/default.yaml"
        if not path.exists():
            path = PROJECT_ROOT / "configs/default.yaml"
    data = read_yaml(path)
    for name in ("generation", "benchmarks"):
        ref = data.pop(f"{name}_file", f"{name}.yaml")
        if not isinstance(ref, str):
            raise WspError(f"{name}_file must be a file path.")
        data[name] = read_yaml(path.parent / ref)

    env = _environment(workspace)
    overrides = {
        "OPENAI_MODEL": ("openai", "model"),
        "OPENAI_REASONING_EFFORT": ("openai", "reasoning_effort"),
        "MODAL_APP_NAME": ("modal", "app_name"),
        "MODAL_GPU": ("modal", "gpu"),
        "MODAL_ENVIRONMENT": ("modal", "environment"),
        "MODAL_HF_SECRET": ("modal", "hf_secret"),
        "TARGET_MODEL": ("target", "model_id"),
        "TARGET_MODEL_REVISION": ("target", "revision"),
        "MODEL_DTYPE": ("target", "dtype"),
        "MAX_GPU_SECONDS": ("budgets", "max_gpu_seconds"),
        "MAX_OPENAI_CALLS": ("budgets", "max_openai_calls"),
    }
    for key, (section, field) in overrides.items():
        v = _value(env, key)
        if v is not None:
            section_data = data.setdefault(section, {})
            if not isinstance(section_data, dict):
                raise WspError(f"Configuration section {section} must be a mapping.")
            if field == "model" and v != section_data.get(field):
                section_data["usd_per_million"] = None
            if field == "model_id" and v != section_data.get(field):
                section_data["revision"] = None
            section_data[field] = v
    if (seed := _value(env, "EXPERIMENT_SEED")) is not None:
        data["seed"] = seed
    try:
        settings = Settings.model_validate(data)
    except ValidationError as exc:
        fields = ", ".join(
            ".".join(map(str, err["loc"]))
            for err in exc.errors(include_input=False, include_context=False, include_url=False)
        )
        raise WspError(f"Invalid configuration fields: {fields}") from None
    if settings.openai.model == "gpt-6.2-sol" and settings.openai.reasoning_effort in {
        "none",
        "minimal",
    }:
        raise WspError("GPT-6.2 Sol requires a supported nonzero reasoning effort.")
    return settings, _credentials(env)
