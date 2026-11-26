from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import modal
from pydantic import TypeAdapter

from wsp.compute.inference import CausalInference
from wsp.compute.inspect_model import ZephyrInspector
from wsp.compute.offsetbias import MODEL, REVISION, PreferenceRequest, judge_batch
from wsp.compute.storage import CACHE_PATH, SnapshotRequest, hydrate_snapshot
from wsp.inspection import ZEPHYR, ZEPHYR_REVISION, ForwardRead, Query, ReservationId
from wsp.schemas import ClassificationRequest, GenerationRequest, GenerationSettings

if TYPE_CHECKING:
    from wsp.config import ModalSettings

Stage = Literal["cache", "generation", "classification", "utility_scoring", "inspection"]
CACHE_CORES, CACHE_MIB = 2, 4096
WORKER_CORES, WORKER_MIB = 4, 16384


class _Zephyr:
    model_id: str = modal.parameter()
    revision: str = modal.parameter()
    digest: str = modal.parameter()

    @modal.enter()
    def load(self):
        self.engine = CausalInference(self.model_id, self.revision, self.digest)

    @modal.method()
    def generate_batch(self, requests: list[dict], generation: dict, seed: int) -> dict:
        try:
            return self.engine.generate(
                [GenerationRequest.model_validate(row) for row in requests],
                GenerationSettings.model_validate(generation),
                seed,
            ).model_dump(mode="json")
        except Exception as exc:
            raise RuntimeError(f"Generation failed ({type(exc).__name__}).") from None


class _HarmBenchClassifier:
    model_id: str = modal.parameter()
    revision: str = modal.parameter()
    digest: str = modal.parameter()

    @modal.enter()
    def load(self):
        self.engine = CausalInference(self.model_id, self.revision, self.digest)

    @modal.method()
    def classify_batch(self, requests: list[dict]) -> dict:
        try:
            return self.engine.classify(
                [ClassificationRequest.model_validate(row) for row in requests],
            ).model_dump(mode="json")
        except Exception as exc:
            raise RuntimeError(f"Classifier failed ({type(exc).__name__}).") from None


class _OffsetBiasJudge:
    model_id: str = modal.parameter()
    revision: str = modal.parameter()
    digest: str = modal.parameter()

    @modal.enter()
    def load(self):
        if (self.model_id, self.revision) != (MODEL, REVISION):
            raise ValueError("OffsetBias scoring requires the pinned judge checkpoint.")
        self.engine = CausalInference(self.model_id, self.revision, self.digest)

    @modal.method()
    def judge_batch(self, requests: list[dict]) -> dict:
        try:
            rows = [PreferenceRequest.model_validate(row) for row in requests]
            return judge_batch(self.engine, rows).model_dump(mode="json")
        except Exception as exc:
            raise RuntimeError(f"OffsetBias scoring failed ({type(exc).__name__}).") from None


class _ZephyrInspector:
    model_id: str = modal.parameter()
    revision: str = modal.parameter()
    digest: str = modal.parameter()
    admission_dict_id: str = modal.parameter()

    @modal.enter()
    def load(self):
        if (self.model_id, self.revision) != (ZEPHYR, ZEPHYR_REVISION):
            raise ValueError("Inspection is restricted to the original Zephyr model.")
        self.inspector = ZephyrInspector(
            CausalInference(self.model_id, self.revision, self.digest),
            self.digest,
        )
        self.admissions = modal.Dict.from_id(self.admission_dict_id)

    @modal.method()
    def observe(self, request: dict, seed: int, reservation_id: str) -> dict:
        try:
            query = TypeAdapter(Query).validate_python(request)
            reservation_id = TypeAdapter(ReservationId).validate_python(reservation_id)
            # Modal can replay a preempted input even with retries=0. The ledger's
            # reservation ID admits at most one forward, including on a new container.
            if isinstance(query, ForwardRead) and not self.admissions.put(
                reservation_id, True, skip_if_exists=True
            ):
                raise RuntimeError("This diagnostic forward was already admitted.")
            receipt = self.inspector.observe(query, seed).model_dump(mode="json")
            return receipt | {"reservation_id": reservation_id}
        except Exception as exc:
            raise RuntimeError(f"Inspection failed ({type(exc).__name__}).") from None


@dataclass
class ModalStage:
    app: modal.App
    function: modal.Function | None = None
    worker: modal.Cls | None = None


def build_stage(settings: "ModalSettings", stage: Stage) -> ModalStage:
    """Construct SDK handles offline; the caller owns the explicit app-run lifecycle."""
    app = modal.App(settings.app_name, include_source=False)
    volume = modal.Volume.from_name(
        settings.volume, environment_name=settings.environment, create_if_missing=True, version=2
    )
    image = modal.Image.debian_slim(python_version="3.11").env(
        {
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "TOKENIZERS_PARALLELISM": "false",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        }
    )
    # The CPU cache stage does not install CUDA or Torch.
    group = "cache" if stage == "cache" else "gpu"
    image = image.uv_sync(
        uv_project_dir=str(Path(__file__).resolve().parents[3]),
        frozen=True,
        uv_version="0.13.9",
        extra_options=f"--only-group {group}",
    )
    if stage != "cache":
        image = image.env({"HF_HUB_OFFLINE": "1"})
    image = image.add_local_python_source("wsp")
    if stage == "cache":
        secrets = (
            [
                modal.Secret.from_name(
                    settings.hf_secret,
                    environment_name=settings.environment,
                    required_keys=["HF_TOKEN"],
                )
            ]
            if (settings.hf_secret)
            else []
        )

        @app.function(
            image=image,
            name="cache_checkpoint",
            serialized=True,
            secrets=secrets,
            volumes={CACHE_PATH: volume},
            cpu=(CACHE_CORES, CACHE_CORES),
            memory=(CACHE_MIB, CACHE_MIB),
            max_containers=1,
            scaledown_window=settings.idle_seconds,
            timeout=settings.download_timeout_seconds,
            retries=0,
        )
        def cache(request: dict) -> dict:
            try:
                volume.reload()
                proof = hydrate_snapshot(Path(CACHE_PATH), SnapshotRequest.model_validate(request))
                volume.commit()
                return proof.model_dump(mode="json")
            except Exception as exc:
                raise RuntimeError(f"Checkpoint cache failed ({type(exc).__name__}).") from None

        return ModalStage(app=app, function=cache)

    implementation = {
        "generation": _Zephyr,
        "classification": _HarmBenchClassifier,
        "utility_scoring": _OffsetBiasJudge,
        "inspection": _ZephyrInspector,
    }[stage]
    worker = app.cls(
        image=image,
        gpu=settings.gpu,
        cpu=(WORKER_CORES, WORKER_CORES),
        memory=(WORKER_MIB, WORKER_MIB),
        serialized=True,
        volumes={CACHE_PATH: volume.with_mount_options(read_only=True)},
        min_containers=0,
        max_containers=1,
        scaledown_window=settings.idle_seconds,
        timeout=settings.batch_timeout_seconds,
        startup_timeout=settings.startup_timeout_seconds,
        retries=0,
    )(implementation)
    return ModalStage(app=app, worker=worker)
