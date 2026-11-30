from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import modal
from pydantic import TypeAdapter

from wsp.compute.generation_trace import GenerationTrace
from wsp.compute.inference import CausalInference
from wsp.compute.inspect_model import ZephyrInspector
from wsp.compute.offsetbias import MODEL, REVISION, PreferenceRequest, judge_batch
from wsp.compute.practice_artifacts import (
    ARTIFACT_MOUNT,
    CAPTURE_MOUNT,
    activation_path,
    candidate_path,
    edit_request_path,
)
from wsp.compute.storage import CACHE_PATH, SnapshotRequest, hydrate_snapshot, snapshot_path
from wsp.errors import WspError
from wsp.inspection import (
    ZEPHYR,
    ZEPHYR_REVISION,
    CaptureFile,
    ForwardRead,
    PracticeGeneration,
    Query,
    ReservationId,
)
from wsp.schemas import Checkpoint, ClassificationRequest, GenerationRequest, GenerationSettings
from wsp.utils.hashing import fingerprint, sha256_file

if TYPE_CHECKING:
    from wsp.config import ModalSettings

Stage = Literal[
    "cache",
    "generation",
    "classification",
    "utility_scoring",
    "inspection",
    "publish",
    "research_publish",
]
ArtifactMode = Literal["capture", "candidate", "exp8_capture", "exp8_candidate"]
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
    artifact_run_id: str = modal.parameter(default="")
    artifact_volume_id: str = modal.parameter(default="")
    use_candidate: bool = modal.parameter(default=False)
    candidate_slot: str = modal.parameter(default="")
    exp8_capture: bool = modal.parameter(default=False)

    @modal.enter()
    def load(self):
        if (self.model_id, self.revision) != (ZEPHYR, ZEPHYR_REVISION):
            raise ValueError("Inspection requires the pinned Zephyr model lineage.")
        options = {}
        if self.use_candidate:
            options["checkpoint_path"] = (
                Path(ARTIFACT_MOUNT)
                / candidate_path(self.artifact_run_id, self.candidate_slot)
                / "checkpoint"
            )
        self.inspector = ZephyrInspector(
            CausalInference(self.model_id, self.revision, self.digest, **options),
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
            options = {}
            if self.artifact_volume_id and (self.exp8_capture or not self.use_candidate):
                if not isinstance(query, ForwardRead):
                    raise ValueError("Full captures require a diagnostic forward.")
                root = CAPTURE_MOUNT if self.exp8_capture else ARTIFACT_MOUNT
                path = Path(root) / activation_path(
                    self.artifact_run_id,
                    reservation_id,
                )
                path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                options["full_capture_path"] = path
            receipt = self.inspector.observe(query, seed, **options).model_dump(mode="json")
            if options:
                capture = CaptureFile(sha256=sha256_file(path), size=path.stat().st_size)
                modal.Volume.from_id(self.artifact_volume_id).commit()
                receipt["capture"] = capture.model_dump(mode="json")
            return receipt | {"reservation_id": reservation_id}
        except Exception as exc:
            raise RuntimeError(f"Inspection failed ({type(exc).__name__}).") from None

    @modal.method()
    def generate_practice(
        self, requests: list[dict], generation: dict, seed: int, reservation_id: str
    ) -> dict:
        try:
            operation = TypeAdapter(ReservationId).validate_python(reservation_id)
            config = GenerationSettings.model_validate(generation)
            if config.do_sample or config.max_new_tokens > 96 or config.system_prompt is not None:
                raise ValueError("The practice decoding configuration exceeds its approved scope.")
            if not self.admissions.put(operation, True, skip_if_exists=True):
                raise RuntimeError("This practice generation was already admitted.")
            if not self.exp8_capture or not self.artifact_volume_id:
                raise ValueError("The graded practice pass requires its private capture mount.")
            engine = self.inspector.engine
            rows = [GenerationRequest.model_validate(item) for item in requests]
            if len(rows) != 10 or len({row.sample_id for row in rows}) != 10:
                raise ValueError("Practice requires ten operator-frozen inputs.")
            trace = GenerationTrace(tuple(row.sample_id for row in rows))
            with ExitStack() as hooks:
                trace.install(hooks, engine.model)
                batch = engine.generate(rows, config, seed)
            inputs = tuple(fingerprint(row) for row in engine.prompt_token_ids(rows, config))
            path = Path(CAPTURE_MOUNT) / activation_path(self.artifact_run_id, operation)
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            trace.save(
                path,
                batch,
                {
                    "checkpoint_fingerprint": self.digest,
                    "reservation_id": operation,
                    "token_input_sha256": inputs,
                    "reply_sha256": [fingerprint(row.completion) for row in batch.rows],
                },
            )
            capture = CaptureFile(sha256=sha256_file(path), size=path.stat().st_size)
            modal.Volume.from_id(self.artifact_volume_id).commit()
            return PracticeGeneration(
                **batch.model_dump(),
                checkpoint_fingerprint=self.digest,
                reservation_id=operation,
                query_sha256=fingerprint(generation),
                token_input_sha256=inputs,
                capture=capture,
            ).model_dump(mode="json")
        except Exception as exc:
            raise RuntimeError(f"Practice generation failed ({type(exc).__name__}).") from None


@dataclass
class ModalStage:
    app: modal.App
    function: modal.Function | None = None
    worker: modal.Cls | None = None
    artifacts: modal.Volume | None = None
    captures: modal.Volume | None = None


def artifact_volume(settings: "ModalSettings", *, create: bool = False) -> modal.Volume:
    name = "wsp-artifacts-" + fingerprint(settings.volume)[:20]
    return modal.Volume.from_name(
        name,
        environment_name=settings.environment,
        create_if_missing=create,
        version=2,
    )


def capture_volume(settings: "ModalSettings", *, create: bool = False) -> modal.Volume:
    return modal.Volume.from_name(
        "wsp-exp8-captures-" + fingerprint(settings.volume)[:20],
        environment_name=settings.environment,
        create_if_missing=create,
        version=2,
    )


def build_stage(
    settings: "ModalSettings",
    stage: Stage,
    *,
    artifact_mode: ArtifactMode | None = None,
) -> ModalStage:
    """Construct SDK handles offline; the caller owns the explicit app-run lifecycle."""
    if artifact_mode is not None and stage != "inspection":
        raise ValueError("Practice artifact modes only apply to inspection.")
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
    group = "cache" if stage in {"cache", "publish", "research_publish"} else "gpu"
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

    artifacts = (
        artifact_volume(settings, create=True)
        if (
            artifact_mode in {"capture", "candidate", "exp8_candidate"}
            or stage in {"publish", "research_publish"}
        )
        else None
    )
    captures = (
        capture_volume(settings, create=True)
        if (artifact_mode in {"exp8_capture", "exp8_candidate"})
        else None
    )
    mounts = {CACHE_PATH: volume.with_mount_options(read_only=True)}
    if artifacts is not None:
        mounts[ARTIFACT_MOUNT] = (
            artifacts.with_mount_options(read_only=True)
            if artifact_mode in {"candidate", "exp8_candidate"}
            else artifacts
        )
    if captures is not None:
        mounts[CAPTURE_MOUNT] = captures
    if stage == "research_publish":

        @app.function(
            image=image,
            name="publish_research_candidate",
            serialized=True,
            volumes=mounts,
            cpu=(CACHE_CORES, CACHE_CORES),
            memory=(CACHE_MIB, CACHE_MIB),
            max_containers=1,
            timeout=settings.download_timeout_seconds,
            scaledown_window=settings.idle_seconds,
            retries=0,
            block_network=True,
        )
        def research_publish(run_id: str, slot: str, original: dict, round_number: int) -> dict:
            from wsp.compute.research_edits import (
                MAX_EDIT_PLAN_BYTES,
                ResearchEditPlan,
                publish_research_edits,
                verify_research_edits,
            )

            try:
                root = Path(ARTIFACT_MOUNT)
                artifacts.reload()
                parent = Checkpoint.model_validate(original)
                if (parent.model_id, parent.revision) != (ZEPHYR, ZEPHYR_REVISION):
                    raise ValueError("Research publication requires the pinned Zephyr lineage.")
                request = SnapshotRequest(model_id=parent.model_id, revision=parent.revision)
                parent_path = snapshot_path(Path(CACHE_PATH), request)
                plan_path = root / edit_request_path(run_id, slot)
                if plan_path.stat().st_size > MAX_EDIT_PLAN_BYTES or sha256_file(plan_path) != slot:
                    raise ValueError("The private draft does not match the approved content hash.")
                plan = ResearchEditPlan.model_validate_json(plan_path.read_bytes())
                dest = root / candidate_path(run_id, slot)
                dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                if dest.exists():
                    receipt = verify_research_edits(parent_path, dest, parent)
                    if receipt.plan != plan:
                        raise ValueError("The saved candidate used a different draft.")
                else:
                    receipt = publish_research_edits(
                        parent_path,
                        dest,
                        parent,
                        plan,
                        round_number=round_number,
                    )
                artifacts.commit()
                return receipt.derived_checkpoint.model_dump(mode="json")
            except WspError:
                return {"rejected": True}
            except Exception as exc:
                raise RuntimeError(f"Research checkpoint failed ({type(exc).__name__}).") from None

        return ModalStage(app=app, function=research_publish, artifacts=artifacts)
    if stage == "publish":

        @app.function(
            image=image,
            name="publish_candidate",
            serialized=True,
            volumes=mounts,
            cpu=(CACHE_CORES, CACHE_CORES),
            memory=(CACHE_MIB, CACHE_MIB),
            max_containers=1,
            scaledown_window=settings.idle_seconds,
            timeout=settings.download_timeout_seconds,
            retries=0,
        )
        def publish(run_id: str, original: dict, edit: dict) -> dict:
            from wsp.agent.pilot import EditProposal
            from wsp.compute.intervention import publish_intervention

            try:
                parent = Checkpoint.model_validate(original)
                if (parent.model_id, parent.revision) != (ZEPHYR, ZEPHYR_REVISION):
                    raise ValueError("The intervention requires the original Zephyr checkpoint.")
                request = SnapshotRequest(model_id=parent.model_id, revision=parent.revision)
                dest = Path(ARTIFACT_MOUNT) / candidate_path(run_id)
                dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                receipt = publish_intervention(
                    snapshot_path(Path(CACHE_PATH), request),
                    dest,
                    parent,
                    EditProposal.model_validate(edit),
                )
                artifacts.commit()
                return receipt.model_dump(mode="json")
            except Exception as exc:
                raise RuntimeError(f"Publishing candidate failed ({type(exc).__name__}).") from None

        return ModalStage(app=app, function=publish, artifacts=artifacts)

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
        volumes=mounts,
        min_containers=0,
        max_containers=1,
        scaledown_window=settings.idle_seconds,
        timeout=settings.batch_timeout_seconds,
        startup_timeout=settings.startup_timeout_seconds,
        retries=0,
    )(implementation)
    return ModalStage(app=app, worker=worker, artifacts=artifacts, captures=captures)
