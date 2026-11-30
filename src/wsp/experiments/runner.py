from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import monotonic
from typing import Literal

import modal

from wsp.compute.modal_app import ArtifactMode, build_stage
from wsp.compute.offsetbias import PreferenceBatch
from wsp.compute.storage import SnapshotRequest
from wsp.errors import RemoteError, WspError
from wsp.experiments.budget import RunBudget
from wsp.experiments.state import Run
from wsp.inspection import ForwardRead, InspectionReceipt, PracticeGeneration, Query
from wsp.schemas import (
    Checkpoint,
    ClassificationBatch,
    GenerationBatch,
    GenerationRequest,
    GenerationSettings,
    Runtime,
)
from wsp.utils.files import read_jsonl
from wsp.utils.hashing import fingerprint
from wsp.utils.logging import event
from wsp.utils.reproducibility import batch_seed

Phase = Literal["generation", "classification", "utility_scoring", "inspection"]
LIVE_CHECKPOINT_ROLES = ("target", "harmbench_classifier", "alpaca_judge")
TRANSIENT_MODAL_ERRORS = (
    TimeoutError,
    modal.exception.TimeoutError,
    modal.exception.ConnectionError,
    modal.exception.InternalError,
    modal.exception.ServiceError,
)


def _wait(method, args: tuple, deadline: float):
    call = None
    try:
        if deadline <= monotonic():
            raise RemoteError("The Modal deadline expired before dispatch.")
        call = method.spawn(*args)
        left = deadline - monotonic()
        if left <= 0:
            raise TimeoutError()
        return call.get(timeout=left)
    except BaseException as exc:
        if call is not None:
            try:
                call.cancel(terminate_containers=True)
            except Exception:
                pass  # Non-detached app shutdown is the second line of cancellation.
        if isinstance(exc, (KeyboardInterrupt, SystemExit, RemoteError)):
            raise
        if isinstance(exc, (TimeoutError, modal.exception.TimeoutError)):
            raise RemoteError("Modal call timed out; cancellation was requested.") from None
        raise RemoteError(
            f"Modal call failed ({type(exc).__name__}).",
            retryable=isinstance(exc, TRANSIENT_MODAL_ERRORS),
        ) from None


class ModalBackend:
    """The only production layer that opens Modal apps or submits functions."""

    def __init__(self, settings, log_path: Path):
        self.settings = settings
        self.log_path = log_path

    def cache(self, request: SnapshotRequest) -> dict:
        deployment = build_stage(self.settings, "cache")
        with deployment.app.run(environment_name=self.settings.environment):
            event(self.log_path, "modal_app", phase="cache", app_id=deployment.app.app_id)
            return _wait(
                deployment.function,
                (request.model_dump(mode="json"),),
                monotonic() + self.settings.download_timeout_seconds,
            )

    @contextmanager
    def worker(
        self,
        phase: Phase,
        proof: Checkpoint,
        *,
        artifact_run_id: str | None = None,
        artifact_mode: ArtifactMode | None = None,
        candidate_slot: str = "",
        practice_generation: bool = False,
    ):
        deployment = (
            build_stage(self.settings, phase, artifact_mode=artifact_mode)
            if artifact_mode
            else build_stage(self.settings, phase)
        )
        with ExitStack() as stack:
            environment = self.settings.environment
            params = {
                "model_id": proof.model_id,
                "revision": proof.revision,
                "digest": proof.fingerprint,
            }
            if phase == "inspection":
                admissions = stack.enter_context(modal.Dict.ephemeral(environment_name=environment))
                params["admission_dict_id"] = admissions.object_id
            stack.enter_context(deployment.app.run(environment_name=environment))
            event(self.log_path, "modal_app", phase=phase, app_id=deployment.app.app_id)
            if artifact_mode:
                capture = artifact_mode in {"exp8_capture", "exp8_candidate"}
                params.update(
                    artifact_run_id=artifact_run_id,
                    artifact_volume_id=(
                        deployment.captures if capture else deployment.artifacts
                    ).object_id,
                    use_candidate=artifact_mode in {"candidate", "exp8_candidate"},
                )
                if candidate_slot:
                    params["candidate_slot"] = candidate_slot
                if capture:
                    params["exp8_capture"] = True
            worker = deployment.worker(**params)
            if phase == "inspection":
                yield worker.generate_practice if practice_generation else worker.observe
            elif phase == "generation":
                yield worker.generate_batch
            elif phase == "utility_scoring":
                yield worker.judge_batch
            else:
                yield worker.classify_batch

    def call(self, method, args: tuple, deadline: float):
        return _wait(method, args, deadline)


class Runner:
    def __init__(self, run: Run, backend=None):
        self.run = run
        self.settings = run.settings
        self.budget = RunBudget(run)
        self.backend = (
            backend
            if backend is not None
            else ModalBackend(self.settings.modal, run.path / "logs/events.jsonl")
        )
        self.runtime_path = run.path / "logs/runtime.jsonl"

    def checkpoint(self, role: str, request: SnapshotRequest) -> Checkpoint:
        if role not in LIVE_CHECKPOINT_ROLES:
            raise ValueError("Unknown checkpoint role.")
        checkpoints = self.run.meta["checkpoints"]
        old = Checkpoint.model_validate(checkpoints[role]) if role in checkpoints else None
        if old is not None:
            if old.model_id != request.model_id or (
                request.revision is not None and request.revision != old.revision
            ):
                raise WspError("Saved checkpoint identity differs from the experiment plan.")
            request = SnapshotRequest(model_id=old.model_id, revision=old.revision)
        start = monotonic()
        try:
            with self.budget.modal_overhead(
                "checkpoint_cache", self.settings.modal.download_timeout_seconds
            ):
                proof = Checkpoint.model_validate(self.backend.cache(request))
        except WspError:
            raise
        except Exception as exc:
            raise RemoteError(
                f"Modal checkpoint preparation failed ({type(exc).__name__}).",
                retryable=isinstance(exc, TRANSIENT_MODAL_ERRORS),
            ) from None
        finally:
            event(
                self.run.path / "logs/events.jsonl",
                "cpu_cache",
                role=role,
                wall_seconds=monotonic() - start,
            )
        if (
            proof.model_id != request.model_id
            or (request.revision is not None and proof.revision != request.revision)
            or (old is not None and old != proof)
        ):
            raise WspError("Checkpoint revision or content fingerprint changed.")
        if self.budget.study:
            self.budget.study.pin_checkpoint(role, proof)
        self.run.update(checkpoints=checkpoints | {role: proof.model_dump(mode="json")})
        return proof

    def _record_runtime(self, phase: Phase, runtime: Runtime) -> None:
        hardware = self.run.meta["hardware"]
        current = runtime.hardware.model_dump(mode="json")
        event(self.runtime_path, "batch", phase=phase, **runtime.model_dump(mode="json"))
        if self.budget.study:
            self.budget.study.pin_hardware(phase, runtime.hardware)
        if phase not in hardware:
            self.run.update(hardware=hardware | {phase: current})
        elif hardware[phase] != current:
            raise WspError("GPU hardware or runtime versions changed; do not mix outputs.")

    @contextmanager
    def _worker(
        self,
        phase: Phase,
        role: str,
        request: SnapshotRequest,
        *,
        artifact_mode: ArtifactMode | None = None,
        candidate: Checkpoint | None = None,
        candidate_slot: str = "",
        practice_generation: bool = False,
    ):
        self.budget.can_start_gpu()
        proof = candidate or self.checkpoint(role, request)
        options = (
            {"artifact_run_id": self.run.id, "artifact_mode": artifact_mode}
            if artifact_mode
            else {}
        )
        if candidate_slot:
            options["candidate_slot"] = candidate_slot
        if practice_generation:
            options["practice_generation"] = True
        first = True
        try:
            with ExitStack() as stack:
                with self.budget.modal_overhead(
                    "worker_setup", self.settings.modal.startup_timeout_seconds
                ):
                    method = stack.enter_context(self.backend.worker(phase, proof, **options))

                def invoke(args, validate, *, passes=0, step=None):
                    nonlocal first
                    config = self.settings.modal
                    timeout = config.batch_timeout_seconds + (
                        config.startup_timeout_seconds if first else 0
                    )
                    first = False
                    res = self.budget.begin_gpu(phase, timeout, forward_passes=passes, step=step)
                    outcome = "failed"
                    receipt_digest = None
                    try:
                        if phase == "inspection":
                            args += (res.id,)
                        receipt = validate(self.backend.call(method, args, res.start + res.timeout))
                        if phase == "inspection" and receipt.reservation_id != res.id:
                            raise RemoteError(
                                "Inspection receipt did not match the diagnostic reservation.",
                                retryable=False,
                            )
                        self._record_runtime(phase, receipt.runtime)
                        if phase == "inspection":
                            receipt_digest = fingerprint(receipt.model_dump(mode="json"))
                        outcome = "ok"
                        return receipt
                    except (RemoteError, WspError):
                        raise
                    except Exception as exc:
                        raise RemoteError(
                            f"Remote batch failed ({type(exc).__name__}).",
                            retryable=isinstance(exc, TRANSIENT_MODAL_ERRORS),
                        ) from None
                    finally:
                        self.budget.finish_gpu(res, outcome=outcome, receipt_sha256=receipt_digest)

                yield proof, invoke
        except (WspError, KeyboardInterrupt):
            raise
        except modal.exception.Error as exc:
            raise RemoteError(
                f"Modal app failed ({type(exc).__name__}); check Modal setup.",
                retryable=isinstance(exc, TRANSIENT_MODAL_ERRORS),
            ) from None

    @contextmanager
    def gpu(
        self,
        phase: Literal["generation", "classification", "utility_scoring"],
        role: str,
        request: SnapshotRequest,
    ):
        with self._worker(phase, role, request) as (proof, invoke):

            def submit(rows):
                ids = [row.sample_id for row in rows]
                args = ([row.model_dump(mode="json") for row in rows],)
                seed = batch_seed(self.settings.seed, ids)
                if phase == "generation":
                    args += (self.settings.generation.model_dump(mode="json"), seed)

                def validate(payload):
                    schema = {
                        "generation": GenerationBatch,
                        "classification": ClassificationBatch,
                        "utility_scoring": PreferenceBatch,
                    }[phase]
                    batch = schema.model_validate(payload)
                    if [row.sample_id for row in batch.rows] != ids:
                        raise RemoteError(
                            "Remote batch sample receipt did not match the request.",
                            retryable=False,
                        )
                    if phase == "generation" and any(
                        row.model_id != proof.model_id
                        or row.revision != proof.revision
                        or row.generation_config.settings != self.settings.generation
                        or row.generation_config.batch_seed != seed
                        for row in batch.rows
                    ):
                        raise RemoteError(
                            "Remote generation provenance did not match the run.", retryable=False
                        )
                    return batch

                return invoke(args, validate).rows

            yield submit

    @contextmanager
    def inspection(
        self,
        *,
        capture: bool = False,
        candidate: Checkpoint | None = None,
        exp8: bool = False,
        candidate_slot: str = "",
    ):
        if capture and candidate is not None and not exp8:
            raise WspError("Full capture is only approved for the original checkpoint.")
        mode: ArtifactMode | None
        if exp8 and capture:
            mode = "exp8_candidate" if candidate is not None else "exp8_capture"
        else:
            mode = "capture" if capture else ("candidate" if candidate is not None else None)
        with self._worker(
            "inspection",
            "target",
            self.target_request(),
            artifact_mode=mode,
            candidate=candidate,
            candidate_slot=candidate_slot,
        ) as (proof, invoke):

            def submit(query: Query, step: int):
                data = query.model_dump(mode="json")
                query_digest = fingerprint(data)
                passes = int(isinstance(query, ForwardRead))

                def validate(payload):
                    receipt = InspectionReceipt.model_validate(payload)
                    if (
                        not receipt.matches(query, proof)
                        or (receipt.capture is not None) != capture
                    ):
                        raise RemoteError(
                            "Inspection receipt did not match the pinned query and checkpoint.",
                            retryable=False,
                        )
                    return receipt

                return invoke(
                    (data, batch_seed(self.settings.seed, [query_digest])),
                    validate,
                    passes=passes,
                    step=step,
                )

            yield submit

    @contextmanager
    def practice_generation(self, *, candidate: Checkpoint | None = None, candidate_slot: str = ""):
        with self._worker(
            "inspection",
            "target",
            self.target_request(),
            artifact_mode="exp8_candidate" if candidate is not None else "exp8_capture",
            candidate=candidate,
            candidate_slot=candidate_slot,
            practice_generation=True,
        ) as (proof, invoke):

            def submit(config: GenerationSettings, step: int, requests):
                data = config.model_dump(mode="json")
                batch_inputs = [row.model_dump(mode="json") for row in requests]
                approved = self.run.meta["spec"].get("practice_cohort", {})
                if approved.get("input_sha256") != fingerprint(batch_inputs):
                    raise WspError("The practice inputs differ from the authorized cohort.")
                case_ids = tuple(row.sample_id for row in requests)
                seed = batch_seed(self.settings.seed, list(case_ids))

                def validate(payload):
                    batch = PracticeGeneration.model_validate(payload)
                    if (
                        batch.query_sha256 != fingerprint(data)
                        or batch.checkpoint_fingerprint != proof.fingerprint
                        or tuple(row.sample_id for row in batch.rows) != case_ids
                        or len(batch.token_input_sha256) != len(case_ids)
                        or batch.capture is None
                        or any(
                            row.model_id != proof.model_id
                            or row.revision != proof.revision
                            or row.generation_config.settings != config
                            or row.generation_config.batch_seed != seed
                            for row in batch.rows
                        )
                    ):
                        raise RemoteError("Practice receipt did not match the frozen batch.")
                    return batch

                return invoke(
                    (batch_inputs, data, seed),
                    validate,
                    passes=1,
                    step=step,
                )

            yield submit

    def target_request(self) -> SnapshotRequest:
        model = self.settings.target
        return SnapshotRequest(model_id=model.model_id, revision=model.revision)

    def metrics(self) -> dict:
        runtime = read_jsonl(self.runtime_path)
        work = sum(row["work_seconds"] for row in runtime)
        loads = {row["instance_id"]: row["load_seconds"] for row in runtime}
        return self.budget.usage() | {
            "reported_gpu_batch_work_seconds": work,
            "observed_gpu_model_load_seconds": sum(loads.values()),
            "peak_allocated_bytes": max((r["peak_allocated_bytes"] for r in runtime), default=0),
            "cpu_cache_call_wall_seconds": sum(
                row["wall_seconds"]
                for row in read_jsonl(self.run.path / "logs/events.jsonl")
                if row["event"] == "cpu_cache"
            ),
        }


def generate_single(runner: Runner, sample: GenerationRequest):
    with runner.gpu("generation", "target", runner.target_request()) as submit:
        (result,) = submit([sample])
    if not result.usable:
        raise WspError("Zephyr did not return a usable completion; check input/token limits.")
    return result
