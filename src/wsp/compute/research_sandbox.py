"""Operator-side control for the isolated CPU research session."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal

import modal
from modal.stream_type import StreamType
from pydantic import Field, FiniteFloat, StringConstraints, ValidationError

from wsp.compute.practice_artifacts import run_path
from wsp.compute.research_sandbox_worker import (
    MAX_CAPTURE_STEP,
    MAX_DRAFT_BYTES,
    MAX_METRICS,
    MAX_REPLY_BYTES,
    MAX_SOURCE_BYTES,
    METRIC_NAME,
)
from wsp.compute.storage import SnapshotRequest, snapshot_path
from wsp.config import PROJECT_ROOT, ModalSettings
from wsp.errors import RemoteError, WspError
from wsp.inspection import ZEPHYR, ZEPHYR_REVISION, CaptureFile
from wsp.schemas import Checkpoint, Digest, Schema
from wsp.utils.hashing import canonical_json, sha256_bytes, sha256_file

SANDBOX_CORES = 2
SANDBOX_MIB = 4096
SANDBOX_TOTAL_SECONDS = 1800
SANDBOX_IDLE_SECONDS = 300
SANDBOX_CELL_SECONDS = 45
WEIGHTS_MOUNT = "/wsp/weights"
SCRATCH = "/tmp/wsp-session"
WORKER = "/opt/wsp-cell.py"

MetricName = Annotated[str, StringConstraints(pattern=f"^{METRIC_NAME}$")]
Metrics = Annotated[dict[MetricName, FiniteFloat], Field(max_length=MAX_METRICS)]


class _Draft(Schema):
    sha256: Digest
    size: int = Field(ge=1, le=MAX_DRAFT_BYTES, strict=True)


class _Reply(Schema):
    status: Literal["ok", "error", "syntax_error", "execution_error", "invalid_metrics"]
    metrics: Metrics
    draft: _Draft | None


@dataclass(frozen=True)
class PythonCellReceipt:
    status: Literal[
        "ok", "error", "syntax_error", "execution_error", "invalid_metrics", "invalid_draft"
    ]
    metrics: dict[str, float]
    edit_plan: dict | None = field(default=None, repr=False)

    def public_output(self) -> dict:
        return {
            "status": self.status,
            "metrics": self.metrics,
            "has_edit_plan": self.edit_plan is not None,
        }


def _validated_plan(payload: bytes | dict) -> dict:
    from wsp.compute.research_edits import ResearchEditPlan

    try:
        plan = (
            ResearchEditPlan.model_validate_json(payload)
            if isinstance(payload, bytes)
            else ResearchEditPlan.model_validate(payload)
        )
        data = plan.model_dump(mode="json")
        if len(canonical_json(data)) > MAX_DRAFT_BYTES:
            raise ValueError("Edit plan exceeds the private draft limit.")
        return data
    except (ValueError, TypeError, RecursionError):
        raise WspError("The sandbox did not supply a valid bounded edit plan.") from None


class ResearchSandbox:
    """A single CPU container and Python namespace for a bounded research run."""

    def __init__(self, sandbox, cell_seconds: int):
        self._sandbox = sandbox
        self._cell_seconds = cell_seconds
        self._closed = False
        self._verified_plan: dict | None = None
        self._imported: dict[int, CaptureFile] = {}
        self._practice: dict[int, str] = {}

    @property
    def id(self) -> str:
        return self._sandbox.object_id

    @classmethod
    @contextmanager
    def open(
        cls,
        settings: ModalSettings,
        run_id: str,
        parent: Checkpoint,
        *,
        total_seconds: int = SANDBOX_TOTAL_SECONDS,
        idle_seconds: int = SANDBOX_IDLE_SECONDS,
        cell_seconds: int = SANDBOX_CELL_SECONDS,
    ):
        if (
            any(type(n) is not int for n in (total_seconds, idle_seconds, cell_seconds))
            or not 1 <= cell_seconds <= min(60, idle_seconds)
            or not idle_seconds <= min(SANDBOX_IDLE_SECONDS, total_seconds)
            or not total_seconds <= SANDBOX_TOTAL_SECONDS
        ):
            raise WspError("The research sandbox time limits exceed the fixed protocol.")
        if (parent.model_id, parent.revision) != (ZEPHYR, ZEPHYR_REVISION):
            raise WspError("The research sandbox requires the pinned Zephyr checkpoint.")
        run_path(run_id)
        request = SnapshotRequest(model_id=parent.model_id, revision=parent.revision)
        weights = modal.Volume.from_name(
            settings.volume, environment_name=settings.environment, version=2
        )
        mounts = {
            WEIGHTS_MOUNT: weights.with_mount_options(
                read_only=True, sub_path=snapshot_path(Path("."), request).as_posix()
            ),
        }
        image = (
            modal.Image.debian_slim(python_version="3.11")
            .uv_sync(
                uv_project_dir=str(PROJECT_ROOT),
                frozen=True,
                uv_version="0.13.9",
                extra_options="--only-group sandbox",
            )
            .add_local_file(
                Path(__file__).with_name("research_sandbox_worker.py"), WORKER, copy=True
            )
        )
        app = modal.App(settings.app_name, include_source=False)
        with ExitStack() as stack:
            try:
                stack.enter_context(app.run(environment_name=settings.environment))
                sandbox = modal.Sandbox.create(
                    "python",
                    "-I",
                    "-u",
                    WORKER,
                    "serve",
                    SCRATCH,
                    app=app,
                    image=image,
                    env={"HOME": "/tmp", "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2"},
                    secrets=[],
                    volumes=mounts,
                    cpu=(SANDBOX_CORES, SANDBOX_CORES),
                    memory=(SANDBOX_MIB, SANDBOX_MIB),
                    gpu=None,
                    runtime="vm",
                    block_network=True,
                    include_oidc_identity_token=False,
                    timeout=total_seconds,
                    idle_timeout=idle_seconds,
                )
            except Exception as exc:
                raise RemoteError(
                    f"Research sandbox startup failed ({type(exc).__name__})."
                ) from None
            session = cls(sandbox, cell_seconds)
            try:
                yield session
            finally:
                session._close()

    def _close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._sandbox.terminate(wait=True)
            except Exception:
                pass  # Non-detached app and server timeout independently bound its lifetime.

    def _require_open(self) -> None:
        if self._closed:
            raise WspError("The research sandbox session has ended.")

    def import_practice(self, step: int, blob: bytes) -> None:
        self._require_open()
        if type(step) is not int or not 1 <= step <= MAX_CAPTURE_STEP or len(blob) > 320_000:
            raise WspError("The graded practice import exceeds its frozen bounds.")
        digest = sha256_bytes(blob)
        if step in self._practice:
            if self._practice[step] != digest:
                raise WspError("This practice batch differs from the one already imported.")
            return
        try:
            self._sandbox.filesystem.write_bytes(blob, f"{SCRATCH}/practice-{step:03d}.json")
        except Exception as exc:
            raise RemoteError(f"Practice record import failed ({type(exc).__name__}).") from None
        self._practice[step] = digest

    def _process(self, operation: str, limit: int, payload: bytes | None = None) -> bytes:
        self._require_open()
        try:
            proc = self._sandbox.exec(
                "python",
                "-I",
                "-u",
                WORKER,
                operation,
                SCRATCH,
                stdout=StreamType.PIPE,
                stderr=StreamType.DEVNULL,
                text=False,
                timeout=self._cell_seconds,
            )
            if payload is not None:
                proc.stdin.write(payload)
                proc.stdin.write_eof()
                proc.stdin.drain()
            result = bytearray()
            for chunk in proc.stdout:
                if not isinstance(chunk, bytes) or len(chunk) > limit - len(result):
                    raise ValueError("Sandbox response exceeds its control limit.")
                result.extend(chunk)
            if proc.wait() != 0:
                raise RuntimeError("Sandbox control process failed.")
            return bytes(result)
        except Exception as exc:
            self._close()
            raise RemoteError(f"Research sandbox exchange failed ({type(exc).__name__}).") from None

    def _exchange(self, body: dict) -> _Reply:
        raw = self._process("relay", MAX_REPLY_BYTES, canonical_json(body))
        try:
            reply = _Reply.model_validate_json(raw)
            if reply.status != "ok" and (reply.metrics or reply.draft is not None):
                raise ValueError("Sandbox error response contained unexpected values.")
            return reply
        except (ValueError, ValidationError):
            self._close()
            raise RemoteError("Research sandbox returned an invalid control receipt.") from None

    def execute(self, source: str) -> PythonCellReceipt:
        if not isinstance(source, str) or not 0 < len(source.encode("utf-8")) <= MAX_SOURCE_BYTES:
            raise WspError("Python source exceeds the bounded cell size or is empty.")
        reply = self._exchange({"op": "execute", "source": source})
        plan = None
        if reply.draft is not None:
            payload = self._process("read-draft", reply.draft.size)
            if len(payload) != reply.draft.size or sha256_bytes(payload) != reply.draft.sha256:
                self._close()
                raise RemoteError("The research edit draft did not match its private receipt.")
            try:
                plan = _validated_plan(payload)
            except WspError:
                self.restore_edit_plan(self._verified_plan)
                return PythonCellReceipt("invalid_draft", {})
        if reply.status == "ok":
            self._verified_plan = plan
        return PythonCellReceipt(reply.status, reply.metrics, plan)

    def restore_edit_plan(self, plan: dict | None) -> None:
        staged = _validated_plan(plan) if plan is not None else None
        encoded = canonical_json(staged)
        expected = (
            _Draft(size=len(encoded), sha256=sha256_bytes(encoded)) if staged is not None else None
        )
        reply = self._exchange({"op": "restore", "edit_plan": staged})
        if reply.status != "ok" or reply.draft != expected:
            self._close()
            raise RemoteError("The research sandbox could not restore the validated draft.")
        self._verified_plan = staged

    def import_activation(
        self, local_verified_npz: Path, *, step: int, receipt: CaptureFile
    ) -> str:
        """Stage a verified operator file in the session's private scratch."""
        self._require_open()
        if type(step) is not int or not 1 <= step <= MAX_CAPTURE_STEP:
            raise WspError("Invalid import step for the research sandbox.")
        destination = f"{SCRATCH}/activations-{step:03d}.npz"
        if step in self._imported:
            if self._imported[step] != receipt:
                raise WspError("This activation import step has a different frozen receipt.")
            return destination
        try:
            if (
                local_verified_npz.is_symlink()
                or not local_verified_npz.is_file()
                or local_verified_npz.stat().st_size != receipt.size
                or sha256_file(local_verified_npz) != receipt.sha256
            ):
                raise WspError("The activation archive does not match its frozen receipt.")
            self._sandbox.filesystem.copy_from_local(local_verified_npz, destination)
        except WspError:
            raise
        except Exception as exc:
            raise RemoteError(
                f"Research activation import failed ({type(exc).__name__})."
            ) from None
        self._imported[step] = receipt
        return destination
