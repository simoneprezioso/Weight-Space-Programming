import json
import re
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import yaml
from filelock import FileLock, Timeout

from wsp.config import PROJECT_ROOT, Budgets, Settings, read_yaml
from wsp.errors import WspError
from wsp.utils.files import atomic_write, private_directory, read_json, write_json
from wsp.utils.hashing import fingerprint, sha256_file, source_fingerprint
from wsp.utils.logging import event
from wsp.utils.reproducibility import local_provenance, utc_now

RUN_ID = re.compile(r"\d{8}T\d{6}Z-[0-9a-f]{12}")
SUBDIRS = ("generations", "evaluations", "agent", "logs")
ARTIFACT_VERSION = 1


def _spec_fingerprint(spec: dict, study_id: str | None) -> str:
    return fingerprint({"spec": spec, "study_id": study_id} if study_id else spec)


class Run:
    def __init__(self, path: Path):
        self.path = path
        self.id = path.name

    @classmethod
    def create(
        cls, workspace: Path, settings: Settings, spec: dict, *, study_id: str | None = None
    ):
        root = workspace / "experiments"
        root.mkdir(exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        path = root / f"{stamp}-{uuid4().hex[:12]}"
        private_directory(path)
        run = cls(path)
        for name in SUBDIRS:
            private_directory(path / name)
        config = settings.model_dump(mode="json")
        atomic_write(path / "config.yaml", yaml.safe_dump(config, sort_keys=True).encode("utf-8"))
        write_json(
            path / "metadata.json",
            {
                "schema_version": ARTIFACT_VERSION,
                "run_id": run.id,
                "created_at": utc_now(),
                "status": "created",
                "study_id": study_id,
                "spec": spec,
                "spec_sha256": _spec_fingerprint(spec, study_id),
                "config_sha256": fingerprint(config),
                "source_sha256": source_fingerprint(PROJECT_ROOT),
                "local": local_provenance(),
                "limits": settings.budgets.model_dump(mode="json"),
                "checkpoints": {},
                "hardware": {},
            },
        )
        run.record_metrics({})
        run.write_summary("Created; no benchmark results yet.")
        return run

    @classmethod
    def open(cls, workspace: Path, run_id: str):
        if RUN_ID.fullmatch(run_id) is None:
            raise WspError("Invalid experiment run ID.")
        path = workspace / "experiments" / run_id
        if not path.is_dir() or path.is_symlink():
            raise WspError("Experiment run was not found.")
        return cls(path)

    @property
    def meta(self) -> dict:
        m = read_json(self.path / "metadata.json")
        if (
            m["run_id"] != self.id
            or m["schema_version"] != ARTIFACT_VERSION
            or _spec_fingerprint(m["spec"], m.get("study_id")) != m["spec_sha256"]
        ):
            raise WspError("Experiment metadata failed its identity check.")
        return m

    @property
    def settings(self) -> Settings:
        config = read_yaml(self.path / "config.yaml")
        if self.meta["config_sha256"] != fingerprint(config):
            raise WspError("Frozen run config was changed.")
        return Settings.model_validate(config)

    def update(self, **changes) -> None:
        m = self.meta
        if m["status"] == "completed":
            raise WspError("Completed experiments are immutable.")
        write_json(self.path / "metadata.json", m | changes)

    @contextmanager
    def active(self):
        try:
            lock = FileLock(self.path / ".run.lock", timeout=0)
            with lock:
                meta = self.meta
                if meta["status"] == "completed":
                    raise WspError("Completed experiments cannot be resumed.")
                if meta["source_sha256"] != source_fingerprint(PROJECT_ROOT):
                    raise WspError(
                        "The experiment code/lockfile changed; use the original checkout."
                    )
                # Also fail before work if a frozen configuration was changed.
                _ = self.settings
                self.update(
                    status="running",
                    started_at=meta.get("started_at") or utc_now(),
                    updated_at=utc_now(),
                )
                event(self.path / "logs/events.jsonl", "local_session", local=local_provenance())
                try:
                    yield self
                except BaseException as exc:
                    self.update(
                        status="paused", updated_at=utc_now(), pause_reason=type(exc).__name__
                    )
                    event(self.path / "logs/events.jsonl", "paused", reason=type(exc).__name__)
                    self.write_summary("Paused. Inspect aggregate metrics and resume explicitly.")
                    raise
        except Timeout:
            raise WspError("Another process is writing this run.") from None

    def set_limits(self, gpu: int | None = None, calls: int | None = None) -> None:
        limits = self.meta["limits"]
        new = limits | {
            k: v
            for k, v in {"max_gpu_seconds": gpu, "max_openai_calls": calls}.items()
            if v is not None
        }
        if limits != new:
            checked = Budgets.model_validate(new).model_dump(mode="json")
            self.update(limits=checked)
            event(self.path / "logs/events.jsonl", "limits_updated", limits=checked)

    def record_metrics(self, metrics: dict) -> None:
        if self.meta["status"] == "completed":
            raise WspError("Completed experiments are immutable.")
        write_json(self.path / "metrics.json", metrics)

    def write_summary(self, note: str) -> None:
        m = self.meta
        if m["status"] == "completed":
            raise WspError("Completed experiments are immutable.")
        metrics = read_json(self.path / "metrics.json")
        block = json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=False)
        text = f"# Run {self.id}\n\n{note}\n\nKind: `{m['spec']['kind']}`\n\n"
        text += f"```json\n{block}\n```\n"
        atomic_write(self.path / "summary.md", text.encode("utf-8"))

    def finish(self, note: str) -> None:
        if self.meta["status"] != "running":
            raise WspError("Only an active run may be finalized.")
        self.write_summary(note)
        now = utc_now()
        artifacts = [self.path / name for name in ("config.yaml", "metrics.json", "summary.md")]
        artifacts.extend(p for sub in SUBDIRS for p in (self.path / sub).rglob("*") if p.is_file())
        self.update(
            status="completed",
            finished_at=now,
            updated_at=now,
            pause_reason=None,
            artifact_sha256={
                p.relative_to(self.path).as_posix(): sha256_file(p) for p in artifacts
            },
        )

    def verify_artifact(self, relative: str) -> Path:
        path = self.path / relative
        expected = self.meta.get("artifact_sha256", {}).get(relative)
        if not expected or not path.is_file() or path.is_symlink() or sha256_file(path) != expected:
            raise WspError(f"Completed artifact is missing or was modified: {Path(relative).name}.")
        return path


def latest(path: Path) -> dict[str, dict]:
    from wsp.utils.files import read_jsonl

    return {r["sample_id"]: r for r in read_jsonl(path)}
