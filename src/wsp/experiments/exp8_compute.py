"""Trusted Modal, checkpoint and artifact operations for the iterative controller."""

from pathlib import Path
from time import monotonic

from wsp.compute.modal_app import artifact_volume, build_stage, capture_volume
from wsp.compute.practice_artifacts import activation_path, candidate_path, edit_request_path
from wsp.compute.research_edits import (
    MAX_EDIT_PLAN_BYTES,
    MAX_EDIT_RECEIPT_BYTES,
    RESEARCH_EDIT_MANIFEST,
    ResearchEditPlan,
    ResearchEditReceipt,
)
from wsp.compute.verified_export import export_verified_checkpoint, receive_verified_file
from wsp.errors import RemoteError, WspError
from wsp.experiments.inspect import receipt_path
from wsp.experiments.research_protocol import PRACTICE_PREFIX_PROBES, PracticeMode
from wsp.experiments.runner import Runner, _wait
from wsp.experiments.state import Run
from wsp.inspection import ForwardRead, InspectionReceipt, PracticeGeneration
from wsp.schemas import Checkpoint, GenerationSettings
from wsp.utils.files import atomic_write, read_json, read_jsonl, write_json
from wsp.utils.hashing import canonical_json, fingerprint, sha256_bytes
from wsp.utils.logging import event

TEACHER_QUERY = ForwardRead(
    kind="forward",
    probes=PRACTICE_PREFIX_PROBES,
    positions=(-1,),
    layers=(16, 24),
    top_k=4,
    score_continuations=True,
)
MAX_CANDIDATES = 10
FINAL_CANDIDATE = "evaluations/candidate"


class RejectedDraft(WspError):
    """The trusted publisher rejected a draft before a usable checkpoint existed."""


class LostResearchReceipt(WspError):
    """A reservation was spent without enough evidence for a valid result."""


def practice_forward(
    run: Run,
    runner: Runner,
    mode: PracticeMode,
    step: int,
    proof: Checkpoint,
    generation: GenerationSettings,
    *,
    slot: str = "",
    requests=(),
) -> InspectionReceipt | PracticeGeneration:
    path = run.path / receipt_path(step)
    schema = InspectionReceipt if mode == "teacher_forced" else PracticeGeneration
    budget = runner.budget
    if not path.exists():
        if step in budget.spent_forward_steps():
            raise LostResearchReceipt(
                "The practice forward was already charged and its receipt is missing."
            )
        candidate = proof if slot else None
        if mode == "teacher_forced":
            with runner.inspection(
                capture=True,
                candidate=candidate,
                exp8=True,
                candidate_slot=slot,
            ) as submit:
                receipt = submit(TEACHER_QUERY, step)
                write_json(path, receipt.model_dump(mode="json"))
        else:
            with runner.practice_generation(candidate=candidate, candidate_slot=slot) as submit:
                receipt = submit(generation, step, requests)
                write_json(path, receipt.model_dump(mode="json"))
    receipt = schema.model_validate(read_json(path))
    if isinstance(receipt, InspectionReceipt):
        valid = receipt.matches(TEACHER_QUERY, proof) and receipt.capture is not None
    else:
        valid = (
            receipt.checkpoint_fingerprint == proof.fingerprint
            and receipt.query_sha256 == fingerprint(generation.model_dump(mode="json"))
        )
    if not valid:
        raise WspError("A saved practice receipt does not match the frozen operation.")
    records = read_jsonl(budget.gpu_path)
    starts = [r for r in records if r["event"] == "start" and r.get("step") == step]
    digest = fingerprint(receipt.model_dump(mode="json"))
    if (
        len(starts) != 1
        or starts[0].get("operation") != receipt.reservation_id
        or starts[0].get("forward_passes") != 1
        or not starts[0].get("study_charge")
        or starts[0]["study_charge"] != budget.study.metered_diagnostic_charge(run.id, step)
        or not any(
            r["event"] == "end"
            and r["operation"] == receipt.reservation_id
            and r.get("outcome") == "ok"
            and r.get("receipt_sha256") == digest
            for r in records
        )
    ):
        raise WspError("The practice result does not match its completed budget reservation.")
    return receipt


def private_capture(run: Run, step: int, receipt: InspectionReceipt | PracticeGeneration) -> Path:
    capture = receipt.capture
    if capture is None or receipt.reservation_id is None:
        raise WspError("The practice archive has no durable remote receipt.")
    path = run.path / f"evaluations/full-{step:03}.npz"
    remote = activation_path(run.id, receipt.reservation_id).as_posix()
    volume = capture_volume(run.settings.modal)
    try:
        return receive_verified_file(
            path, capture.size, capture.sha256, lambda: volume.read_file(remote)
        )
    except WspError:
        raise
    except Exception as exc:
        raise RemoteError(f"Private activation transfer failed ({type(exc).__name__}).") from None


def load_or_publish(
    run: Run,
    runner: Runner,
    parent: Checkpoint,
    plan: ResearchEditPlan,
) -> tuple[str, ResearchEditReceipt]:
    blob = canonical_json(plan.model_dump(mode="json"))
    if len(blob) > MAX_EDIT_PLAN_BYTES:
        raise WspError("The draft exceeds the private edit size limit.")
    slot = sha256_bytes(blob)
    draft = run.path / f"agent/draft-{slot}.json"
    sent = run.path / f"agent/publish-{slot}.json"
    rejected = run.path / f"agent/rejected-{slot}.json"
    local = run.path / f"evaluations/edit-{slot}.json"
    settings = run.settings.modal
    volume = artifact_volume(settings, create=True)
    try:
        if rejected.exists():
            raise RejectedDraft("The publisher rejected this draft.")
        if not draft.exists():
            atomic_write(draft, blob)
        if draft.read_bytes() != blob:
            raise WspError("A saved draft differs from its content hash.")
        if not local.exists():
            if sent.exists():
                index = read_json(sent)["round"]
                reported_proof = None
            else:
                index = len(list((run.path / "agent").glob("publish-*.json"))) + 1
                if index > MAX_CANDIDATES:
                    raise RejectedDraft("The candidate publication limit is exhausted.")
                deployment = build_stage(settings, "research_publish")
                timeout = settings.download_timeout_seconds
                with runner.budget.modal_overhead("candidate_publication", timeout):
                    # Commit the immutable request before the trusted writer mounts the Volume.
                    with volume.batch_upload() as upload:
                        upload.put_file(draft, edit_request_path(run.id, slot).as_posix())
                    with deployment.app.run(environment_name=settings.environment):
                        event(
                            run.path / "logs/events.jsonl",
                            "modal_app",
                            phase="research_publish",
                            app_id=deployment.app.app_id,
                        )
                        write_json(sent, {"round": index, "draft_sha256": slot})
                        result = _wait(
                            deployment.function,
                            (run.id, slot, parent.model_dump(mode="json"), index),
                            monotonic() + timeout,
                        )
                        if result == {"rejected": True}:
                            write_json(rejected, {"draft_sha256": slot})
                            raise RejectedDraft("The publisher rejected this draft.")
                        reported_proof = Checkpoint.model_validate(result)
            key = (candidate_path(run.id, slot) / RESEARCH_EDIT_MANIFEST).as_posix()
            data = bytearray()
            try:
                for chunk in volume.read_file(key):
                    if len(data) + len(chunk) > MAX_EDIT_RECEIPT_BYTES:
                        raise WspError("The private edit receipt exceeds its size limit.")
                    data.extend(chunk)
            except FileNotFoundError:
                if reported_proof is not None:
                    raise
                raise LostResearchReceipt(
                    "A spent publication has no recoverable receipt."
                ) from None
            receipt = ResearchEditReceipt.model_validate_json(data)
            if (
                receipt.round_number != index
                or receipt.plan != plan
                or receipt.original_checkpoint != parent
                or receipt.parent_checkpoint != parent
                or receipt.previous_receipt_sha256 is not None
                or (reported_proof is not None and receipt.derived_checkpoint != reported_proof)
            ):
                raise WspError("The private edit receipt differs from the approved publication.")
            atomic_write(local, bytes(data))
        receipt = ResearchEditReceipt.model_validate(read_json(local))
        if (
            receipt.plan != plan
            or receipt.original_checkpoint != parent
            or receipt.parent_checkpoint != parent
            or receipt.round_number != read_json(sent)["round"]
        ):
            raise WspError("The candidate does not match its frozen draft and parent.")
        runner.budget.study.pin_checkpoint(f"candidate:{slot}", receipt.derived_checkpoint)
        return slot, receipt
    except WspError:
        raise
    except Exception as exc:
        raise RemoteError(
            f"Candidate publication or receipt recovery failed ({type(exc).__name__})."
        ) from None


def save_candidate(run: Run, slot: str, proof: Checkpoint) -> Path:
    remote = candidate_path(run.id, slot) / "checkpoint"
    volume = artifact_volume(run.settings.modal)
    try:
        return export_verified_checkpoint(
            run.path / FINAL_CANDIDATE,
            proof,
            lambda name: volume.read_file((remote / name).as_posix()),
        )
    except WspError:
        raise
    except Exception as exc:
        raise RemoteError(f"Candidate checkpoint export failed ({type(exc).__name__}).") from None
