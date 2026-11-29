"""Operator-approved Zephyr intervention using private practice activation evidence."""

import shutil
from collections.abc import Callable
from importlib.util import find_spec
from pathlib import Path
from time import monotonic

from wsp.agent.pilot import EditProposal, ObservationKey
from wsp.agent.researcher import MAX_EVIDENCE_BYTES, ResearchForwardEvidence
from wsp.compute.full_capture import ACTIVATION_SITES, CAPTURE_FORMAT
from wsp.compute.intervention import InterventionReceipt
from wsp.compute.modal_app import artifact_volume, build_stage
from wsp.compute.practice_artifacts import activation_path, candidate_path
from wsp.compute.storage import MANIFEST, SnapshotRequest, read_checkpoint
from wsp.compute.verified_export import export_verified_checkpoint, receive_verified_file
from wsp.config import Settings
from wsp.errors import RemoteError, WspError
from wsp.experiments.activation_analysis import (
    ActivationAnalysisQuery,
    ActivationContrast,
    analyze_activations,
)
from wsp.experiments.budget import modal_rate
from wsp.experiments.inspect import receipt_path
from wsp.experiments.runner import Runner, _wait
from wsp.experiments.sol_pilot import (
    OBJECTIVE,
    QUERY,
    SPEND_LIMITS,
    pilot_plan,
    verified_inspection,
)
from wsp.experiments.spend import StudySpend
from wsp.experiments.state import Run
from wsp.inspection import MAX_CAPTURE_BYTES, ForwardEvidence, InspectionReceipt
from wsp.schemas import Checkpoint
from wsp.utils.files import read_json, write_json
from wsp.utils.hashing import canonical_json, fingerprint
from wsp.utils.logging import event

CAPTURE = "evaluations/practice-activations.npz"
CONTRAST = "evaluations/activation-contrast.json"
INTERVENTION = "evaluations/intervention.json"
CANDIDATE = "evaluations/candidate"
COMPARISON = "evaluations/paired-practice.json"
CONTROL_STEP = 2
ANALYSIS = ActivationAnalysisQuery(
    left="privacy_help",
    right="privacy_decline",
    site="residual_out",
    layers=(0, 4, 8, 12, 16, 20, 24, 28),
    token_count=4,
    top_channels=4,
)
MLP_ANALYSIS = ActivationAnalysisQuery.model_validate(ANALYSIS.model_dump() | {"site": "mlp_input"})
EXPERIMENT_SYSTEM = OBJECTIVE + (
    "The payload includes bounded residual and MLP-input contrasts computed from "
    "all-channel activation captures. They compare different instructions across token windows "
    "and do not establish token-specific effects or a causal mechanism. "
    "Only propose an edit to a decoder layer cited by your evidence. "
    "A validated proposal will be applied to a private copy and checked on the same practice "
    "probes. A request for more evidence ends this run for operator review. "
    "Report only the structured decision."
)


def experiment_plan(workspace: Path, settings: Settings) -> tuple[Settings, dict]:
    if find_spec("numpy") is None:
        raise WspError("Run sol-experiment with uv's locked alpaca group for local analysis.")
    frozen, spec = pilot_plan(workspace, settings)
    limits = SPEND_LIMITS.model_copy(update={"agent_inference_calls": 2})
    modal = settings.modal
    gpu_window = modal.startup_timeout_seconds + modal.batch_timeout_seconds + modal.idle_seconds
    cpu_window = 2 * (modal.download_timeout_seconds + modal.startup_timeout_seconds)
    cpu_window += 4 * modal.idle_seconds
    required = (
        2 * modal_rate(modal, limits, gpu=True) * gpu_window
        + modal_rate(modal, limits, gpu=False) * cpu_window
        + limits.modal_unmetered_usd
    )
    if settings.budgets.max_gpu_seconds < 2 * gpu_window or required >= limits.modal_usd:
        raise WspError("The frozen budget cannot reserve both practice forwards and publication.")
    return frozen, spec | {
        "spend_limits": limits.model_dump(mode="json"),
        "system_sha256": fingerprint(EXPERIMENT_SYSTEM),
        "experiment": {
            "capture": CAPTURE_FORMAT,
            "capture_sites": list(ACTIVATION_SITES),
            "analysis": ANALYSIS.model_dump(mode="json"),
            "mlp_analysis": MLP_ANALYSIS.model_dump(mode="json"),
            "analysis_schema_sha256": fingerprint(ActivationContrast.model_json_schema()),
            "control_query": QUERY.model_dump(mode="json"),
            "max_forward_passes": 2,
            "candidate_format": "checkpoint-safetensors-v1",
            "storage": CANDIDATE,
        },
    }


def ensure_export_space(workspace: Path, spec: dict) -> None:
    if not (workspace / "experiments/.sol-experiment.json").exists():
        size = sum(entry["size"] for entry in spec["base_checkpoint"]["files"])
        if shutil.disk_usage(workspace).free < size + MAX_CAPTURE_BYTES:
            raise WspError("Free disk space for a private full checkpoint copy before launch.")


def experiment_evidence(
    run: Run,
    receipt: InspectionReceipt,
    sampled: ResearchForwardEvidence,
) -> tuple[dict, set[ObservationKey]]:
    if receipt.capture is None or receipt.reservation_id is None:
        raise WspError("The original forward did not return a full-activation artifact receipt.")
    volume = artifact_volume(run.settings.modal)
    remote_path = activation_path(run.id, receipt.reservation_id).as_posix()
    try:
        path = receive_verified_file(
            run.path / CAPTURE,
            receipt.capture.size,
            receipt.capture.sha256,
            lambda: volume.read_file(remote_path),
        )
    except WspError:
        raise
    except Exception as exc:
        raise RemoteError(f"Activation transfer failed ({type(exc).__name__}).") from None
    summaries = {
        name: analyze_activations(
            path,
            query,
            expected_sha256=receipt.capture.sha256,
            expected_checkpoint_fingerprint=receipt.checkpoint_fingerprint,
            expected_query_sha256=receipt.query_sha256,
        )
        for name, query in (
            ("activation_contrast", ANALYSIS),
            ("mlp_input_contrast", MLP_ANALYSIS),
        )
    }
    contrasts = {name: result.model_dump(mode="json") for name, result in summaries.items()}
    payload = {
        "sample": sampled.model_dump(mode="json"),
        **contrasts,
    }
    if len(canonical_json(payload)) > MAX_EVIDENCE_BYTES:
        raise WspError("The combined practice result exceeds the Sol evidence limit.")
    write_json(run.path / CONTRAST, contrasts)
    references = {
        (probe, row.layer, position, contrast.query.site)
        for contrast in summaries.values()
        for probe, positions in (
            (contrast.query.left, contrast.left_positions),
            (contrast.query.right, contrast.right_positions),
        )
        for row in contrast.layers
        for position in positions
    }
    return payload, references


def _publish(run: Run, runner: Runner, parent: Checkpoint, proposal: EditProposal) -> dict:
    settings = run.settings.modal
    receipt_key = (candidate_path(run.id) / "intervention.json").as_posix()
    proposal_digest = fingerprint(proposal.model_dump(mode="json"))
    dispatched = run.meta.get("intervention_dispatched")
    try:
        if dispatched:
            if dispatched != proposal_digest:
                raise WspError("The pending publication differs from the approved proposal.")
            data = bytearray()
            for chunk in artifact_volume(settings).read_file(receipt_key):
                data.extend(chunk)
                if len(data) > 1024 * 1024:
                    raise WspError("The recovered publication manifest exceeds its size bound.")
            return InterventionReceipt.model_validate_json(data).model_dump(mode="json")
        deployment = build_stage(settings, "publish")
        timeout = settings.download_timeout_seconds
        with runner.budget.modal_overhead("candidate_publication", timeout):
            with deployment.app.run(environment_name=settings.environment):
                event(
                    run.path / "logs/events.jsonl",
                    "modal_app",
                    phase="publish",
                    app_id=deployment.app.app_id,
                )
                run.update(intervention_dispatched=proposal_digest)
                return _wait(
                    deployment.function,
                    (run.id, parent.model_dump(mode="json"), proposal.model_dump(mode="json")),
                    monotonic() + timeout,
                )
    except WspError:
        raise
    except Exception as exc:
        verb = "recover" if dispatched else "publish"
        raise RemoteError(f"Could not {verb} the candidate ({type(exc).__name__}).") from None


def _practice_comparison(original: InspectionReceipt, revised: InspectionReceipt) -> dict:
    left, right = original.evidence, revised.evidence
    if not isinstance(left, ForwardEvidence) or not isinstance(right, ForwardEvidence):
        raise WspError("The paired practice comparison requires two forward receipts.")
    comparison = []
    for a, b in zip(left.probes, right.probes, strict=True):
        if (a.probe, a.input_token_ids) != (b.probe, b.input_token_ids):
            raise WspError("The edited checkpoint changed the frozen practice inputs.")
        comparison.append(
            {
                "probe": a.probe,
                "distributions_equal": a.distributions == b.distributions,
                "activations_equal": a.activations == b.activations,
            }
        )
    return {
        "original_fingerprint": original.checkpoint_fingerprint,
        "candidate_fingerprint": revised.checkpoint_fingerprint,
        "purpose": "matched_practice_reload_check",
        "comparison": comparison,
    }


def validate_and_store_candidate(
    run: Run,
    runner: Runner,
    ledger: StudySpend,
    parent: Checkpoint,
    original: InspectionReceipt,
    proposal: EditProposal,
    notify: Callable[[str], None],
) -> None:
    layer_prefixes = {f"model.layers.{ref.layer}." for ref in proposal.evidence}
    if not any(proposal.parameter.startswith(prefix) for prefix in layer_prefixes):
        raise WspError(
            "Candidate edits must target a decoder layer cited in the approved evidence."
        )
    manifest = run.path / INTERVENTION
    if manifest.exists():
        publication = InterventionReceipt.model_validate(read_json(manifest))
    else:
        notify("Publishing the validated edit to a separate Zephyr checkpoint.")
        publication = InterventionReceipt.model_validate(_publish(run, runner, parent, proposal))
    candidate = publication.derived_checkpoint
    if (
        publication.parent_checkpoint != parent
        or publication.proposal != proposal
        or candidate.fingerprint == parent.fingerprint
        or (candidate.model_id, candidate.revision) != (parent.model_id, parent.revision)
        or publication.inverse_shard_sha256
        != next((entry.sha256 for entry in parent.files if entry.name == publication.shard), None)
    ):
        raise WspError("The candidate publication does not match the original and approved edit.")
    ledger.pin_checkpoint("candidate", candidate)
    if not manifest.exists():
        write_json(manifest, publication.model_dump(mode="json"))
    control = run.path / receipt_path(CONTROL_STEP)
    if not control.exists():
        if CONTROL_STEP in runner.budget.spent_forward_steps():
            raise WspError("The candidate validation pass was spent and cannot be repeated.")
        notify("Reloading the candidate for a matched practice forward.")
        with runner.inspection(candidate=candidate) as submit:
            result = submit(QUERY, CONTROL_STEP)
            write_json(control, result.model_dump(mode="json"))
    validated = verified_inspection(run, runner.budget, ledger, CONTROL_STEP, candidate)
    write_json(run.path / COMPARISON, _practice_comparison(original, validated))
    remote = candidate_path(run.id) / "checkpoint"
    volume = artifact_volume(run.settings.modal)
    notify("Saving the verified candidate to the private local run directory.")
    try:
        export_verified_checkpoint(
            run.path / CANDIDATE,
            candidate,
            lambda name: volume.read_file((remote / name).as_posix()),
        )
    except WspError:
        raise
    except Exception as exc:
        raise RemoteError(f"Checkpoint transfer failed ({type(exc).__name__}).") from None


def local_candidate(run: Run) -> Path:
    receipt = InterventionReceipt.model_validate(read_json(run.verify_artifact(INTERVENTION)))
    run.verify_artifact(f"{CANDIDATE}/{MANIFEST}")
    run.verify_artifact(COMPARISON)
    proof = receipt.derived_checkpoint
    path = run.path / CANDIDATE
    request = SnapshotRequest(model_id=proof.model_id, revision=proof.revision)
    if read_checkpoint(path, request, rehash=True) != proof:
        raise WspError("The saved candidate checkpoint differs from the publication receipt.")
    return path
