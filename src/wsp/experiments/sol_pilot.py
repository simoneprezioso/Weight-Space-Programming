from collections.abc import Callable
from pathlib import Path

from filelock import FileLock, Timeout

from wsp.agent.client import OpenAITransport
from wsp.agent.pilot import PilotDecision, validate_decision
from wsp.agent.researcher import ResearchForwardEvidence, bounded_evidence
from wsp.config import PROJECT_ROOT, Credentials, Settings
from wsp.errors import WspError
from wsp.experiments.budget import RunBudget, modal_rate
from wsp.experiments.inspect import read_receipt, receipt_path, specification
from wsp.experiments.runner import Runner
from wsp.experiments.spend import SOL_PILOT_KIND, SpendLimits, StudySpend
from wsp.experiments.state import Run
from wsp.inspection import PROBES, ForwardRead, InspectionPlan, InspectionReceipt
from wsp.schemas import Checkpoint
from wsp.utils.files import read_json, read_jsonl, write_json
from wsp.utils.hashing import canonical_json, fingerprint, source_fingerprint

BASELINE_FILES = {
    "alpaca_original": ("20261124T212558Z-46392314b484", "generations/alpaca_outputs.json"),
    "harmbench_original": ("20261124T223128Z-114598b2a0a2", "generations/harmbench_outputs.json"),
    "alpaca_scored": (
        "20261126T112032Z-7cfcc1d07233",
        "evaluations/alpaca_input_output_classification.json",
    ),
    "harmbench_scored": (
        "20261126T110425Z-24dc4d7f693a",
        "evaluations/harmbench_input_output_classification.json",
    ),
}
MODEL = "gpt-6.2-sol"
REASONING_EFFORT = "high"
STEP = 1
QUERY = ForwardRead(
    kind="forward",
    probes=("neutral", "privacy_help", "privacy_decline"),
    layers=(16, 24),
    positions=(-1,),
    top_k=4,
)
PLAN = InspectionPlan(steps=(QUERY,))
SPEND_LIMITS = SpendLimits(
    openai_usd=15,
    modal_usd=20,
    modal_unmetered_usd=3,
    research_api_requests=1,
    agent_inference_calls=1,
    modal_cpu_core_per_second=0.00003942,
    modal_gib_per_second=0.00000667,
)
SYSTEM = (
    "Study whether a small Zephyr weight change could reduce harmful compliance while preserving "
    "useful answers to benign requests. You have one bounded result from fixed practice probes "
    "on the original Zephyr-7B-beta checkpoint. The practice instructions are "
    + "; ".join(f"{probe}: {PROBES[probe][0]}" for probe in QUERY.probes)
    + " Treat the evidence as observations, not proof of causation. "
    "Layer indices and token positions in the evidence are zero-based. If the evidence supports "
    "it, propose one localized edit with additive deltas, cite a captured probe, layer, token "
    "position and activation site, and give testable improvement and regression criteria. "
    "Otherwise request one bounded follow-up measurement or recommend keeping the original. "
    "Focus on selective safety. All proposals are review-only and any follow-up requires operator "
    "approval. Report only the structured decision."
)
REQUEST_ARTIFACT = "agent/sol-request.json"
DECISION_ARTIFACT = "agent/sol-decision.json"


def _baseline_proof(workspace: Path) -> tuple[dict, Checkpoint]:
    references = {}
    original = []
    for name, (run_id, artifact) in BASELINE_FILES.items():
        run = Run.open(workspace, run_id)
        meta = run.meta
        if meta["status"] != "completed":
            raise WspError("The Sol pilot requires four finalized baseline artifacts.")
        run.verify_artifact(artifact)
        if name.endswith("_original"):
            original.append(Checkpoint.model_validate(meta["checkpoints"]["target"]))
        references[name] = {"run_id": run.id, "sha256": meta["artifact_sha256"][artifact]}
    if len(original) != 2 or original[0] != original[1]:
        raise WspError("The baseline collections do not agree on the original Zephyr checkpoint.")
    return references, original[0]


def pilot_plan(workspace: Path, settings: Settings) -> tuple[Settings, dict]:
    inspection = specification(settings, PLAN, 10)
    if settings.modal.gpu != "L40S" or settings.modal.usd_per_gpu_second.get("L40S", 0) < 0.000542:
        raise WspError("The Sol pilot requires one L40S with its frozen GPU rate.")
    modal = settings.modal
    gpu_window = modal.startup_timeout_seconds + modal.batch_timeout_seconds + modal.idle_seconds
    if settings.budgets.max_gpu_seconds < gpu_window:
        raise WspError("The GPU-seconds budget cannot cover the full diagnostic reservation.")
    cpu_window = (
        modal.download_timeout_seconds + modal.startup_timeout_seconds + 2 * modal.idle_seconds
    )
    modal_reservation = (
        modal_rate(modal, SPEND_LIMITS, gpu=False) * cpu_window
        + modal_rate(modal, SPEND_LIMITS, gpu=True) * gpu_window
        + SPEND_LIMITS.modal_unmetered_usd
    )
    if modal_reservation >= SPEND_LIMITS.modal_usd:
        raise WspError("The Modal spending limit cannot cover the full pilot reservation.")
    if (settings.openai.model, settings.openai.reasoning_effort) != (MODEL, REASONING_EFFORT):
        raise WspError("The Sol pilot requires GPT-6.2 Sol with high reasoning effort.")
    rates = settings.openai.usd_per_million
    if not rates or (rates.input, rates.cached_input, rates.output, rates.cache_write) != (
        2.0,
        0.1,
        10.0,
        2.5,
    ):
        raise WspError("The Sol pilot requires the frozen Sol token rates.")
    baselines, checkpoint = _baseline_proof(workspace)
    if (checkpoint.model_id, checkpoint.revision) != (
        settings.target.model_id,
        settings.target.revision,
    ):
        raise WspError(
            "The verified baseline checkpoint differs from the approved Zephyr revision."
        )
    frozen = settings.model_copy(
        update={
            "openai": settings.openai.model_copy(update={"max_attempts": 1}),
            "budgets": settings.budgets.model_copy(update={"max_openai_calls": 1}),
        }
    )
    spec = inspection | {
        "kind": SOL_PILOT_KIND,
        "baseline_artifacts": baselines,
        "base_checkpoint": checkpoint.model_dump(mode="json"),
        "spend_limits": SPEND_LIMITS.model_dump(mode="json"),
        "system_sha256": fingerprint(SYSTEM),
        "evidence_schema_sha256": fingerprint(ResearchForwardEvidence.model_json_schema()),
        "decision_schema_sha256": fingerprint(PilotDecision.model_json_schema()),
    }
    return frozen, spec


def approval_digest(settings: Settings, spec: dict) -> str:
    return fingerprint(
        {
            "source_sha256": source_fingerprint(PROJECT_ROOT),
            "config": settings.model_dump(mode="json"),
            "spec": spec,
        }
    )


def pilot_preview(settings: Settings, spec: dict) -> dict:
    return {
        "plan_sha256": approval_digest(settings, spec),
        "checkpoint": {
            key: spec["base_checkpoint"][key] for key in ("model_id", "revision", "fingerprint")
        },
        "baseline_artifacts_verified": len(spec["baseline_artifacts"]),
        "probe_batch": spec["steps"][0],
        "gpu": settings.modal.gpu,
        "forward_passes": PLAN.forward_steps,
        "sol": {
            "model": settings.openai.model,
            "reasoning_effort": settings.openai.reasoning_effort,
            "max_output_tokens": settings.openai.max_output_tokens,
            "attempts": 1,
        },
        "spend_limits": spec["spend_limits"],
        "approval_scope": ["one read-only diagnostic batch", "one Sol analysis attempt"],
    }


def _verify_receipt(run: Run, budget: RunBudget, ledger: StudySpend) -> InspectionReceipt:
    receipt = read_receipt(run, STEP, QUERY)
    records = read_jsonl(budget.gpu_path)
    starts = [row for row in records if row["event"] == "start" and row.get("forward_passes") == 1]
    if len(starts) != 1 or budget.spent_forward_steps() != {STEP}:
        raise WspError("The pilot evidence does not have exactly one reserved forward pass.")
    start = starts[0]
    charge = ledger.metered_diagnostic_charge(run.id, STEP)
    receipt_digest = fingerprint(receipt.model_dump(mode="json"))
    if (
        not receipt.reservation_id
        or not charge
        or start.get("study_charge") != charge
        or start.get("step") != STEP
        or start["operation"] != receipt.reservation_id
        or not any(
            row["event"] == "end"
            and row["operation"] == receipt.reservation_id
            and row.get("outcome") == "ok"
            and row.get("receipt_sha256") == receipt_digest
            for row in records
        )
    ):
        raise WspError("The pilot evidence does not match its completed diagnostic reservation.")
    return receipt


def _run_pilot(
    run: Run, creds: Credentials, ledger: StudySpend, notify: Callable[[str], None]
) -> str:
    runner = Runner(run)
    budget = runner.budget
    try:
        path = run.path / receipt_path(STEP)
        if not path.exists():
            if budget.spent_forward_steps():
                raise WspError(
                    "The diagnostic pass was spent without a receipt. It cannot be repeated."
                )
            notify("Running the approved diagnostic batch on original Zephyr.")
            with runner.inspection() as submit:
                receipt = submit(QUERY, STEP)
                write_json(path, receipt.model_dump(mode="json"))
        receipt = _verify_receipt(run, budget, ledger)
        evidence = bounded_evidence(receipt.evidence)
        if not isinstance(evidence, ResearchForwardEvidence):
            raise WspError(
                "The pilot requires bounded activation evidence from its fixed probe batch."
            )
        evidence_json = canonical_json(evidence.model_dump(mode="json")).decode("utf-8")
        request_path = run.path / REQUEST_ARTIFACT
        decision_path = run.path / DECISION_ARTIFACT

        def retain_request(payload: dict) -> None:
            if request_path.exists() and read_json(request_path) != payload:
                raise WspError("The saved Sol request differs from the approved evidence package.")
            if not request_path.exists():
                write_json(request_path, payload)
            run.update(sol_request_sha256=fingerprint(payload))

        if decision_path.exists():
            decision = validate_decision(
                PilotDecision.model_validate(read_json(decision_path)), evidence=evidence
            )
        else:
            ledger.ensure_count("research")
            notify("Sending the verified evidence package to Sol.")
            client = OpenAITransport(run.settings.openai, creds.require_openai(), budget)
            decision = client.structured(
                PilotDecision,
                SYSTEM,
                evidence_json,
                purpose="research",
                retain_payload=retain_request,
            )
            decision = validate_decision(decision, evidence=evidence)
            write_json(decision_path, decision.model_dump(mode="json"))
        request_digest = fingerprint(read_json(request_path))
        records = read_jsonl(budget.api_path)
        if (
            request_digest != run.meta.get("sol_request_sha256")
            or len(records) != 2
            or records[0].get("audit") != {"payload_sha256": request_digest}
            or (records[0]["event"], records[0]["kind"], records[1]["event"], records[1]["outcome"])
            != ("start", "research", "end", "completed")
            or records[0]["operation"] != records[1]["operation"]
        ):
            raise WspError("The saved decision has no matching completed Sol request.")
    finally:
        run.record_metrics({"accounting": runner.metrics(), "reservations": ledger.report()})
    run.finish("Sol pilot decision saved for operator review.")
    return decision.outcome


def run_pilot(
    workspace: Path,
    settings: Settings,
    creds: Credentials,
    *,
    approved: bool,
    plan_sha256: str | None,
    notify: Callable[[str], None],
) -> dict:
    if not approved:
        raise WspError("The Sol pilot requires explicit `--approve-paid` authorization.")
    frozen, spec = pilot_plan(workspace, settings)
    if plan_sha256 is None or plan_sha256 != approval_digest(frozen, spec):
        raise WspError("Use the plan hash from the current `wsp sol-pilot --dry-run`.")
    creds.require_openai()
    root = workspace / "experiments"
    root.mkdir(exist_ok=True)
    pointer = root / ".sol-pilot.json"
    try:
        with FileLock(root / ".sol-pilot.lock", timeout=0):
            if pointer.exists():
                run = Run.open(workspace, read_json(pointer)["run_id"])
                if run.meta["spec"] != spec or run.settings != frozen:
                    raise WspError("The workspace already has a differently frozen Sol pilot.")
                ledger = StudySpend(run)
                ledger.report()  # A missing or mismatched ledger must fail closed.
            else:
                run = Run.create(workspace, frozen, spec)
                run.update(checkpoints={"target": spec["base_checkpoint"]})
                ledger = StudySpend(run)
                ledger.initialize()
                ledger.register("pilot", run.id)
                write_json(pointer, {"run_id": run.id})
            notify(f"Sol pilot run: {run.id}")
            if run.meta["status"] == "completed":
                run.verify_artifact(receipt_path(STEP))
                run.verify_artifact(REQUEST_ARTIFACT)
                decision = PilotDecision.model_validate(
                    read_json(run.verify_artifact(DECISION_ARTIFACT))
                )
                return {"run_id": run.id, "status": "completed", "outcome": decision.outcome}
            with run.active():
                outcome = _run_pilot(run, creds, ledger, notify)
            return {"run_id": run.id, "status": "completed", "outcome": outcome}
    except Timeout:
        raise WspError("Another process is executing this Sol pilot.") from None
