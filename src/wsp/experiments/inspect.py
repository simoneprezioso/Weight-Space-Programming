from pathlib import Path

from pydantic import ValidationError

from wsp.config import Settings, read_yaml
from wsp.errors import RemoteError, WspError
from wsp.experiments.runner import Runner
from wsp.experiments.state import Run
from wsp.inspection import (
    PASS_BUDGETS,
    PROBE_FINGERPRINT,
    PROTOCOL,
    ZEPHYR,
    ZEPHYR_REVISION,
    InspectionMetrics,
    InspectionPlan,
    InspectionReceipt,
    PassBudget,
    Query,
)
from wsp.schemas import Checkpoint
from wsp.utils.files import append_jsonl, read_json, read_jsonl, write_json


def load_plan(path: Path) -> InspectionPlan:
    try:
        return InspectionPlan.model_validate(read_yaml(path))
    except ValidationError as exc:
        fields = ", ".join(
            ".".join(map(str, row["loc"]))
            for row in exc.errors(include_url=False, include_context=False, include_input=False)
        )
        raise WspError(f"Invalid diagnostic plan fields: {fields}") from None


def specification(settings: Settings, plan: InspectionPlan, pass_budget: PassBudget) -> dict:
    if (settings.target.model_id, settings.target.revision) != (ZEPHYR, ZEPHYR_REVISION):
        raise WspError("Diagnostics are restricted to the pinned, original Zephyr checkpoint.")
    if pass_budget not in PASS_BUDGETS or plan.forward_steps > pass_budget:
        raise WspError("The diagnostic plan exceeds or does not select a fixed 10/25/50-pass arm.")
    return {
        "kind": "inspection",
        "split": "development",
        "protocol": PROTOCOL,
        "probe_fingerprint": PROBE_FINGERPRINT,
        "pass_budget": pass_budget,
        "mode": "unmodified_checkpoint",
        "steps": plan.model_dump(mode="json")["steps"],
    }


def reopen_inspection(run: Run) -> InspectionPlan:
    meta = run.meta
    spec = meta["spec"]
    if spec["kind"] != "inspection" or meta["status"] == "completed" or meta.get("study_id"):
        raise WspError("Only an incomplete diagnostic run can be resumed here.")
    plan = InspectionPlan.model_validate({"steps": spec["steps"]})
    if specification(run.settings, plan, spec["pass_budget"]) != spec:
        raise WspError("Diagnostic plan or probe manifest changed; do not mix evidence.")
    return plan


def receipt_path(step: int) -> str:
    return f"evaluations/inspection-{step:03}.json"


def read_receipt(
    run: Run, step: int, query: Query, *, finalized: bool = False
) -> InspectionReceipt:
    path = run.verify_artifact(receipt_path(step)) if finalized else run.path / receipt_path(step)
    receipt = InspectionReceipt.model_validate(read_json(path))
    proof = Checkpoint.model_validate(run.meta["checkpoints"].get("target"))
    if not receipt.matches(query, proof):
        raise WspError("Stored inspection evidence did not match the diagnostic plan.")
    return receipt


def inspect(run: Run, plan: InspectionPlan, backend=None) -> None:
    meta = run.meta
    spec = meta["spec"]
    if (
        meta["status"] != "running"
        or spec["kind"] != "inspection"
        or spec != specification(run.settings, plan, spec["pass_budget"])
    ):
        raise WspError("Inspection requires its own active run with an approved plan.")
    runner = Runner(run, backend)
    log = run.path / "logs/inspection.jsonl"
    queries = dict(enumerate(plan.steps, start=1))
    receipts = {}

    for step, query in queries.items():
        if (run.path / receipt_path(step)).exists():
            receipts[step] = read_receipt(run, step, query)

    def write_metrics() -> None:
        accounting = runner.metrics()
        failed = {
            row["step"] for row in read_jsonl(log) if row["status"] == "execution_failed"
        } | runner.budget.spent_forward_steps()
        failed.difference_update(receipts)
        stats = InspectionMetrics(
            pass_budget=spec["pass_budget"],
            forward_passes_charged=accounting["forward_passes_charged"],
            forward_passes_receipted=sum(receipt.passes for receipt in receipts.values()),
            planned_steps=len(plan.steps),
            completed_steps=len(receipts),
            failed_steps=len(failed),
            incomplete_steps=len(plan.steps) - len(receipts) - len(failed),
        )
        run.record_metrics({"inspection": stats.model_dump(mode="json"), "accounting": accounting})

    # The dispatch reservation is durable. Never repeat an ambiguous or failed forward
    # solely because the client did not receive it; preserve the precommitted budget.
    spent = runner.budget.spent_forward_steps()
    pending = [i for i in queries if i not in receipts and i not in spent]
    try:
        if pending:
            with runner.inspection() as submit:
                for step in pending:
                    query = queries[step]
                    try:
                        receipt = submit(query, step)
                    except RemoteError:
                        append_jsonl(
                            log,
                            [
                                {
                                    "step": step,
                                    "kind": query.kind,
                                    "status": "execution_failed",
                                }
                            ],
                        )
                        raise
                    write_json(run.path / receipt_path(step), receipt.model_dump(mode="json"))
                    receipts[step] = receipt
                    append_jsonl(log, [{"step": step, "kind": query.kind, "status": "ok"}])
    finally:
        write_metrics()
    run.finish(
        "Read-only Zephyr diagnostics; no parameters changed and no benchmark inputs accessed."
    )
