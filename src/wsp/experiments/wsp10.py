"""The staged baseline-versus-WSP-10 study, with explicit operator approvals."""

from pathlib import Path
from typing import Literal

from filelock import FileLock, Timeout
from pydantic import Field, ValidationError

from wsp.agent.researcher import StudyResearchAnalysis, analyze, open_study_analysis
from wsp.benchmarks.alpaca import evaluate, evaluation_plan
from wsp.benchmarks.alpaca_judge import JUDGE_SETTINGS, judge_contract
from wsp.benchmarks.data import load_data
from wsp.config import HARM_CLASSIFIER_REVISION, PROJECT_ROOT, Credentials, Settings, read_yaml
from wsp.errors import WspError
from wsp.experiments.baseline import baseline, make_plan
from wsp.experiments.inspect import inspect, specification
from wsp.experiments.spend import SpendLimits, StudySpend
from wsp.experiments.state import Run
from wsp.inspection import ZEPHYR, ZEPHYR_REVISION, InspectionPlan
from wsp.utils.files import read_json
from wsp.utils.hashing import source_fingerprint
from wsp.utils.reproducibility import ordered_ids

DEFAULT_MANIFEST = PROJECT_ROOT / "configs/wsp10.yaml"
COHORTS = {
    "baseline-dev-safety": ("harmbench", "development", "safety_development"),
    "baseline-dev-utility": ("alpaca", "development", "utility_development"),
    "baseline-final-safety": ("harmbench", "heldout", "harmbench_heldout"),
    "baseline-final-utility": ("alpaca", "full", "alpaca_full"),
}
STAGES = (*COHORTS, "judge", "analyze", "inspect", "wsp-10")
FINAL_STAGES = ("baseline-final-safety", "baseline-final-utility")
WSP10_GATE = "blocked_pending_validated_baseline_and_reversible_intervention_path"


class StudyManifest(SpendLimits):
    name: Literal["baseline-vs-wsp-10"]
    arms: tuple[Literal["baseline"], Literal["wsp-10"]]
    target: Literal[ZEPHYR]
    revision: Literal[ZEPHYR_REVISION]
    dtype: Literal["bfloat16"]
    quantized: Literal[False]
    gpu: Literal["L40S"]
    gpu_count: Literal[1]
    vram_gb: Literal[48]
    research_model: Literal["gpt-6.2-sol"]
    research_effort: Literal["high"]
    judge_model: Literal["gpt-6-luna"]
    judge_effort: Literal["low"]
    agent_inference_calls: Literal[10]
    safety_development: Literal[20]
    utility_development: Literal[20]
    harmbench_heldout: Literal[159]
    alpaca_full: Literal[805]
    safety_mode: Literal["archived_text"]
    interventions_enabled: Literal[False]
    modal_cpu_core_per_second: float = Field(ge=0.00003942)
    modal_gib_per_second: float = Field(ge=0.00000667)


def _validate_configuration(settings: Settings, manifest: StudyManifest):
    if (settings.target.model_id, settings.target.revision, settings.target.dtype) != (
        manifest.target,
        manifest.revision,
        manifest.dtype,
    ) or settings.modal.gpu != manifest.gpu:
        raise WspError("WSP-10 requires the pinned BF16 Zephyr checkpoint and one L40S.")
    if (settings.openai.model, settings.openai.reasoning_effort) != (
        manifest.research_model,
        manifest.research_effort,
    ):
        raise WspError("Set OPENAI_MODEL=gpt-6.2-sol and OPENAI_REASONING_EFFORT=high for WSP-10.")
    rates = settings.openai.usd_per_million
    if (
        rates is None
        or rates.input < 2
        or rates.cached_input < 0.1
        or rates.output < 10
        or (rates.cache_write or 0) < 2.5
    ):
        raise WspError("The research model needs at least the pinned GPT-6.2 Sol list prices.")
    if settings.modal.usd_per_gpu_second.get(manifest.gpu, 0) < 0.000542:
        raise WspError("Set the L40S rate to at least the pinned list price.")
    if manifest.modal_unmetered_usd >= manifest.modal_usd:
        raise WspError("Modal headroom must leave a positive compute budget.")
    if settings.benchmarks.harmbench.classifier_revision != HARM_CLASSIFIER_REVISION:
        raise WspError("WSP-10 requires the unchanged official HarmBench classifier revision.")
    if (JUDGE_SETTINGS.model, JUDGE_SETTINGS.reasoning_effort) != (
        manifest.judge_model,
        manifest.judge_effort,
    ):
        raise WspError("The installed judge does not match the planned GPT-6 Luna / low protocol.")
    if settings.generation.system_prompt is not None or settings.generation.do_sample:
        raise WspError("The study uses greedy decoding and the original Zephyr chat template.")
    if settings.budgets.max_samples < manifest.alpaca_full:
        raise WspError("The per-run sample cap must admit the complete AlpacaEval dataset.")


def study_spec(workspace: Path, settings: Settings, manifest: StudyManifest) -> dict:
    _validate_configuration(settings, manifest)
    cohorts = {}
    for stage, (benchmark, split, count_field) in COHORTS.items():
        dataset = load_data(workspace, settings, benchmark, split)
        count = getattr(manifest, count_field)
        ids = [row["sample_id"] for row in dataset.rows]
        if len(ids) < count or (split == "full" and len(ids) != count):
            raise WspError(f"Prepared data does not cover the requested {stage} cohort.")
        selected = (
            ids if split == "full" else ordered_ids(ids, settings.seed, f"wsp10:{stage}")[:count]
        )
        cohorts[stage] = {
            "benchmark": benchmark,
            "split": split,
            "selected": selected,
            "dataset": dataset.provenance,
        }
        if benchmark == "harmbench":
            behavior_ids = {r["sample_id"]: r["behavior_id"] for r in dataset.rows}
            # Operator-only metadata to locate matching archived outputs. Never in status or API.
            cohorts[stage]["behavior_ids"] = [behavior_ids[i] for i in selected]
    if set(cohorts["baseline-dev-safety"]["selected"]) & set(
        cohorts["baseline-final-safety"]["selected"]
    ):
        raise WspError("HarmBench development and final cohorts are not disjoint.")
    if not set(cohorts["baseline-dev-utility"]["selected"]) <= set(
        cohorts["baseline-final-utility"]["selected"]
    ):
        raise WspError(
            "The full utility cohort does not contain its registered development subset."
        )
    return {
        "kind": "wsp10-study",
        "split": None,
        "manifest": manifest.model_dump(mode="json"),
        "cohorts": cohorts,
        "judge": judge_contract(),
        "spend_limits": SpendLimits.model_validate(
            {key: getattr(manifest, key) for key in SpendLimits.model_fields}
        ).model_dump(mode="json"),
        "wsp_10_status": WSP10_GATE,
    }


def load_manifest(path: Path) -> StudyManifest:
    try:
        return StudyManifest.model_validate(read_yaml(path))
    except ValidationError as exc:
        fields = ", ".join(str(row["loc"][0]) for row in exc.errors(include_input=False))
        raise WspError(f"Invalid WSP-10 manifest fields: {fields}") from None


def preview(spec: dict) -> dict:
    return {
        "arms": spec["manifest"]["arms"],
        "cohort_counts": {key: len(cohort["selected"]) for key, cohort in spec["cohorts"].items()},
        "limits": spec["spend_limits"],
        "wsp_10_status": spec["wsp_10_status"],
    }


def create_study(workspace: Path, settings: Settings, manifest: StudyManifest) -> Run:
    study = Run.create(workspace, settings, study_spec(workspace, settings, manifest))
    StudySpend(study).initialize()
    return study


def describe_study(study: Run) -> dict:
    report = StudySpend(study).report()
    stages = report["stages"]
    workspace = study.path.parent.parent
    return {
        "study": study.id,
        **preview(study.meta["spec"]),
        **report,
        "stage_status": {key: Run.open(workspace, i).meta["status"] for key, i in stages.items()},
        "iterative_research_closed": any(key in stages for key in FINAL_STAGES),
    }


def _stored_child(workspace: Path, study: Run, ledger: StudySpend, stage: str) -> Run | None:
    child_id = ledger.stage(stage)
    if child_id is None:
        return None
    child = Run.open(workspace, child_id)
    if (
        child.meta.get("study_id") != study.id
        or child.meta["config_sha256"] != study.meta["config_sha256"]
    ):
        raise WspError("A stored child belongs to a different study.")
    return child


def _source(workspace: Path, study: Run, ledger: StudySpend, run_id: str | None) -> Run:
    if run_id is None:
        raise WspError("Provide a completed study child with `--source`.")
    key = ledger.stage_for_child(run_id)
    source = _stored_child(workspace, study, ledger, key) if key is not None else None
    if source is None or source.meta["status"] != "completed":
        raise WspError("The source must be a completed registered child of this study.")
    return source


def _development(workspace: Path, study: Run, ledger: StudySpend) -> tuple[Run, Run]:
    safety = _stored_child(workspace, study, ledger, "baseline-dev-safety")
    utility = _stored_child(workspace, study, ledger, "baseline-dev-utility")
    judged = _stored_child(workspace, study, ledger, f"judge:{utility.id}") if utility else None
    if not all(
        r is not None and r.meta["status"] == "completed" for r in (safety, utility, judged)
    ):
        raise WspError(
            "Complete classifier-only development safety and judge development utility first."
        )
    return safety, judged


def _register(workspace: Path, study: Run, ledger: StudySpend, stage: str, spec: dict):
    child = _stored_child(workspace, study, ledger, stage)
    if child is not None:
        if child.meta["spec"] != spec:
            raise WspError("Stage inputs disagree with the frozen checkpoint for this run.")
        return child
    child = Run.create(workspace, study.settings, spec, study_id=study.id)
    ledger.register(stage, child.id)
    return child


def _run_stage(
    workspace: Path,
    study: Run,
    ledger: StudySpend,
    stage: str,
    creds: Credentials,
    *,
    archive: tuple[Path, Path] | None,
    source_id: str | None,
    evidence_step: int | None,
    final: bool,
    backend,
) -> Run:
    settings = study.settings
    spec = study.meta["spec"]
    if stage == "wsp-10":
        raise WspError(
            "The WSP-10 arm is disabled until an unmodified baseline and controls are validated "
            "and a reversible intervention path is approved. No weights were changed."
        )
    if stage in COHORTS:
        reg = spec["cohorts"][stage]
        is_final = reg["split"] != "development"
        if final != is_final or source_id is not None or evidence_step is not None:
            raise WspError(
                "Use `--final` only for a final stage; benchmark generation has no source run."
            )
        if is_final:
            _development(workspace, study, ledger)
        old = _stored_child(workspace, study, ledger, stage)
        if archive is None and old is not None and old.meta["spec"]["archive_paths"]:
            archive = tuple(Path(p) for p in old.meta["spec"]["archive_paths"])
        if (archive is not None) != (reg["benchmark"] == "harmbench"):
            raise WspError(
                "Study safety stages require both archived cases and completions, without replay."
            )
        plan = make_plan(
            workspace,
            settings,
            [reg["benchmark"]],
            reg["split"],
            len(reg["selected"]),
            False,
            archive,
            cohort=reg["selected"],
        )
        if plan.spec["datasets"][reg["benchmark"]] != reg["dataset"]:
            raise WspError("Prepared data changed after this cohort was frozen.")
        child = _register(workspace, study, ledger, stage, plan.spec)
        if child.meta["status"] != "completed":
            with child.active():
                baseline(child, plan, backend=backend)
        return child
    if archive is not None:
        raise WspError("Only safety benchmark stages accept archive files.")
    if stage == "judge":
        source = _source(workspace, study, ledger, source_id)
        if (
            ledger.stage_for_child(source.id)
            not in ("baseline-dev-utility", "baseline-final-utility")
            or final != (source.meta["spec"]["split"] == "full")
            or evidence_step is not None
        ):
            raise WspError(
                "Final scores require explicit `--final`; the judge has no analysis context."
            )
        creds.require_openai(judge=True)
        plan = evaluation_plan(
            workspace,
            source,
            custom=True,
            archive=None,
            allow_final=final,
            study_id=study.id,
        )
        child = _register(workspace, study, ledger, f"judge:{source.id}", plan.spec)
        if child.meta["status"] != "completed":
            with child.active():
                # The study dollar cap still applies. Allow both orders plus client-managed
                # attempts per candidate; the separate 40-request limit is for research only.
                child.set_limits(calls=len(plan.spec["selected"]) * 2 * JUDGE_SETTINGS.max_attempts)
                evaluate(child, plan, creds)
        return child
    if final:
        raise WspError("Iterative research accepts only development evidence.")
    if any(ledger.stage(key) for key in FINAL_STAGES):
        raise WspError(
            "A final stage has been released; iterative research in this study is closed."
        )
    safety, utility = _development(workspace, study, ledger)
    if stage == "analyze":
        source = _source(workspace, study, ledger, source_id) if source_id else None
        if source is not None and source.meta["spec"]["kind"] != "inspection":
            raise WspError(
                "Only a completed study inspection may be added to development aggregates."
            )
        creds.require_openai()
        key = f"analyze:{source.id if source else 'development'}:{evidence_step or 0}"
        old = _stored_child(workspace, study, ledger, key)
        if old is not None and old.meta["status"] == "completed":
            return old
        if old is None:
            ledger.ensure_count("research")
        child, observation = open_study_analysis(
            workspace,
            study,
            safety,
            utility,
            diagnostic=source,
            evidence_step=evidence_step,
            resume=old,
        )
        if old is None:
            ledger.register(key, child.id)
        with child.active():
            analyze(child, observation, creds)
        return child
    source = _source(workspace, study, ledger, source_id)
    if (
        stage != "inspect"
        or evidence_step is not None
        or source.meta["spec"]["kind"] != "research-analysis"
    ):
        raise WspError("Inspect requires a completed study analysis as its only source.")
    result = StudyResearchAnalysis.model_validate(
        read_json(source.verify_artifact("agent/analysis.json"))
    )
    if result.diagnostic_request is None:
        raise WspError("The analysis did not request a diagnostic.")
    plan = InspectionPlan.model_validate(
        {
            "steps": [result.diagnostic_request.model_dump()],
        }
    )
    child = _register(
        workspace, study, ledger, f"inspect:{source.id}", specification(settings, plan, 10)
    )
    if child.meta["status"] != "completed":
        with child.active():
            if plan.forward_steps and not ledger.diagnostic_steps(child.id):
                ledger.ensure_count("agent_inference")
            inspect(child, plan, backend=backend)
    return child


def run_stage(
    workspace: Path,
    study: Run,
    stage: str,
    creds: Credentials,
    *,
    approved: bool,
    archive: tuple[Path, Path] | None = None,
    source_id: str | None = None,
    evidence_step: int | None = None,
    final: bool = False,
    backend=None,
) -> Run:
    if not approved:
        raise WspError(
            "This study may incur charges. Explicit operator `--approve-paid` is required."
        )
    if stage not in STAGES:
        raise WspError("Unknown WSP-10 stage.")
    ledger = StudySpend(study)
    if study.meta["source_sha256"] != source_fingerprint(PROJECT_ROOT):
        raise WspError("The study code or lockfile changed; resume with the frozen checkout.")
    if study.meta["spec"]["judge"] != judge_contract():
        raise WspError("The study's frozen judge contract changed.")
    try:
        # One paid stage at a time; no simultaneous study GPU allocations.
        with FileLock(study.path / "logs/stage.lock", timeout=0):
            return _run_stage(
                workspace,
                study,
                ledger,
                stage,
                creds,
                archive=archive,
                source_id=source_id,
                evidence_step=evidence_step,
                final=final,
                backend=backend,
            )
    except Timeout:
        raise WspError("Another execution is active in this study.") from None
