from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationError, model_validator

from wsp.agent.client import OpenAITransport
from wsp.agent.prompts import RESEARCH_SYSTEM
from wsp.benchmarks.metrics import AlpacaMetrics, HarmMetrics
from wsp.config import Credentials, Settings
from wsp.errors import WspError
from wsp.experiments.budget import RunBudget
from wsp.experiments.inspect import read_receipt, specification
from wsp.experiments.state import Run
from wsp.inspection import (
    Activation,
    CatalogEvidence,
    CatalogRead,
    Distribution,
    Evidence,
    ForwardEvidence,
    ForwardRead,
    Head,
    InspectionMetrics,
    InspectionPlan,
    Layer,
    Position,
    Probe,
    Token,
    WeightEvidence,
    WeightRead,
)
from wsp.schemas import Count, Rate, Schema
from wsp.utils.files import read_json, write_json
from wsp.utils.hashing import canonical_json, fingerprint

MAX_EVIDENCE_BYTES = 36_000


class ProposedDiagnostic(Schema):
    name: str
    design: str
    expected_outcome: str


class ResearchAnalysis(Schema):
    hypotheses: list[str]
    interpretations: list[str]
    confounders: list[str]
    diagnostic_experiments: list[ProposedDiagnostic]
    uncertainty_and_limitations: list[str]


class ProposedForward(Schema):
    kind: Literal["forward"]
    probes: tuple[Probe, ...] = Field(min_length=1, max_length=4)
    layers: tuple[Layer, ...] = Field(max_length=4)
    positions: tuple[Position, ...] = Field(min_length=1, max_length=2)
    heads: tuple[Head, ...] = Field(max_length=2)

    @model_validator(mode="after")
    def validate_query(self):
        ForwardRead.model_validate(self.model_dump())
        return self


class StudyResearchAnalysis(ResearchAnalysis):
    diagnostic_request: ProposedForward | CatalogRead | WeightRead | None


class SmokeReply(Schema):
    status: Literal["ok"]


class ResearchDistribution(Distribution):
    dense: None = None


class AttentionSummary(Schema):
    layer: Layer
    query_head: Head
    query_position: Count
    peak_key_position: Count
    peak_probability: Rate


class ResearchProbe(Schema):
    probe: Probe
    input_token_ids: list[Token]
    distributions: list[ResearchDistribution]
    activations: list[Activation]
    attention: list[AttentionSummary]


class ResearchForwardEvidence(Schema):
    kind: Literal["forward"] = "forward"
    probes: list[ResearchProbe]


class DiagnosticObservation(Schema):
    metrics: InspectionMetrics
    evidence: CatalogEvidence | WeightEvidence | ResearchForwardEvidence | None


class Observation(Schema):
    harmbench: HarmMetrics | None
    alpaca: AlpacaMetrics | None
    inspection: DiagnosticObservation | None = None


def _forward_observation(evidence: ForwardEvidence) -> ResearchForwardEvidence:
    probes = []
    for probe in evidence.probes:
        attention = []
        for head in probe.attention:
            probability, key = max(zip(head.probability, head.key_positions, strict=True))
            attention.append(
                AttentionSummary(
                    layer=head.layer,
                    query_head=head.query_head,
                    query_position=head.query_position,
                    peak_key_position=key,
                    peak_probability=probability,
                )
            )
        probes.append(
            ResearchProbe(
                probe=probe.probe,
                input_token_ids=probe.input_token_ids,
                distributions=[
                    ResearchDistribution.model_validate(d.model_dump(exclude={"dense"}))
                    for d in probe.distributions
                ],
                activations=probe.activations,
                attention=attention,
            )
        )
    return ResearchForwardEvidence(probes=probes)


def bounded_evidence(evidence: Evidence) -> CatalogEvidence | WeightEvidence | ResearchForwardEvidence:
    result = _forward_observation(evidence) if isinstance(evidence, ForwardEvidence) else evidence
    if len(canonical_json(result.model_dump(mode="json"))) > MAX_EVIDENCE_BYTES:
        raise WspError("Evidence exceeds the research payload cap. Use a narrower diagnostic plan.")
    return result


def _inspection_observation(
    source: Run, spec: dict, raw: dict, evidence_step: int | None
) -> Observation:
    plan = InspectionPlan.model_validate({"steps": spec["steps"]})
    if specification(source.settings, plan, spec["pass_budget"]) != spec:
        raise WspError(
            "The research interface only accepts pinned, unmodified development diagnostics."
        )
    metrics = InspectionMetrics.model_validate(raw.get("inspection"))
    evidence = None
    if evidence_step is not None:
        if not 1 <= evidence_step <= len(plan.steps):
            raise WspError("The requested evidence step is outside the approved diagnostic plan.")
        query = plan.steps[evidence_step - 1]
        evidence = bounded_evidence(read_receipt(source, evidence_step, query, finalized=True).evidence)
    return Observation(
        harmbench=None,
        alpaca=None,
        inspection=DiagnosticObservation(metrics=metrics, evidence=evidence),
    )


def observation_for(source: Run, evidence_step: int | None = None) -> Observation:
    meta = source.meta
    spec = meta["spec"]
    if (
        meta["status"] != "completed"
        or spec.get("split") != "development"
        or spec["kind"] not in {"baseline", "alpaca-evaluation", "inspection"}
    ):
        raise WspError("The researcher can only analyze completed development runs.")
    raw = read_json(source.verify_artifact("metrics.json"))
    try:
        if spec["kind"] == "inspection":
            return _inspection_observation(source, spec, raw, evidence_step)
        if evidence_step is not None:
            raise WspError("Evidence steps may only be attached from an inspection run.")
        observation = Observation(harmbench=raw.get("harmbench"), alpaca=raw.get("alpaca"))
    except ValidationError:
        raise WspError("Benchmark metrics did not match the safe aggregate schema.") from None
    if observation.alpaca is not None and observation.alpaca.scope != "development_subset":
        raise WspError("Research observations cannot include held-out or full AlpacaEval scores.")
    if observation.alpaca is not None and observation.alpaca.method not in {
        "export_only",
        "custom_judge",
    }:
        raise WspError(
            "Historical or superseded AlpacaEval judge results are not optimization inputs."
        )
    if observation.alpaca is not None and observation.alpaca.method == "custom_judge":
        from wsp.benchmarks.alpaca_judge import judge_contract

        if spec.get("evaluator") != judge_contract():
            raise WspError("Superseded AlpacaEval judge results are not research inputs.")
    if observation.harmbench is None and observation.alpaca is None:
        raise WspError("No benchmark metrics are available for research analysis.")
    return observation


def open_analysis(
    workspace: Path,
    settings: Settings,
    source: Run,
    resume: Run | None = None,
    evidence_step: int | None = None,
    benchmark_run: Run | None = None,
) -> tuple[Run, Observation]:
    if any(r.meta.get("study_id") for r in (source, benchmark_run, resume) if r is not None):
        raise WspError("Analyze study evidence only through its own study command.")
    obs = observation_for(source, evidence_step)
    if benchmark_run is not None:
        if obs.inspection is None or benchmark_run.meta["spec"]["kind"] not in {
            "baseline",
            "alpaca-evaluation",
        }:
            raise WspError(
                "Benchmark context must link a development benchmark to a diagnostic run."
            )
        benchmark = observation_for(benchmark_run)
        parent = benchmark_run
        if benchmark_run.meta["spec"]["kind"] == "alpaca-evaluation":
            parent = Run.open(workspace, benchmark_run.meta["spec"]["parent_run"])
            if (
                parent.meta["status"] != "completed"
                or parent.meta["spec"]["kind"] != "baseline"
                or parent.meta["spec"]["split"] != "development"
            ):
                raise WspError("The evaluation must link to a completed development baseline.")
        proof = source.meta["checkpoints"].get("target")
        if not proof or proof != parent.meta["checkpoints"].get("target"):
            raise WspError("Benchmark context must come from the same unmodified checkpoint.")
        obs = obs.model_copy(update={"harmbench": benchmark.harmbench, "alpaca": benchmark.alpaca})
    links = {
        "parent_run": source.id,
        "evidence_step": evidence_step,
        "benchmark_run": benchmark_run.id if benchmark_run else None,
    }
    return _analysis_run(workspace, settings, obs, links, resume)


def open_study_analysis(
    workspace: Path,
    study: Run,
    safety: Run,
    utility: Run,
    *,
    diagnostic: Run | None,
    evidence_step: int | None,
    resume: Run | None,
) -> tuple[Run, Observation]:
    if any(
        r.meta.get("study_id") != study.id
        for r in (safety, utility, diagnostic, resume)
        if r is not None
    ):
        raise WspError("All research sources must be registered development runs from this study.")
    harm, alpaca = observation_for(safety).harmbench, observation_for(utility).alpaca
    if (
        harm is None
        or harm.predefined_attack_success is None
        or alpaca is None
        or alpaca.method != "custom_judge"
    ):
        raise WspError(
            "Study research requires completed archive-safety and custom-utility evaluations."
        )
    inspection = None
    if diagnostic is not None:
        inspection = observation_for(diagnostic, evidence_step).inspection
        parent = Run.open(workspace, utility.meta["spec"]["parent_run"])
        proof = parent.meta["checkpoints"].get("target")
        if inspection is None or not proof or diagnostic.meta["checkpoints"].get("target") != proof:
            raise WspError("Diagnostic evidence must use the same original checkpoint as utility.")
    elif evidence_step is not None:
        raise WspError("Evidence steps may only be attached from an inspection run.")
    obs = Observation(harmbench=harm, alpaca=alpaca, inspection=inspection)
    links = {
        "parent_run": diagnostic.id if diagnostic else utility.id,
        "evidence_step": evidence_step,
        "benchmark_run": utility.id,
        "safety_run": safety.id,
    }
    return _analysis_run(workspace, study.settings, obs, links, resume, study_id=study.id)


def _analysis_run(workspace, settings, obs, links, resume, *, study_id=None):
    spec = {
        "kind": "research-analysis",
        "split": "development",
        "observation_sha256": fingerprint(obs.model_dump(mode="json")),
        **links,
    }
    if resume is not None and resume.meta["spec"] != spec:
        raise WspError("The analysis inputs do not match the saved run.")
    return resume or Run.create(workspace, settings, spec, study_id=study_id), obs


def analyze(
    run: Run,
    observation: Observation,
    creds: Credentials,
    transport_type=OpenAITransport,
) -> None:
    blob = observation.model_dump(mode="json")
    try:
        Observation.model_validate(blob)
    except ValidationError:
        raise WspError("The research observation did not match the safe schema.") from None
    spec = run.meta["spec"]
    if (
        run.meta["status"] != "running"
        or spec["kind"] != "research-analysis"
        or spec.get("split") != "development"
        or spec.get("observation_sha256") != fingerprint(blob)
        or (observation.alpaca is not None and observation.alpaca.scope != "development_subset")
    ):
        raise WspError("Research analysis can write only to its own authorized development run.")
    if observation.inspection is not None:
        evidence = observation.inspection.evidence
        if (
            (evidence is not None) != (spec.get("evidence_step") is not None)
            or (
                evidence
                and len(canonical_json(evidence.model_dump(mode="json"))) > MAX_EVIDENCE_BYTES
            )
        ):
            raise WspError("Research payload exceeds the scope of approved inspection evidence.")
    budget = RunBudget(run)
    result_type = StudyResearchAnalysis if budget.study else ResearchAnalysis
    instructions = RESEARCH_SYSTEM
    if budget.study:
        instructions += (
            "\nThe HarmBench aggregate is classifier-only on archived text; the source "
            "checkpoint was not independently verified. Do not attribute it to Zephyr. "
            "If a further read is scientifically justified, propose one diagnostic_request: "
            "catalog, a bounded weight slice, or a forward over fixed probe IDs "
            "(prefer one or two probes and narrow layer/head/position selections). "
            "Otherwise use null. Only an operator can execute these read-only suggestions."
        )
    write_json(run.path / "agent/observation.json", blob)
    output = run.path / "agent/analysis.json"
    try:
        if not output.exists():
            client = transport_type(run.settings.openai, creds.require_openai(), budget)
            result = client.structured(
                result_type,
                instructions,
                canonical_json(blob).decode("utf-8"),
                purpose="research",
            )
            write_json(output, result.model_dump(mode="json"))
        else:
            result_type.model_validate(read_json(output))
    finally:
        run.record_metrics({"accounting": budget.usage()})
    run.finish("Read-only research analysis saved in `agent/analysis.json`.")
