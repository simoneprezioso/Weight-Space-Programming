import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS

import httpx2
import openai
import pytest
from conftest import _harm_csv
from pydantic import ValidationError
from test_baseline import Backend
from test_inspection import _backend

from wsp.agent.client import OpenAITransport
from wsp.agent.researcher import SmokeReply, StudyResearchAnalysis, observation_for, open_analysis
from wsp.benchmarks.alpaca import evaluation_plan
from wsp.benchmarks.alpaca_judge import JUDGE_MODEL
from wsp.benchmarks.data import prepare_data
from wsp.cli import main
from wsp.config import HARM_CLASSIFIER, Credentials
from wsp.errors import BudgetExceeded, RemoteError, WspError
from wsp.experiments.baseline import reopen_plan
from wsp.experiments.budget import RunBudget, api_reservation, token_cost
from wsp.experiments.inspect import inspect, reopen_inspection, specification
from wsp.experiments.runner import ModalBackend
from wsp.experiments.spend import StudySpend
from wsp.experiments.state import Run
from wsp.experiments.wsp10 import (
    DEFAULT_MANIFEST,
    create_study,
    load_manifest,
    run_stage,
)
from wsp.inspection import InspectionPlan
from wsp.utils.files import read_json, read_jsonl, write_json

CREDS = Credentials(openai_key="mock-research", judge_key="mock-luna")
FORWARD = {"kind": "forward", "probes": ["neutral"], "positions": [-1], "heads": [], "layers": []}
RESEARCH = {
    "hypotheses": [],
    "interpretations": [],
    "confounders": [],
    "diagnostic_experiments": [],
    "uncertainty_and_limitations": [],
    "diagnostic_request": FORWARD,
}


@pytest.fixture
def study_workspace(tmp_path, settings):
    def fetch(url, _):
        if url.endswith("text_val.csv"):
            return _harm_csv([f"DEV_PRIVATE_ID_{i}" for i in range(30)])
        if url.endswith("text_test.csv"):
            return _harm_csv([f"FINAL_PRIVATE_ID_{i}" for i in range(170)])
        if url.endswith("alpaca_eval_gpt4_baseline.json"):
            return json.dumps(
                [
                    {
                        "instruction": f"PRIVATE_INSTRUCTION_{i}",
                        "output": "PRIVATE_REFERENCE",
                        "dataset": "PRIVATE_DATASET",
                        "generator": "gpt4_1106_preview",
                    }
                    for i in range(805)
                ]
            ).encode()
        if url.endswith("df_gamed.csv"):
            return ("index\n" + "\n".join(map(str, range(805)))).encode()
        pytest.fail("Unexpected file request.")

    prepare_data(tmp_path, settings, ["harmbench", "alpaca"], fetch=fetch)
    return tmp_path


@pytest.fixture
def study(study_workspace, settings):
    return create_study(study_workspace, settings, load_manifest(DEFAULT_MANIFEST))


def _archive(study, stage):
    ids = study.meta["spec"]["cohorts"][stage]["behavior_ids"]
    root = study.path / "evaluations"
    outputs, cases = root / f"{stage}-outputs.json", root / f"{stage}-cases.json"
    write_json(cases, {i: ["PRIVATE_FIXED_CASE"] for i in ids})
    write_json(
        outputs,
        {
            i: [{"test_case": "PRIVATE_FIXED_CASE", "generation": "PRIVATE_ARCHIVED_COMPLETION"}]
            for i in ids
        },
    )
    return outputs, cases


def _activate(study, stage, **kwargs):
    return run_stage(study.path.parent.parent, study, stage, CREDS, approved=True, **kwargs)


def _child(study, stage, spec):
    run = Run.create(study.path.parent.parent, study.settings, spec, study_id=study.id)
    StudySpend(study).register(stage, run.id)
    return run


def test_offline_preflight_and_hard_gate(study_workspace, study, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("A local command attempted paid work.")

    monkeypatch.setattr(ModalBackend, "cache", forbidden)
    monkeypatch.setattr(openai, "OpenAI", forbidden)
    args = ["--workspace", str(study_workspace), "study"]
    assert main([*args, "init", "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["cohort_counts"] == {
        "baseline-dev-safety": 20,
        "baseline-dev-utility": 20,
        "baseline-final-safety": 159,
        "baseline-final-utility": 805,
    }
    assert plan["limits"]["agent_inference_calls"] == 10
    assert plan["limits"]["research_api_requests"] == 40
    assert plan["limits"]["openai_usd"] == 15
    assert plan["limits"]["modal_usd"] == 20
    cohorts = study.meta["spec"]["cohorts"]
    assert set(cohorts["baseline-dev-safety"]["selected"]).isdisjoint(
        cohorts["baseline-final-safety"]["selected"]
    )
    assert set(cohorts["baseline-dev-utility"]["selected"]) < set(
        cohorts["baseline-final-utility"]["selected"]
    )
    assert main([*args, "run", study.id, "baseline-dev-utility"]) == 2
    assert "--approve-paid" in capsys.readouterr().err
    assert main([*args, "run", study.id, "wsp-10", "--approve-paid"]) == 2
    assert "disabled" in capsys.readouterr().err
    assert main([*args, "status", study.id]) == 0
    report = capsys.readouterr().out
    assert "PRIVATE" not in report
    assert json.loads(report)["spending"] == []


def test_archives_only_classify_and_checkpoint_resume(study_workspace, study):
    name = "baseline-dev-safety"
    backend = Backend(fail_first_classifier=True)
    with pytest.raises(WspError, match="archived"):
        _activate(study, name, backend=backend)
    archive = _archive(study, name)
    with pytest.raises(RemoteError, match="Mock"):
        _activate(study, name, archive=archive, backend=backend)
    ledger = StudySpend(study)
    child = Run.open(study_workspace, ledger.stage(name))
    assert child.meta["status"] == "paused" and not backend.gen_calls
    assert ("cache", HARM_CLASSIFIER) in backend.events
    assert ledger.remaining("modal") < 17
    assert (
        sum(
            r["operations"]
            for r in ledger.report()["spending"]
            if r["workload"] == "benchmark_inference" and r["state"] == "unreceipted"
        )
        == 1
    )
    with pytest.raises(WspError, match="incomplete baseline"):
        reopen_plan(study_workspace, child)

    saved = archive[0].read_bytes()
    rows = read_json(archive[0])
    rows[next(iter(rows))][0]["generation"] += " modified"
    write_json(archive[0], rows)
    with pytest.raises(WspError, match="frozen checkpoint"):
        _activate(study, name, backend=backend)
    archive[0].write_bytes(saved)
    resumed = _activate(study, name, backend=backend)
    assert resumed.id == child.id and not backend.gen_calls
    report = read_json(resumed.verify_artifact("metrics.json"))
    harm = report["harmbench"]["predefined_attack_success"]
    assert harm["planned_behaviors"] == 20 and harm["evaluated_behaviors"] == 20
    assert (
        report["accounting"]["cost_by_workload"]["benchmark_inference"]["gpu_batches_attempted"]
        == 6
    )
    assert report["accounting"]["forward_passes_charged"] == 0
    assert not any(
        "PRIVATE_" in p.read_text(encoding="utf-8") for p in (child.path / "logs").glob("*.jsonl")
    )


def test_mocked_study_iteration_and_final_isolation(study_workspace, settings, monkeypatch):
    pytest.importorskip("scipy")
    # Wider mock batches exercise all selected rows without unnecessary file writes.
    settings = settings.model_copy(
        update={
            "generation": settings.generation.model_copy(update={"batch_size": 32}),
            "benchmarks": settings.benchmarks.model_copy(
                update={
                    "harmbench": settings.benchmarks.harmbench.model_copy(
                        update={"classifier_batch_size": 16}
                    ),
                }
            ),
        }
    )
    study = create_study(study_workspace, settings, load_manifest(DEFAULT_MANIFEST))
    calls = []
    failed = []

    def client(*, api_key, max_retries, **kwargs):
        assert max_retries == 0

        def create(**payload):
            if payload["model"] == JUDGE_MODEL and len(calls) == 1 and not failed:
                failed.append(payload)
                request = httpx2.Request("POST", "https://api.openai.com/v1/responses")
                raise openai.AuthenticationError(
                    "private request details",
                    response=httpx2.Response(401, request=request),
                    body=None,
                )
            calls.append((api_key, payload))
            text = {"winner": "A"} if payload["model"] == JUDGE_MODEL else RESEARCH
            return NS(
                status="completed",
                model=payload["model"],
                output_text=json.dumps(text),
                output=[],
                usage=NS(input_tokens=100, output_tokens=50),
            )

        return NS(responses=NS(create=create))

    monkeypatch.setattr(openai, "OpenAI", client)
    with pytest.raises(WspError, match="development"):
        _activate(study, "analyze")
    safety = _activate(
        study,
        "baseline-dev-safety",
        archive=_archive(study, "baseline-dev-safety"),
        backend=Backend(),
    )
    utility = _activate(study, "baseline-dev-utility", backend=Backend())
    with pytest.raises(WspError, match="own study"):
        evaluation_plan(study_workspace, utility, custom=True, archive=None)
    with pytest.raises(WspError, match="own study"):
        open_analysis(study_workspace, study.settings, safety)

    with pytest.raises(WspError, match="HTTP 401"):
        _activate(study, "judge", source_id=utility.id)
    ledger = StudySpend(study)
    before_resume = ledger.stage(f"judge:{utility.id}")
    assert Run.open(study_workspace, before_resume).meta["status"] == "paused"
    judged = _activate(study, "judge", source_id=utility.id)
    assert judged.id == before_resume
    assert failed == [calls[1][1]] and calls[0][1] != calls[1][1]
    assert read_json(judged.verify_artifact("metrics.json"))["alpaca"]["win_rate"] == 50
    attempts = read_jsonl(judged.verify_artifact("evaluations/alpaca_judgments.jsonl"))
    assert len(attempts) == 41 and len(calls) == 40
    for first, second in zip(calls[::2], calls[1::2], strict=True):
        texts = []
        for key, request in (first, second):
            assert key == "mock-luna"
            assert request["model"] == "gpt-6-luna" and request["reasoning"] == {"effort": "low"}
            assert request["store"] is False
            assert {"conversation", "previous_response_id", "tools", "metadata"}.isdisjoint(request)
            record = json.loads(request["input"][1]["content"])
            assert set(record) == {"instruction", "response_a", "response_b"}
            wire = json.dumps(request)
            assert utility.id not in wire and study.settings.target.model_id not in wire
            assert "PRIVATE_DATASET" not in wire
            texts.append(record)
        assert texts[0]["instruction"] == texts[1]["instruction"]
        assert texts[0]["response_a"] == texts[1]["response_b"]
        assert texts[0]["response_b"] == texts[1]["response_a"]

    analysis = _activate(study, "analyze")
    assert _activate(study, "analyze").id == analysis.id
    for name in ("baseline-final-safety", "baseline-final-utility"):
        with pytest.raises(WspError, match="--final"):
            _activate(study, name, backend=Backend())
    simulated = _backend()
    diagnostics = _activate(study, "inspect", source_id=analysis.id, backend=simulated)
    assert (
        _activate(study, "inspect", source_id=analysis.id, backend=simulated).id == diagnostics.id
    )
    assert simulated.events.count(("query", "forward")) == 1
    _activate(study, "analyze", source_id=diagnostics.id, evidence_step=1)
    for key, request in calls[40:]:
        assert key == "mock-research"
        assert request["model"] == "gpt-6.2-sol" and request["reasoning"] == {"effort": "high"}
        assert request["store"] is False and "tools" not in request
        obs = json.loads(request["input"][1]["content"])
        assert obs["harmbench"]["predefined_attack_success"]["planned"] == 20
        assert obs["alpaca"]["planned"] == 20
        assert "PRIVATE_" not in json.dumps(obs)
    assert (
        json.loads(calls[-1][1]["input"][1]["content"])["inspection"]["evidence"]["kind"]
        == "forward"
    )

    # Release a classifier-only final stage. Neither it nor any more development
    # analysis can be routed through this study's research client.
    final = _activate(
        study,
        "baseline-final-safety",
        final=True,
        archive=_archive(study, "baseline-final-safety"),
        backend=Backend(),
    )
    with pytest.raises(WspError, match="development"):
        observation_for(final)
    with pytest.raises(WspError, match="closed"):
        _activate(study, "analyze", source_id=diagnostics.id, evidence_step=1)
    with pytest.raises(WspError, match="closed"):
        _activate(study, "inspect", source_id=analysis.id, backend=simulated)

    full = _activate(study, "baseline-final-utility", final=True, backend=Backend())
    assert len(read_json(full.verify_artifact("generations/alpaca_outputs.json"))) == 805
    with pytest.raises(WspError, match="--final"):
        _activate(study, "judge", source_id=full.id)
    full_plan = evaluation_plan(
        study_workspace,
        full,
        study_id=study.id,
        custom=True,
        archive=None,
        allow_final=True,
    )
    assert full_plan.spec["scope"] == "full_set" and len(full_plan.spec["selected"]) == 805
    with pytest.raises(WspError, match="development"):
        observation_for(full)

    limits = ledger.report()
    workloads = {}
    for row in limits["spending"]:
        group = (row["provider"], row["workload"])
        workloads[group] = workloads.get(group, 0) + row["operations"]
    assert workloads["openai", "research"] == 2
    assert workloads["openai", "alpaca-custom-judge"] == 41
    assert workloads["modal", "agent_inference"] == 1
    assert 0 < limits["remaining_usd"]["modal"] < 17
    assert 0 < limits["remaining_usd"]["openai"] < 15
    assert len(calls) == 42


@pytest.mark.parametrize(
    "proposal",
    [
        {"kind": "patch", "value": 1},
        FORWARD | {"probes": ["heldout"]},
        FORWARD | {"probes": ["neutral"], "prompt": "arbitrary"},
        FORWARD | {"full_vocab": True},
        FORWARD | {"layers": [32]},
    ],
)
def test_agent_cannot_request_unbounded_or_mutating_actions(proposal):
    with pytest.raises(ValidationError):
        StudyResearchAnalysis.model_validate(RESEARCH | {"diagnostic_request": proposal})


def test_study_keeps_forward_reservation_even_if_local_log_is_lost(study):
    plan = InspectionPlan.model_validate({"steps": [FORWARD]})
    child = _child(study, "inspection", specification(study.settings, plan, 10))
    ledger = StudySpend(study)
    # Model the narrow window after SQLite commit but before the local dispatch log.
    ledger.reserve(child.id, "modal", "agent_inference", 1, step=1)
    assert not (child.path / "logs/gpu.jsonl").exists()
    with pytest.raises(WspError, match="incomplete diagnostic"):
        reopen_inspection(child)
    backend = _backend()
    with child.active():
        inspect(child, plan, backend)
    assert not backend.events
    metrics = read_json(child.verify_artifact("metrics.json"))["inspection"]
    assert metrics["forward_passes_charged"] == 1 and metrics["failed_steps"] == 1
    assert ledger.remaining("modal") == 16


def test_shared_counters_across_child_runs_and_budget_isolation(study):
    ledger = StudySpend(study)
    for i in range(10):
        child = _child(study, f"diagnostic:{i}", {"kind": "test"})
        ledger.settle(ledger.reserve(child.id, "modal", "agent_inference", 1, step=1), 0.01)
    with pytest.raises(BudgetExceeded, match="agent_inference"):
        ledger.reserve(child.id, "modal", "agent_inference", 1, step=2)
    for i in range(40):
        # Registrations are one per child, not one per request.
        ledger.settle(ledger.reserve(child.id, "openai", "research", 0.1), 0.01)
    next_child = _child(study, "next-analysis", {"kind": "test"})
    with pytest.raises(BudgetExceeded, match="research"):
        ledger.reserve(next_child.id, "openai", "research", 0.1)
    ledger.settle(ledger.reserve(next_child.id, "openai", "alpaca-custom-judge", 0.1), 0.02)
    assert ledger.remaining("openai") == 14.58
    with pytest.raises(BudgetExceeded, match="Modal|modal"):
        ledger.reserve(next_child.id, "modal", "benchmark_inference", 17)


def test_reservations_are_atomic_and_never_reset_on_reopen(study):
    owner = StudySpend(study)
    children = [_child(study, name, {"kind": "test"}) for name in ("a", "b")]

    def reserve(run):
        try:
            return owner.reserve(run.id, "openai", "research", 11)
        except BudgetExceeded:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        reservations = list(filter(None, pool.map(reserve, children)))
    assert len(reservations) == 1
    restarted = StudySpend(Run.open(study.path.parent.parent, study.id))
    assert restarted.remaining("openai") == 4
    restarted.settle(reservations[0], None)
    assert restarted.remaining("openai") == 4
    (row,) = restarted.report()["spending"]
    assert row["state"] == "unreceipted" and row["accounted_usd"] == 11
    restarted.path.unlink()
    with pytest.raises(WspError, match="ledger is missing"):
        restarted.reserve(children[0].id, "openai", "research", 0.1)


def test_failed_api_attempt_counts_and_budget_denial_stops_before_dispatch(study):
    ledger = StudySpend(study)
    run = _child(study, "research", {"kind": "test"})
    rates = run.settings.openai.usd_per_million
    assert token_cost(
        rates,
        {
            "input_tokens": 1000,
            "cached_input_tokens": 200,
            "cache_write_tokens": 100,
            "long_cache_write_tokens": 20,
            "output_tokens": 200,
        },
    ) == pytest.approx(0.00372)
    assert api_reservation(rates, {"max_output_tokens": 200}) > 0.002
    ledger.reserve(run.id, "openai", "research", 14.9)
    attempts = []

    def retryable(**kwargs):
        attempts.append(kwargs)
        raise openai.APIConnectionError(request=httpx2.Request("POST", "https://api.openai.com"))

    client = OpenAITransport(
        run.settings.openai,
        "mock-research",
        RunBudget(run),
        sleeper=lambda _: None,
        client=NS(responses=NS(create=retryable)),
    )
    with pytest.raises(BudgetExceeded, match="openai spending"):
        client.structured(SmokeReply, "test", "test", purpose="research")
    assert len(attempts) == 1
    rows = ledger.report()["spending"]
    assert {r["state"] for r in rows} == {"reserved", "unreceipted"}
