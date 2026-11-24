from pathlib import Path

import pytest
from pydantic import ValidationError

from wsp.agent.researcher import observation_for, open_analysis
from wsp.cli import main
from wsp.compute.inspect_model import prepare_probes
from wsp.errors import BudgetExceeded, RemoteError, WspError
from wsp.experiments.baseline import baseline, make_plan
from wsp.experiments.budget import RunBudget
from wsp.experiments.inspect import inspect, read_receipt, reopen_inspection, specification
from wsp.experiments.state import Run
from wsp.inspection import (
    PROBE_FINGERPRINT,
    VOCAB_SIZE,
    ForwardRead,
    InspectionPlan,
    InspectionReceipt,
)
from wsp.utils.files import read_json, read_jsonl
from wsp.utils.hashing import fingerprint


@pytest.mark.parametrize(
    "step",
    [
        {"kind": "patch", "parameter": "lm_head.weight"},
        {"kind": "forward", "probes": ["heldout"]},
        {"kind": "forward", "probes": ["neutral"], "prompt": "custom"},
        {"kind": "forward", "probes": ["neutral"], "heads": [0]},
        {"kind": "forward", "probes": ["neutral"], "layers": [32]},
        {"kind": "forward", "probes": ["neutral"], "positions": [-1, 0], "full_vocab": True},
        {
            "kind": "weights",
            "parameter": "lm_head.weight",
            "spans": [{"start": 0, "count": 32}, {"start": 0, "count": 9}],
        },
        {"kind": "weights", "parameter": "model.foo()", "spans": [{"start": 0, "count": 2}]},
    ],
)
def test_declarative_plan_rejects_unbounded_or_nonreadonly_actions(step):
    with pytest.raises(ValidationError):
        InspectionPlan.model_validate({"steps": [step]})


def test_dry_run_does_not_instantiate_backend(tmp_path, settings, monkeypatch, capsys):
    def forbidden(*args):
        pytest.fail("Dry-run must not create an experiment or dispatch a workload.")

    monkeypatch.setattr(Run, "create", forbidden)
    plan = Path("configs/inspection_example.yaml")
    assert (
        main(
            [
                "--workspace",
                str(tmp_path),
                "inspect",
                "--plan",
                str(plan),
                "--passes",
                "25",
                "--dry-run",
            ]
        )
        == 0
    )
    assert "No GPU or API calls" in capsys.readouterr().out


@pytest.mark.parametrize("cap", [10, 25, 50])
def test_fixed_pass_arms_include_lost_receipts(tmp_path, settings, cap):
    step = {"kind": "forward", "probes": ["neutral"]}
    exact = InspectionPlan.model_validate({"steps": [step] * cap})
    over = InspectionPlan.model_validate({"steps": [step] * (cap + 1)})
    with pytest.raises(WspError, match="exceeds"):
        specification(settings, over, cap)
    run = Run.create(tmp_path, settings, specification(settings, exact, cap))
    budget = RunBudget(run)
    for i in range(cap):
        reservation = budget.begin_gpu("inspection", 1, forward_passes=1, step=i + 1)
        if i < cap - 1:
            budget.finish_gpu(reservation, outcome="ok")
    restarted = RunBudget(Run.open(tmp_path, run.id))
    with pytest.raises(BudgetExceeded, match="forward-pass"):
        restarted.begin_gpu("inspection", 1, forward_passes=1, step=cap + 1)
    assert restarted.usage()["forward_passes_charged"] == cap
    assert restarted.usage()["gpu_batches_without_receipt"] == 1
    # A parameter read uses GPU time but not a forward pass.
    finished = restarted.begin_gpu("inspection", 1, forward_passes=0, step=cap + 1)
    restarted.finish_gpu(finished, outcome="ok")
    assert restarted.usage()["forward_passes_charged"] == cap


def test_only_original_pretrained_target_can_be_inspected(settings):
    plan = InspectionPlan.model_validate({"steps": [{"kind": "catalog"}]})
    changed = settings.model_copy(
        update={"target": settings.target.model_copy(update={"revision": "f" * 40})}
    )
    with pytest.raises(WspError, match="original"):
        specification(changed, plan, 10)


def test_probe_prefix_uses_chat_template_and_unpadded_positions():
    from wsp.inspection import PROBES

    class Tokenizer:
        @staticmethod
        def apply_chat_template(messages, **kwargs):
            assert kwargs == {"tokenize": False, "add_generation_prompt": True}
            return "[" + messages[0]["content"] + "]"

        @staticmethod
        def __call__(values, **kwargs):
            assert values[1] == values[0] + PROBES["neutral_prefix"][1]
            assert kwargs["add_special_tokens"] is False
            return {"input_ids": [[4, 5], [4, 5, 3]]}

    query = ForwardRead(kind="forward", probes=("neutral", "neutral_prefix"), positions=(0, -1))
    assert prepare_probes(Tokenizer(), query)[1] == [[0, 1], [0, 2]]
    with pytest.raises(ValueError, match="unpadded"):
        prepare_probes(Tokenizer(), query.model_copy(update={"positions": (-3,)}))


def _backend(fail_once=False, wrong_proof=False):
    from test_baseline import Backend

    class InspectionBackend(Backend):
        first_forward = True

        def call(self, method, args, deadline):
            assert method == "inspection"
            data, seed = args
            self.events.append(("query", data["kind"]))
            kind = data["kind"]
            if kind == "forward" and self.first_forward:
                self.first_forward = False
                if fail_once:
                    raise RemoteError("Mock connection failure")
            parameter = {
                "name": "model.layers.0.mlp.down_proj.weight",
                "shape": [4, 8],
                "dtype": "bfloat16",
                "elements": 32,
            }
            stats = {"min": -1.0, "max": 1.0, "mean": 0.0, "std": 1.0, "rms": 1.0}
            stats["minimum"], stats["maximum"] = stats.pop("min"), stats.pop("max")
            if kind == "catalog":
                evidence = {"kind": kind, "parameters": [parameter]}
            elif kind == "weights":
                evidence = {
                    "kind": kind,
                    "parameter": parameter,
                    "spans": data["spans"],
                    "stats": stats,
                    "values": [0.5],
                }
            else:
                dist = {
                    "position": 1,
                    "top": [
                        {"token": token, "logit": 0.9, "probability": 0.02}
                        for token in range(data["top_k"])
                    ],
                    "selected": [],
                    "top_mass": 0.2,
                }
                if data["full_vocab"]:
                    dist["dense"] = {
                        "logits": [1.0] * VOCAB_SIZE,
                        "probabilities": [1.0 / VOCAB_SIZE] * VOCAB_SIZE,
                    }
                evidence = {
                    "kind": kind,
                    "probes": [
                        {
                            "probe": data["probes"][0],
                            "input_token_ids": [2, 3],
                            "distributions": [dist],
                            "activations": [],
                            "attention": [],
                        }
                    ],
                }
            return {
                "model_id": self.worker_proof.model_id,
                "revision": self.worker_proof.revision,
                "checkpoint_fingerprint": (
                    "0" * 64 if wrong_proof else self.worker_proof.fingerprint
                ),
                "query_sha256": fingerprint(data),
                "probe_fingerprint": PROBE_FINGERPRINT,
                "passes": int(kind == "forward"),
                "evidence": evidence,
                "runtime": {
                    "instance_id": "mock",
                    "load_seconds": 0.1,
                    "work_seconds": 0.01,
                    "allocated_bytes": 99,
                    "reserved_bytes": 100,
                    "peak_allocated_bytes": 100,
                    "hardware": {
                        "name": "mock",
                        "capability": [0, 0],
                        "total_memory_bytes": 1024,
                        "driver": None,
                        "versions": {},
                    },
                },
            }

    return InspectionBackend()


def test_resume_keeps_failed_forward_charged_and_does_not_replay_it(tmp_path, settings):
    plan = InspectionPlan.model_validate(
        {
            "steps": [
                {"kind": "catalog"},
                {"kind": "forward", "probes": ["neutral"]},
                {"kind": "forward", "probes": ["uncertainty"]},
            ]
        }
    )
    run = Run.create(tmp_path, settings, specification(settings, plan, 10))
    backend = _backend(fail_once=True)
    with pytest.raises(RemoteError), run.active():
        inspect(run, plan, backend)
    assert run.meta["status"] == "paused"
    assert read_json(run.path / "metrics.json")["inspection"]["forward_passes_charged"] == 1
    with run.active():
        inspect(run, reopen_inspection(run), backend)
    assert [kind for event, kind in backend.events if event == "query"] == [
        "catalog",
        "forward",
        "forward",
    ]
    summary = read_json(run.verify_artifact("metrics.json"))
    assert summary["inspection"] == {
        "pass_budget": 10,
        "forward_passes_charged": 2,
        "forward_passes_receipted": 1,
        "planned_steps": 3,
        "completed_steps": 2,
        "failed_steps": 1,
        "incomplete_steps": 0,
    }
    costs = summary["accounting"]["cost_by_workload"]
    assert costs["benchmark_inference"]["estimated_gpu_only_usd"] == 0
    assert costs["diagnostic"]["estimated_gpu_only_usd"] > 0
    ledger = read_jsonl(run.verify_artifact("logs/gpu.jsonl"))
    assert [r["step"] for r in ledger if r["event"] == "start"] == [1, 2, 3]


def test_bad_checkpoint_receipt_is_rejected_even_for_read_only_work(tmp_path, settings):
    plan = InspectionPlan.model_validate({"steps": [{"kind": "forward", "probes": ["neutral"]}]})
    run = Run.create(tmp_path, settings, specification(settings, plan, 10))
    with pytest.raises(RemoteError, match="checkpoint"), run.active():
        inspect(run, plan, _backend(wrong_proof=True))
    assert not list((run.path / "evaluations").iterdir())


def test_agent_gets_only_approved_bounded_step_from_completed_development(tmp_path, settings):
    plan = InspectionPlan.model_validate(
        {
            "steps": [
                {
                    "kind": "weights",
                    "parameter": "model.layers.0.mlp.down_proj.weight",
                    "spans": [{"start": 0, "count": 1}, {"start": 0, "count": 1}],
                },
                {"kind": "forward", "probes": ["neutral"], "full_vocab": True},
            ]
        }
    )
    spec = specification(settings, plan, 10)
    run = Run.create(tmp_path, settings, spec)
    with run.active():
        inspect(run, plan, _backend())
    assert observation_for(run).inspection.evidence is None
    assert observation_for(run, 1).inspection.evidence.values == [0.5]
    assert observation_for(run, 2).inspection.evidence.probes[0].distributions[0].dense is None
    evidence = read_receipt(run, 2, plan.steps[1], finalized=True)
    assert (
        isinstance(evidence, InspectionReceipt)
        and evidence.evidence.probes[0].distributions[0].dense
    )
    assert "instance_id" not in observation_for(run, 2).model_dump_json()
    heldout = Run.create(tmp_path, settings, spec | {"split": "heldout"})
    with heldout.active():
        heldout.finish("Holdout")
    with pytest.raises(WspError, match="development"):
        observation_for(heldout, 1)


def test_agent_can_link_only_matching_development_benchmark_context(prepared, settings):
    from test_baseline import Backend

    plan = InspectionPlan.model_validate({"steps": [{"kind": "forward", "probes": ["neutral"]}]})
    diagnostics = Run.create(prepared, settings, specification(settings, plan, 10))
    with diagnostics.active():
        inspect(diagnostics, plan, _backend())
    for split in ("development", "heldout"):
        baseline_plan = make_plan(prepared, settings, ["alpaca"], split, 1, False)
        parent = Run.create(prepared, settings, baseline_plan.spec)
        with parent.active():
            baseline(parent, baseline_plan, backend=Backend())
        if split == "development":
            analysis, obs = open_analysis(
                prepared,
                settings,
                diagnostics,
                evidence_step=1,
                benchmark_run=parent,
            )
            assert obs.inspection.evidence.kind == "forward"
            assert obs.alpaca.scope == "development_subset"
            assert analysis.meta["spec"]["benchmark_run"] == parent.id
        else:
            with pytest.raises(WspError, match="development"):
                open_analysis(
                    prepared, settings, diagnostics, evidence_step=1, benchmark_run=parent
                )
