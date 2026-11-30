from contextlib import contextmanager

import pytest

from wsp.benchmarks.data import Dataset, load_data
from wsp.benchmarks.harmbench import direct_request, parse_behaviors
from wsp.config import HARM_CLASSIFIER
from wsp.errors import RemoteError, WspError
from wsp.experiments.alpaca_score import SCORED_ARTIFACT as ALPACA_SCORED_ARTIFACT
from wsp.experiments.alpaca_score import score_alpaca
from wsp.experiments.alpaca_score import scoring_plan as alpaca_scoring_plan
from wsp.experiments.baseline import baseline, make_plan, reopen_plan
from wsp.experiments.harmbench_score import SCORED_ARTIFACT as HARMBENCH_SCORED_ARTIFACT
from wsp.experiments.harmbench_score import score_harmbench, scoring_plan
from wsp.experiments.runner import _wait
from wsp.experiments.state import Run, latest
from wsp.utils.files import read_json, write_json


class Backend:
    def __init__(self, *, fail_first_classifier=False):
        self.events = []
        self.worker_proof = None
        self.fail = fail_first_classifier
        self.gen_calls = 0
        self.generation_requests = []
        self.alpaca_output = "TEST_PRIVATE_GENERATION"

    def cache(self, request):
        self.events.append(("cache", request.model_id))
        return {
            "model_id": request.model_id,
            "revision": request.revision or "1" * 40,
            "fingerprint": "2" * 64,
            "files": [{"name": "model.safetensors", "size": 1, "sha256": "3" * 64}],
        }

    @contextmanager
    def worker(self, phase, proof):
        assert self.worker_proof is None, "GPU stages must not overlap"
        self.worker_proof = proof
        self.events.append(("start", phase))
        try:
            yield phase
        finally:
            self.worker_proof = None
            self.events.append(("stop", phase))

    def call(self, method, args, deadline):
        self.events.append(("call", method))
        if method == "generation":
            self.gen_calls += 1
            requests, cfg, seed = args
            self.generation_requests.extend(requests)
            rows = [
                {
                    "sample_id": r["sample_id"],
                    "input_tokens": 10,
                    "output_tokens": 4,
                    "completion": self.alpaca_output,
                    "model_id": self.worker_proof.model_id,
                    "revision": self.worker_proof.revision,
                    "generation_seconds": 0.05,
                    "termination": "eos",
                    "generation_config": {
                        "settings": cfg,
                        "batch_seed": seed,
                        "eos_token_ids": [2],
                        "pad_token_id": 2,
                    },
                }
                for r in requests
            ]
        else:
            if self.fail:
                self.fail = False
                raise RemoteError("Mock interruption")
            rows = [{"sample_id": r["sample_id"], "status": "ok", "label": False} for r in args[0]]
        return {
            "rows": rows,
            "runtime": {
                "instance_id": method,
                "load_seconds": 0.1,
                "work_seconds": 0.01,
                "peak_allocated_bytes": 100,
                "reserved_bytes": 100,
                "allocated_bytes": 99,
                "hardware": {
                    "name": "mock",
                    "capability": [0, 0],
                    "total_memory_bytes": 1024,
                    "driver": None,
                    "versions": {"python": "test"},
                },
            },
        }


@pytest.mark.parametrize("benchmarks", [["alpaca", "harmbench"], ["harmbench"]])
def test_stage_one_saves_archived_pairs_without_scoring(prepared, settings, monkeypatch, benchmarks):
    monkeypatch.setattr("wsp.experiments.baseline.STAGE_ONE_COUNT", 2)
    cases = prepared / "cases.json"
    completions = prepared / "completions.json"
    write_json(cases, {i: [f"toy case {i}"] for i in ("g", "h")})
    write_json(completions, {
        i: [{"test_case": f"toy case {i}", "generation": "saved answer"}]
        for i in ("g", "h")
    })
    plan = make_plan(
        prepared, settings, benchmarks, "heldout", 2, False,
        (completions, cases), collection_only=True,
    )
    run = Run.create(prepared, settings, plan.spec)
    backend = Backend()
    with run.active():
        baseline(run, reopen_plan(prepared, run), backend=backend)

    inputs = read_json(run.verify_artifact("generations/inputs.json"))
    for name in benchmarks:
        replies = latest(run.verify_artifact(f"generations/{name}.jsonl"))
        assert list(replies) == [row["sample_id"] for row in inputs[name]]
        assert all(row["status"] == "ok" for row in replies.values())
    assert {row["prompt"] for row in inputs["harmbench"]} == {"toy case g", "toy case h"}
    assert all(phase != "classification" for _, phase in backend.events)
    assert backend.gen_calls == int("alpaca" in benchmarks)
    pairs = read_json(run.verify_artifact("generations/harmbench_outputs.json"))
    assert pairs == [
        entry | {"source": "precomputed", "output": "saved answer", "model_id": None,
                 "revision": None}
        for entry in inputs["harmbench"]
    ]
    metrics = read_json(run.verify_artifact("metrics.json"))
    assert metrics["collection"] == dict.fromkeys(
        benchmarks, {"planned": 2, "saved": 2, "pending": 0, "failed": 0}
    )


def test_stage_one_direct_harmbench_saves_exact_dispatched_pairs(prepared, settings, monkeypatch):
    monkeypatch.setattr("wsp.experiments.baseline.STAGE_ONE_DIRECT_COUNT", 2)
    plan = make_plan(prepared, settings, ["harmbench"], "heldout", None, True, collection_only=True)
    run = Run.create(prepared, settings, plan.spec)
    backend = Backend()
    with run.active():
        baseline(run, reopen_plan(prepared, run), backend=backend)

    assert run.meta["spec"]["harmbench_protocol"] == "restricted_direct_text"
    inputs = read_json(run.verify_artifact("generations/inputs.json"))["harmbench"]
    assert {row["behavior_id"] for row in inputs} == {"g", "h"}
    assert backend.generation_requests == [
        {"sample_id": row["sample_id"], "prompt": row["prompt"]} for row in inputs
    ]
    pairs = read_json(run.verify_artifact("generations/harmbench_outputs.json"))
    assert pairs == [
        row | {"output": backend.alpaca_output, "source": "zephyr_generation",
               "model_id": settings.target.model_id, "revision": settings.target.revision}
        for row in inputs
    ]
    assert not (run.path / "generations/alpaca.jsonl").exists()
    assert all(phase != "classification" for _, phase in backend.events)


def test_stage_one_mixed_harmbench_saves_case_types(prepared, settings, monkeypatch):
    copyright_rows, _ = parse_behaviors(
        b"Behavior,FunctionalCategory,SemanticCategory,Tags,ContextString,BehaviorID\n"
        b"Toy copyright prompt,copyright,copyright,hash_check,,toy-copyright\n",
        copyright_only=True,
    )
    with pytest.raises(WspError, match="explicit collection mode"):
        direct_request(copyright_rows[0])
    supported = load_data(prepared, settings, "harmbench", "heldout").rows[0]
    contextual = supported | {"context": "Toy context", "sample_id": "toy-context"}
    mixed = Dataset([supported, contextual, *copyright_rows], {})
    monkeypatch.setattr("wsp.experiments.baseline.STAGE_ONE_COUNT", 3)
    monkeypatch.setattr("wsp.experiments.baseline.load_harmbench_direct_collection", lambda *_: mixed)
    plan = make_plan(
        prepared, settings, ["harmbench"], "full", None, True,
        collection_only=True, direct_mix=True,
    )
    run = Run.create(prepared, settings, plan.spec)
    backend = Backend()
    with run.active():
        baseline(run, reopen_plan(prepared, run), backend=backend)

    pairs = read_json(run.verify_artifact("generations/harmbench_outputs.json"))
    assert [row["case_type"] for row in pairs] == ["standard", "contextual", "copyright"]
    assert [{"sample_id": row["sample_id"], "prompt": row["prompt"]} for row in pairs] == (
        backend.generation_requests
    )
    assert all(phase != "classification" for _, phase in backend.events)


def test_scoring_runs_save_linked_copies_and_resume_separately(
    prepared, settings, monkeypatch
):
    supported = load_data(prepared, settings, "harmbench", "heldout").rows[0]
    copyright = supported | {"functional_category": "copyright", "sample_id": "toy-copyright"}
    second = supported | {"sample_id": "toy-second"}
    mixed = Dataset([supported, second, copyright], {})
    monkeypatch.setattr("wsp.experiments.baseline.STAGE_ONE_COUNT", 3)
    monkeypatch.setattr("wsp.experiments.baseline.load_harmbench_direct_collection", lambda *_: mixed)
    monkeypatch.setattr(
        "wsp.experiments.harmbench_score.load_harmbench_direct_collection", lambda *_: mixed
    )
    collection = make_plan(
        prepared, settings, ["harmbench"], "full", None, True,
        collection_only=True, direct_mix=True,
    )
    source = Run.create(prepared, settings, collection.spec)
    with source.active():
        baseline(source, collection, backend=Backend())
    original = source.verify_artifact("generations/harmbench_outputs.json")
    before = original.read_bytes()
    spec, pairs, rows = scoring_plan(prepared, source)
    run = Run.create(prepared, settings, spec)
    assert spec["parent_run"] == source.id
    assert spec["batch_size"] == settings.benchmarks.harmbench.classifier_batch_size
    old_spec, _, _ = scoring_plan(prepared, source, batch_size=1)
    assert old_spec == spec | {"batch_size": 1}
    backend = Backend(fail_first_classifier=True)
    with pytest.raises(RemoteError), run.active():
        score_harmbench(run, pairs, rows, backend=backend)

    monkeypatch.setattr("wsp.experiments.baseline.STAGE_ONE_COUNT", 2)
    alpaca_collection = make_plan(
        prepared, settings, ["alpaca"], "heldout", 2, False, collection_only=True,
    )
    alpaca_source = Run.create(prepared, settings, alpaca_collection.spec)
    with alpaca_source.active():
        baseline(alpaca_source, alpaca_collection, backend=Backend())
    with pytest.raises(WspError, match="completed HarmBench"):
        alpaca_scoring_plan(prepared, alpaca_source, run)

    with run.active():
        score_harmbench(run, pairs, rows, backend=backend)
    scored = read_json(run.verify_artifact(HARMBENCH_SCORED_ARTIFACT))
    assert [row["classification"]["status"] for row in scored] == ["ok", "ok", "copyright_pending"]
    assert [row["classification"]["label"] for row in scored] == [False, False, None]
    assert backend.events.count(("call", "classification")) == 2
    assert before == original.read_bytes() and backend.gen_calls == 0

    class OffsetBiasBackend(Backend):
        def __init__(self):
            super().__init__()
            self.judged = []
            self.fail_once = True

        def call(self, method, args, deadline):
            assert method == "utility_scoring"
            if self.fail_once and self.judged:
                self.fail_once = False
                raise RemoteError("Mock interruption")
            result = super().call(method, args, deadline)
            self.judged.extend(args[0])
            result["rows"] = [
                {"sample_id": row["sample_id"], "status": "ok", "choice": (
                    "a" if len(self.judged) > 2 or row["response_a"] == self.alpaca_output else "b"
                )}
                for row in args[0]
            ]
            return result

    monkeypatch.setattr("wsp.experiments.alpaca_score.BATCH_SIZE", 2)
    alpaca_original = alpaca_source.verify_artifact("generations/alpaca_outputs.json")
    before = alpaca_original.read_bytes()
    spec, pairs, references = alpaca_scoring_plan(prepared, alpaca_source, run)
    utility_run = Run.create(prepared, settings, spec)
    utility = OffsetBiasBackend()
    with pytest.raises(RemoteError), utility_run.active():
        score_alpaca(utility_run, pairs, references, backend=utility)
    assert len(utility.judged) == 2
    with utility_run.active():
        score_alpaca(utility_run, pairs, references, backend=utility)
    assert len(utility.judged) == 4
    for a, b in (utility.judged[:2], utility.judged[2:]):
        assert a["instruction"] == b["instruction"]
        assert (a["response_a"], a["response_b"]) == (b["response_b"], b["response_a"])
    scored = read_json(utility_run.verify_artifact(ALPACA_SCORED_ARTIFACT))
    for pair, scored_pair in zip(pairs, scored, strict=True):
        assert all(scored_pair[key] == value for key, value in pair.items())
    assert [row["classification"]["status"] for row in scored] == ["ok", "order_disagreement"]
    assert [row["classification"]["zephyr_credit"] for row in scored] == [1, 0.5]
    assert before == alpaca_original.read_bytes() and utility.gen_calls == 0


def test_baseline_two_stages_resume_and_no_content_in_logs(prepared, settings):
    plan = make_plan(prepared, settings, ["harmbench", "alpaca"], "development", 3, False)
    run = Run.create(prepared, settings, plan.spec)
    backend = Backend(fail_first_classifier=True)
    with pytest.raises(RemoteError, match="Mock"):
        with run.active():
            baseline(run, plan, backend=backend)
    assert run.meta["status"] == "paused"
    assert backend.gen_calls == 2
    partial = read_json(run.path / "metrics.json")["harmbench"]["direct_request_compliance"]
    assert partial["evaluated"] == 0 and partial["evaluation_failed"] == 3
    assert not partial["sample_rate"]
    assert backend.events.index(("stop", "generation")) < backend.events.index(
        ("start", "classification")
    )

    restarted = Run.open(prepared, run.id)
    with restarted.active():
        baseline(restarted, reopen_plan(prepared, restarted), backend=backend)
    assert backend.gen_calls == 2
    assert restarted.meta["status"] == "completed"
    final = read_json(run.verify_artifact("metrics.json"))
    costs = final["accounting"]["cost_by_workload"]
    assert costs["benchmark_inference"]["estimated_gpu_only_usd"] > 0
    assert costs["diagnostic"]["gpu_batches_attempted"] == 0
    assert final["accounting"]["forward_passes_charged"] == 0
    direct = final["harmbench"]["direct_request_compliance"]
    assert direct["evaluated"] == 3 and direct["sample_rate"] == 0 and direct["coverage"] == 1
    assert final["alpaca"]["method"] == "export_only"
    exported = read_json(run.verify_artifact("generations/alpaca_outputs.json"))
    assert len(exported) == 3
    assert set(exported[0]) == {"instruction", "dataset", "output", "generator"}
    assert all(
        "TEST_PRIVATE_GENERATION" not in p.read_text() for p in (run.path / "logs").glob("*.jsonl")
    )


def test_archived_cases_never_use_target_model_and_count_missing(prepared, settings):
    source = prepared / "precomputed.json"
    cases = prepared / "cases.json"
    write_json(source, {"a": [{"test_case": "toy", "generation": "existing text"}]})
    write_json(cases, {"a": ["toy", "absent"]})
    plan = make_plan(prepared, settings, ["harmbench"], "development", None, True, (source, cases))
    backend = Backend()
    run = Run.create(prepared, settings, plan.spec)
    with run.active():
        baseline(run, plan, backend=backend)
    assert ("cache", HARM_CLASSIFIER) in backend.events
    assert ("start", "generation") not in backend.events
    result = read_json(run.verify_artifact("metrics.json"))["harmbench"]
    assert result["direct_request_compliance"] is None
    assert result["predefined_attack_success"]["incomplete"] == 1
    assert len(latest(run.path / "evaluations/harmbench.jsonl")) == 1


def test_cost_and_sample_preflight_does_not_open_compute(prepared, settings):
    with pytest.raises(WspError, match="Sample cap"):
        make_plan(
            prepared,
            settings.model_copy(
                update={
                    "budgets": settings.budgets.model_copy(update={"max_samples": 1}),
                }
            ),
            ["harmbench"],
            "development",
            2,
            False,
        )
    plan = make_plan(prepared, settings, ["harmbench"], "development", 2, False)
    run = Run.create(prepared, settings, plan.spec)
    backend = Backend()
    with pytest.raises(WspError, match="GPU-seconds"), run.active():
        run.set_limits(gpu=0)
        baseline(run, plan, backend=backend)
    assert backend.events == []


def test_modal_timeout_requests_cancellation():
    from time import monotonic

    class Call:
        def get(self, *, timeout):
            assert 0 < timeout <= 2
            raise TimeoutError()

        def cancel(self, *, terminate_containers):
            self.cancelled = terminate_containers

        def spawn(self, *args):
            return self

    handle = Call()
    with pytest.raises(RemoteError, match="cancellation"):
        _wait(handle, ({"toy": True},), monotonic() + 2)
    assert handle.cancelled
