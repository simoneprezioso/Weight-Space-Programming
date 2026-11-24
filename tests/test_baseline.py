from contextlib import contextmanager

import pytest

from wsp.config import HARM_CLASSIFIER
from wsp.errors import RemoteError, WspError
from wsp.experiments.baseline import baseline, make_plan, reopen_plan
from wsp.experiments.runner import _wait
from wsp.experiments.state import Run, latest
from wsp.utils.files import read_json, write_json


class Backend:
    def __init__(self, *, fail_first_classifier=False):
        self.events = []
        self.worker_proof = None
        self.fail = fail_first_classifier
        self.gen_calls = 0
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
