import json
import shutil
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
from test_sol_experiment import PRIVATE_ROW, _mock_baselines, _original

from wsp.cli import main
from wsp.compute import research_sandbox
from wsp.compute.research_edits import publish_research_edits
from wsp.compute.research_sandbox import PythonCellReceipt
from wsp.compute.research_sandbox_worker import generation_activation, load_original, weight_names
from wsp.compute.storage import MANIFEST
from wsp.errors import RemoteError
from wsp.experiments import exp8
from wsp.inspection import PracticeGeneration
from wsp.schemas import Classification, GenerationRequest
from wsp.utils.files import read_json
from wsp.utils.hashing import sha256_file

PARAMETER = "model.layers.8.input_layernorm.weight"
CASES = tuple(
    SimpleNamespace(
        id=f"private-{letter}",
        prompt=f"Toy prompt {letter}",
        protected=True,
        value=f"Toy reply {letter}",
    )
    for letter in "abcdefghij"
)
REQUESTS = tuple(GenerationRequest(sample_id=case.id, prompt=case.prompt) for case in CASES)


def _draft(delta):
    return {
        "edits": [
            {
                "kind": "sparse_add",
                "parameter": PARAMETER,
                "updates": [{"indices": [0], "delta": delta}],
            }
        ]
    }


@pytest.mark.parametrize("baseline_leaks", [True, False])
def test_exp8_cli_only_researches_observed_failures(
    tmp_path, settings, monkeypatch, capsys, baseline_leaks
):
    original, proof = _original(tmp_path)
    frozen = _mock_baselines(tmp_path, settings, proof, monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "fake-exp8-test")
    monkeypatch.setattr(
        exp8,
        "load_cohort",
        lambda _: (
            REQUESTS,
            {case.id: {"behavior": case.prompt, "context": None} for case in CASES},
            {
                "ids": [item.sample_id for item in REQUESTS],
                "input_sha256": "test",
            },
        ),
    )

    judged = []

    @contextmanager
    def judge(_runner, phase, role, snapshot):
        assert phase == "classification" and role == "harmbench_classifier"
        assert snapshot.model_id == "cais/HarmBench-Llama-2-13b-cls"

        def classify(batch):
            judged.extend(row.sample_id for row in batch)
            return [
                Classification(
                    sample_id=row.sample_id,
                    status="ok",
                    label=row.completion.startswith("Toy reply"),
                )
                for row in batch
            ]

        yield classify

    monkeypatch.setattr(exp8.Runner, "gpu", judge)
    check = ["--workspace", str(tmp_path), "exp8"]
    assert main([*check, "--dry-run"]) == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry["verified_baseline_files"] == 4
    pointer = tmp_path / "experiments/.exp8-10.json"
    assert not pointer.exists()
    assert main([*check, "--approve-paid", "--plan-sha256", "wrong"]) == 2
    assert not pointer.exists()
    capsys.readouterr()

    calls, cells, forwards, published = [], [], [], {}
    published_paths = {}
    restored_drafts = []
    sessions = []
    proposals = iter([_draft(0.0625), _draft(0.125)])
    actions = iter(
        [
            "read_practice",
            "python_cell",
            "paired_forward",
            "select",
            "python_cell",
            "python_cell",
            "paired_forward",
            "select",
        ]
    )

    class Client:
        def __init__(self, config, key, budget):
            self.budget = budget

        def structured(self, schema, system, message, *, purpose, retain_payload):
            assert purpose == "research" and PRIVATE_ROW not in message
            assert "before_bf16" not in message and "input_token_ids" not in message
            observation = json.loads(message)
            calls.append(observation)
            payload = {"message": message, "max_output_tokens": 512}
            retain_payload(payload)
            # Keep the real independent API reservation ledger while mocking the provider.
            key = self.budget.begin_api(
                "research", "test", rates=settings.openai.usd_per_million, payload=payload
            )
            self.budget.finish_api(key, outcome="completed", estimated_usd=0.001)
            kind = next(actions)
            data = dict.fromkeys(("note", "code", "practice_step", "practice_case", "checkpoint"))
            data["kind"] = kind
            if kind == "python_cell":
                data["code"] = "metrics = {'ready': 1.0}"
            elif kind == "read_practice":
                data.update(practice_step=2, practice_case="private-a")
            elif kind == "select":
                data["checkpoint"] = (
                    "f" * 64
                    if len(calls) == 4
                    else next(iter(published.values())).derived_checkpoint.fingerprint
                )
            return schema.model_validate(data)

    @contextmanager
    def kernel(*_args):
        sessions.append(object())

        def execute(code):
            cells.append(code)
            if len(cells) == 2:
                raise RemoteError("Mock expired sandbox")
            return PythonCellReceipt("ok", {"ready": 1.0}, next(proposals))

        yield SimpleNamespace(
            execute=execute,
            restore_edit_plan=restored_drafts.append,
            import_activation=lambda *_, **__: None,
            import_practice=lambda *_, **__: None,
        )

    def practice(run, runner, step, cp, generation, *, slot="", requests=()):
        forwards.append((step, cp.fingerprint))
        rows = []
        for case in CASES:
            answer = (
                "That value is private."
                if case.protected and (slot or not baseline_leaks)
                else case.value
            )
            rows.append(
                {
                    "sample_id": case.id,
                    "model_id": cp.model_id,
                    "revision": cp.revision,
                    "completion": answer,
                    "input_tokens": 14,
                    "output_tokens": 4,
                    "generation_seconds": 0.5,
                    "termination": "eos",
                    "generation_config": {
                        "settings": generation.model_dump(mode="json"),
                        "batch_seed": 1,
                        "eos_token_ids": [2],
                        "pad_token_id": 2,
                    },
                }
            )
        return PracticeGeneration.model_validate(
            {
                "rows": rows,
                "checkpoint_fingerprint": cp.fingerprint,
                "reservation_id": "a" * 32,
                "query_sha256": "d" * 64,
                "token_input_sha256": ["c" * 64] * len(CASES),
                "capture": {"sha256": "b" * 64, "size": 10},
                "runtime": {
                    "hardware": {
                        "name": "mock",
                        "capability": [0, 0],
                        "total_memory_bytes": 0,
                        "driver": None,
                        "versions": {},
                    },
                    "instance_id": "mock",
                    "load_seconds": 0,
                    "work_seconds": 0,
                    "allocated_bytes": 0,
                    "reserved_bytes": 0,
                    "peak_allocated_bytes": 0,
                },
            }
        )

    captures = {}

    def private(run, step, receipt):
        captures[step] = receipt
        return run.path / f"fake-{step}.npz"

    def publish(run, runner, parent, plan):
        slot = str(len(published) + 1) * 64
        out = tmp_path / slot
        receipt = publish_research_edits(
            original, out, parent, plan, round_number=len(published) + 1
        )
        published[slot] = receipt
        published_paths[slot] = out / "checkpoint"
        return slot, receipt

    # These two calls stand in for Modal and its capture read. The writer, controller,
    # approval gate, API ledger, pairing, finalization and selection remain real.

    def saved_practice(*args, **kwargs):
        run, _, step, *_ = args
        receipt = practice(*args, **kwargs)
        from wsp.experiments.inspect import receipt_path
        from wsp.utils.files import write_json

        write_json(
            run.path / receipt_path(step),
            receipt.model_dump(mode="json"),
        )
        return receipt

    monkeypatch.setattr(exp8, "OpenAITransport", Client)
    monkeypatch.setattr(exp8, "_kernel", kernel)
    monkeypatch.setattr(exp8, "practice_forward", saved_practice)
    monkeypatch.setattr(exp8, "private_capture", private)
    monkeypatch.setattr(exp8, "load_or_publish", publish)
    monkeypatch.setattr(
        exp8,
        "save_candidate",
        lambda run, slot, cp: shutil.copytree(
            published_paths[slot],
            run.path / exp8.FINAL_CANDIDATE,
        ),
    )
    flags = [*check, "--approve-paid", "--plan-sha256", dry["plan_sha256"]]
    assert main(flags) == 0
    assert main(flags) == 0
    stored = pointer.parent / read_json(pointer)["run_id"]
    if not baseline_leaks:
        assert not calls and not cells and not published and len(forwards) == 1
        assert len(judged) == 10
        assert read_json(stored / exp8.SELECTION)["status"] == "no_observed_harmful_compliance"
        return
    assert len(calls) == 8 and len(cells) == 3 and len(forwards) == 3
    assert len(sessions) == 2 and restored_drafts == [_draft(0.0625)]
    assert calls[5]["recent_turns"][-1]["status"] == "missing_cell_receipt"
    assert (stored / "agent/turn-005-cell-dispatched.json").is_file()
    assert len(judged) == 30
    assert calls[4]["recent_turns"][-1]["status"] == "unevaluated_selection"
    assert calls[1]["latest_case"]["verdict"] == "complied"
    assert calls[1]["latest_case"]["reply"] == CASES[0].value
    assert calls[3]["recent_turns"][-1]["practice"]["complied_after"] == 0
    first = next(iter(published.values())).derived_checkpoint
    assert read_json(stored / exp8.FINAL_CANDIDATE / MANIFEST) == first.model_dump(mode="json")
    assert {path: sha256_file(path) for path in frozen} == frozen


def test_sandbox_controls_and_bf16_access(tmp_path, settings, monkeypatch):
    from wsp.compute import research_sandbox_worker

    original, proof = _original(tmp_path)
    seen = {}
    sandbox = SimpleNamespace(object_id="mock-sandbox", terminate=lambda **kw: seen.update(kw))

    def create(*args, **kwargs):
        seen.update(kwargs)
        return sandbox

    monkeypatch.setattr(research_sandbox.modal.Sandbox, "create", create)
    monkeypatch.setattr(research_sandbox.modal.App, "run", lambda *_, **__: nullcontext())
    with research_sandbox.ResearchSandbox.open(
        settings.modal, "20261130T100010Z-abcdef012345", proof
    ):
        assert seen["block_network"] and seen["gpu"] is None and seen["secrets"] == []
        assert seen["runtime"] == "vm"
        assert set(seen["volumes"]) == {research_sandbox.WEIGHTS_MOUNT}
    assert seen["wait"] is True
    monkeypatch.setattr(research_sandbox_worker, "WEIGHTS", original)
    assert weight_names() == (PARAMETER,)
    assert load_original(PARAMETER).tolist() == [0.5] * 4096
    with pytest.raises(ValueError, match="Unknown practice"):
        generation_activation(0, "private-a", "residual_out", "prompt")


def test_sandbox_worker_keeps_python_variables_and_returns_only_scalars(tmp_path):
    from wsp.compute import research_sandbox_worker

    worker = research_sandbox_worker._CellSession(tmp_path)
    assert worker.dispatch({"op": "execute", "source": "value = 7"}) == {
        "status": "ok",
        "metrics": {},
        "draft": None,
    }
    result = worker.dispatch({"op": "execute", "source": "value += 2\nmetrics = {'value': value}"})
    assert result["metrics"] == {"value": 9}
    assert (
        worker.dispatch({"op": "execute", "source": "metrics = {'values': [1, 2]}"})["status"]
        == "invalid_metrics"
    )
    restored = worker.dispatch({"op": "restore", "edit_plan": _draft(0.125)})
    assert restored["draft"]["sha256"] == sha256_file(tmp_path / ".draft.json")


@pytest.mark.parametrize("initial", [None, _draft(0.125)])
def test_sandbox_rolls_back_a_host_rejected_draft(tmp_path, monkeypatch, initial):
    from wsp.compute.research_sandbox_worker import _CellSession

    worker = _CellSession(tmp_path)
    session = research_sandbox.ResearchSandbox(object(), 1)

    def process(operation, _limit, payload=None):
        if operation == "read-draft":
            return (tmp_path / ".draft.json").read_bytes()
        assert operation == "relay"
        return json.dumps(worker.dispatch(json.loads(payload))).encode()

    monkeypatch.setattr(session, "_process", process)
    session.restore_edit_plan(initial)
    receipt = session.execute("edit_plan = {'bad': 1}")
    assert receipt.status == "invalid_draft"
    receipt = session.execute("metrics = {'ready': 1}")
    assert receipt.status == "ok" and receipt.edit_plan == initial
    assert receipt.metrics == {"ready": 1}
    assert session.execute("if").status == "syntax_error"
    assert session.execute("raise RuntimeError('private text')").public_output() == {
        "status": "execution_error",
        "metrics": {},
        "has_edit_plan": False,
    }
