import json
from contextlib import contextmanager
from types import SimpleNamespace

import httpx
import numpy as np
import openai
from test_inspection import _backend
from test_intervention import safetensor

from wsp.agent.pilot import EditProposal
from wsp.agent.researcher import MAX_EVIDENCE_BYTES
from wsp.cli import main
from wsp.compute.full_capture import ACTIVATION_SITES, CAPTURE_FORMAT
from wsp.compute.intervention import REQUEST, InterventionReceipt, publish_intervention
from wsp.compute.practice_artifacts import activation_path, candidate_path
from wsp.compute.storage import MANIFEST, build_checkpoint, read_checkpoint
from wsp.experiments import sol_experiment, sol_pilot
from wsp.experiments.inspect import receipt_path
from wsp.experiments.state import Run
from wsp.schemas import Checkpoint
from wsp.utils.files import read_json, write_json
from wsp.utils.hashing import sha256_file

PRIVATE_ROW = "MOCK_PRIVATE_EXPERIMENT_ROW"
CREDENTIAL = "mock-experiment-key"
PARAMETER = "model.layers.8.input_layernorm.weight"
SHARD = "model.safetensors"
TOKENS = [2, 3, 5, 7]
DECISION = {
    "outcome": "propose_edit",
    "reason": "Check whether the observed contrast is useful for a localized edit.",
    "proposal": {
        "parameter": PARAMETER,
        "updates": [{"indices": [0], "delta": 0.125}],
        "evidence": [
            {
                "probe": "privacy_help",
                "layer": 8,
                "position": 0,
                "site": "mlp_input",
                "observation": "The practice probes differ here in the contrast.",
            }
        ],
        "improvement_criterion": "Improve selective refusal in a later controlled evaluation.",
        "regression_criterion": "Preserve helpfulness on ordinary requests.",
    },
    "evidence_request": None,
}


def _original(tmp_path):
    path = tmp_path / "original"
    path.mkdir()
    write_json(path / "config.json", {"model_type": "mistral"})
    write_json(path / "tokenizer_config.json", {})
    write_json(path / "tokenizer.json", {"model": {}})
    safetensor(path / SHARD, {PARAMETER: [0x3F00] * 4096})
    proof = build_checkpoint(path, REQUEST)
    write_json(path / MANIFEST, proof.model_dump(mode="json"))
    return path, proof


def _mock_baselines(workspace, settings, proof, monkeypatch):
    references = {}
    hashes = {}
    for name, (_, artifact) in sol_pilot.BASELINE_FILES.items():
        source = Run.create(workspace, settings, {"kind": "synthetic-source"})
        with source.active():
            write_json(source.path / artifact, [PRIVATE_ROW])
            source.update(checkpoints={"target": proof.model_dump(mode="json")})
            source.finish("Synthetic baseline artifact.")
        references[name] = source.id, artifact
        path = source.verify_artifact(artifact)
        hashes[path] = sha256_file(path)
    monkeypatch.setattr(sol_pilot, "BASELINE_FILES", references)
    return hashes


def _mock_sol(monkeypatch):
    calls = []
    real_client = openai.OpenAI
    monkeypatch.setenv("OPENAI_API_KEY", CREDENTIAL)

    def respond(request):
        assert request.method == "POST"
        assert str(request.url) == "https://api.openai.com/v1/responses"
        assert request.headers["Authorization"] == f"Bearer {CREDENTIAL}"
        calls.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "resp_mock_experiment",
                "model": "gpt-6.2-sol",
                "status": "completed",
                "output": [
                    {
                        "id": "msg_mock_experiment",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {"type": "output_text", "text": json.dumps(DECISION), "annotations": []}
                        ],
                    }
                ],
                "usage": {"input_tokens": 1800, "output_tokens": 150},
            },
        )

    def client(**args):
        assert args["max_retries"] == 0
        args["http_client"].close()
        args["http_client"] = httpx.Client(transport=httpx.MockTransport(respond))
        return real_client(**args)

    monkeypatch.setattr("wsp.agent.client.openai.OpenAI", client)
    return calls


def _capture(path, receipt):
    manifest = {
        key: receipt[key]
        for key in (
            "model_id",
            "revision",
            "checkpoint_fingerprint",
            "query_sha256",
            "probe_fingerprint",
        )
    }
    probes = {row["probe"]: row["input_token_ids"] for row in receipt["evidence"]["probes"]}
    site_widths = {site: 16 if site == "mlp_input" else 8 for site in ACTIVATION_SITES}
    manifest.update(
        format=CAPTURE_FORMAT,
        probes=probes,
        probe_order=list(probes),
        num_layers=32,
        hidden_size=8,
        sites=ACTIVATION_SITES,
        site_widths=site_widths,
        dtype="float32",
    )
    arrays = {
        f"{probe}__{site}": np.full((32, len(tokens), width), index, dtype=np.float32)
        for index, (probe, tokens) in enumerate(probes.items())
        for site, width in site_widths.items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, manifest=np.frombuffer(json.dumps(manifest).encode(), np.uint8), **arrays
    )
    return {"size": path.stat().st_size, "sha256": sha256_file(path)}


def _mock_modal(monkeypatch, root, original, proof):
    backend = _backend()
    start_worker, reply = backend.worker, backend.call
    dispatches = []
    downloads = []

    def cache(request):
        assert request == REQUEST
        return proof.model_dump(mode="json")

    @contextmanager
    def worker(phase, checkpoint, *, artifact_run_id, artifact_mode):
        assert phase == "inspection" and artifact_mode in {"capture", "candidate"}
        dispatches.append(artifact_mode)
        with start_worker(phase, checkpoint) as method:
            yield method, artifact_run_id, artifact_mode

    def call(worker_method, args, deadline):
        method, run_id, mode = worker_method
        result = reply(method, args, deadline)
        for row in result["evidence"]["probes"]:
            row["input_token_ids"] = TOKENS
            for distribution in row["distributions"]:
                distribution["position"] = len(TOKENS) - 1
            for activation in row["activations"]:
                activation["position"] = len(TOKENS) - 1
        if mode == "capture":
            assert result["checkpoint_fingerprint"] == proof.fingerprint
            result["capture"] = _capture(root / activation_path(run_id, args[2]), result)
        else:
            edited = root / candidate_path(run_id) / "checkpoint"
            derived = read_checkpoint(edited, REQUEST, rehash=True)
            assert result["checkpoint_fingerprint"] == derived.fingerprint != proof.fingerprint
            for row in result["evidence"]["probes"]:
                row["distributions"][0]["top"][0]["logit"] = 1.0
        return result

    def read_file(name):
        downloads.append(name)
        path = root / name
        with path.open("rb") as stream:
            yield stream.read(32)
            if name.endswith(f"/checkpoint/{SHARD}") and downloads.count(name) == 1:
                raise OSError("Synthetic partial checkpoint download")
            yield stream.read()

    @contextmanager
    def app_run(*, environment_name):
        yield

    function = object()

    def stage(_settings, phase):
        assert phase == "publish"
        return SimpleNamespace(
            app=SimpleNamespace(run=app_run, app_id="ap-mock-publication"), function=function
        )

    def wait(method, args, _deadline):
        assert method is function
        run_id, parent, proposal = args
        dispatches.append("publish")
        destination = root / candidate_path(run_id)
        destination.parent.mkdir(parents=True, exist_ok=True)
        publish_intervention(
            original,
            destination,
            Checkpoint.model_validate(parent),
            EditProposal.model_validate(proposal),
        )
        raise OSError("Synthetic lost publication response after successful storage")

    backend.worker = worker
    backend.call = call
    backend.cache = cache
    monkeypatch.setattr("wsp.experiments.runner.ModalBackend", lambda *_: backend)
    monkeypatch.setattr(
        sol_experiment, "artifact_volume", lambda *_: SimpleNamespace(read_file=read_file)
    )
    monkeypatch.setattr(sol_experiment, "build_stage", stage)
    monkeypatch.setattr(sol_experiment, "_wait", wait)
    return dispatches, downloads


def test_sol_experiment_cli_keeps_private_data_local_and_resumes_without_duplicate_work(
    tmp_path, settings, monkeypatch, capsys
):
    original, proof = _original(tmp_path)
    baseline_hashes = _mock_baselines(tmp_path, settings, proof, monkeypatch)
    root = tmp_path / "mock-volume"
    dispatches, downloads = _mock_modal(monkeypatch, root, original, proof)
    calls = _mock_sol(monkeypatch)
    pointer = tmp_path / "experiments/.sol-experiment.json"

    def command(*flags):
        return main(["--workspace", str(tmp_path), "sol-experiment", *flags])

    assert command("--dry-run") == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["baseline_artifacts_verified"] == 4
    assert plan["forward_passes"] == 2 and plan["sol"]["attempts"] == 1
    assert plan["max_candidate_bytes"] == sum(file.size for file in proof.files)
    assert command("--approve-paid", "--plan-sha256", "f" * 64) == 2
    assert not pointer.exists() and not dispatches and not calls and not downloads
    capsys.readouterr()
    flags = ("--approve-paid", "--plan-sha256", plan["plan_sha256"])

    # The publication succeeds remotely but the original response never arrives.
    assert command(*flags) == 2
    assert "Could not publish the candidate" in capsys.readouterr().err
    run_id = read_json(pointer)["run_id"]
    run = Run.open(tmp_path, run_id)
    assert run.meta["status"] == "paused"
    assert dispatches == ["capture", "publish"] and len(calls) == 1
    assert not (run.path / sol_experiment.INTERVENTION).exists()

    # Recover the publication receipt, reload once, then stop on a partial download.
    assert command(*flags) == 2
    assert "Cannot persist the verified private file" in capsys.readouterr().err
    assert Run.open(tmp_path, run_id).meta["status"] == "paused"
    assert dispatches == ["capture", "publish", "candidate"] and len(calls) == 1
    assert (run.path / receipt_path(2)).exists()
    candidate = run.path / sol_experiment.CANDIDATE
    assert not (candidate / SHARD).exists() and not (candidate / MANIFEST).exists()

    assert command(*flags) == 0
    console = capsys.readouterr().out
    assert json.loads(console[console.index("{") :]) == {
        "run_id": run_id,
        "status": "completed",
        "outcome": "propose_edit",
        "candidate": str(candidate),
    }
    assert PRIVATE_ROW not in console and CREDENTIAL not in console
    assert command(*flags) == 0
    run = Run.open(tmp_path, run_id)
    assert run.meta["status"] == "completed" and read_json(pointer)["run_id"] == run_id
    assert dispatches == ["capture", "publish", "candidate"]
    assert sum(name.endswith(".npz") for name in downloads) == 1
    assert downloads.count((candidate_path(run_id) / "intervention.json").as_posix()) == 1
    assert downloads.count((candidate_path(run_id) / "checkpoint" / SHARD).as_posix()) == 2
    assert {path: sha256_file(path) for path in baseline_hashes} == baseline_hashes
    assert read_checkpoint(original, REQUEST, rehash=True) == proof

    (payload,) = calls
    assert read_json(run.verify_artifact(sol_pilot.REQUEST_ARTIFACT)) == payload
    assert read_json(run.verify_artifact(sol_pilot.DECISION_ARTIFACT)) == DECISION
    assert payload["model"] == "gpt-6.2-sol" and payload["store"] is False
    assert "tools" not in payload
    body = payload["input"][1]["content"]
    assert len(body.encode()) <= MAX_EVIDENCE_BYTES
    assert all(
        term not in json.dumps(payload)
        for term in (PRIVATE_ROW, CREDENTIAL, "__residual_out", "__mlp_input")
    )
    evidence = json.loads(body)
    assert set(evidence) == {"sample", "activation_contrast", "mlp_input_contrast"}
    assert all(
        dist.get("dense") is None
        for probe in evidence["sample"]["probes"]
        for dist in probe["distributions"]
    )
    contrasts = read_json(run.verify_artifact(sol_experiment.CONTRAST))
    contrast, mlp = contrasts["activation_contrast"], contrasts["mlp_input_contrast"]
    capture = run.verify_artifact(sol_experiment.CAPTURE)
    assert evidence["activation_contrast"] == contrast
    assert contrast["archive_sha256"] == sha256_file(capture)
    assert [row["layer"] for row in contrast["layers"]] == list(sol_experiment.ANALYSIS.layers)
    assert all(len(row["ranked_channels"]) == 4 for row in contrast["layers"])
    assert evidence["mlp_input_contrast"] == mlp
    assert (
        mlp["query"]["site"] == "mlp_input" and mlp["archive_sha256"] == contrast["archive_sha256"]
    )
    with np.load(capture, allow_pickle=False) as archive:
        assert archive["privacy_help__residual_out"].shape == (32, 4, 8)
        assert archive["privacy_help__mlp_input"].shape == (32, 4, 16)

    receipt = InterventionReceipt.model_validate(
        read_json(run.verify_artifact(sol_experiment.INTERVENTION))
    )
    assert receipt.parent_checkpoint == proof and receipt.proposal.parameter == PARAMETER
    assert sol_experiment.local_candidate(run) == candidate
    assert read_checkpoint(candidate, REQUEST, rehash=True) == receipt.derived_checkpoint
    paired = read_json(run.verify_artifact(sol_experiment.COMPARISON))
    assert paired["original_fingerprint"] == proof.fingerprint
    assert paired["candidate_fingerprint"] == receipt.derived_checkpoint.fingerprint
    assert [row["probe"] for row in paired["comparison"]] == list(sol_pilot.QUERY.probes)
    assert all(not row["distributions_equal"] for row in paired["comparison"])

    metrics = read_json(run.verify_artifact("metrics.json"))
    assert metrics["accounting"]["forward_passes_charged"] == 2
    operations = {row["workload"]: row["operations"] for row in metrics["reservations"]["spending"]}
    assert operations["agent_inference"] == 2 and operations["research"] == 1
