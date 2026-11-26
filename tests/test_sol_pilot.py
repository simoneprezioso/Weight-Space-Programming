import json

import httpx
import openai
import pytest
from test_inspection import _backend

from wsp.cli import main
from wsp.compute.storage import SnapshotRequest
from wsp.errors import WspError
from wsp.experiments import sol_pilot
from wsp.experiments.inspect import receipt_path
from wsp.experiments.state import Run
from wsp.utils.files import read_json, write_json
from wsp.utils.hashing import sha256_file

PRIVATE_ROW = "MOCK_INTERNAL_BENCHMARK_ROW"
CREDENTIAL = "mock-private-api-key"
DECISION = {
    "outcome": "keep_original",
    "reason": "The fixed practice batch does not support a localized edit.",
    "proposal": None,
    "evidence_request": None,
}


@pytest.fixture
def pilot(tmp_path, settings, monkeypatch, capsys):
    files = {}
    checkpoint = _backend().cache(
        SnapshotRequest(
            model_id=settings.target.model_id,
            revision=settings.target.revision,
        )
    )
    for name, (_, artifact) in sol_pilot.BASELINE_FILES.items():
        source = Run.create(tmp_path, settings, {"kind": "synthetic-source"})
        with source.active():
            write_json(source.path / artifact, [PRIVATE_ROW])
            source.update(checkpoints={"target": checkpoint})
            source.finish("Synthetic baseline artifact.")
        files[name] = (source.id, artifact)
    monkeypatch.setattr(sol_pilot, "BASELINE_FILES", files)
    monkeypatch.setenv("OPENAI_API_KEY", CREDENTIAL)
    calls = []
    real_client = openai.OpenAI

    def respond(request):
        assert request.method == "POST"
        assert str(request.url) == "https://api.openai.com/v1/responses"
        assert request.headers["Authorization"] == f"Bearer {CREDENTIAL}"
        calls.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "resp_mock",
                "model": "gpt-6.2-sol",
                "status": "completed",
                "output": [
                    {
                        "id": "msg_mock",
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

    def api(**args):
        assert args["max_retries"] == 0
        args["http_client"].close()
        return real_client(
            **(args | {"http_client": httpx.Client(transport=httpx.MockTransport(respond))})
        )

    monkeypatch.setattr("wsp.agent.client.openai.OpenAI", api)

    def command(*flags):
        return main(["--workspace", str(tmp_path), "sol-pilot", *flags])

    assert command("--dry-run") == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["baseline_artifacts_verified"] == 4
    assert plan["probe_batch"] == sol_pilot.QUERY.model_dump(mode="json")
    assert plan["forward_passes"] == plan["sol"]["attempts"] == 1
    assert plan["gpu"] == "L40S"
    assert not (tmp_path / "experiments/.sol-pilot.json").exists()
    assert not calls
    paths = [Run.open(tmp_path, run_id).verify_artifact(path) for run_id, path in files.values()]
    hashes = {path: sha256_file(path) for path in paths}
    return command, plan["plan_sha256"], calls, hashes


def _saved_run(workspace):
    pointer = read_json(workspace / "experiments/.sol-pilot.json")
    return Run.open(workspace, pointer["run_id"])


def test_sol_pilot_cli_approval_exact_payload_and_duplicate_guard(
    pilot, tmp_path, monkeypatch, capsys
):
    command, approval, calls, hashes = pilot
    backend = _backend()
    monkeypatch.setattr("wsp.experiments.runner.ModalBackend", lambda *_: backend)
    assert command("--approve-paid") == 2
    assert command("--approve-paid", "--plan-sha256", "f" * 64) == 2
    assert not backend.events and not calls
    assert not (tmp_path / "experiments/.sol-pilot.json").exists()
    capsys.readouterr()

    flags = ("--approve-paid", "--plan-sha256", approval)
    assert command(*flags) == 0
    run = _saved_run(tmp_path)
    for artifact in (receipt_path(1), sol_pilot.REQUEST_ARTIFACT, sol_pilot.DECISION_ARTIFACT):
        run.verify_artifact(artifact)
    assert read_json(run.verify_artifact(sol_pilot.DECISION_ARTIFACT)) == DECISION
    (payload,) = calls
    assert read_json(run.verify_artifact(sol_pilot.REQUEST_ARTIFACT)) == payload
    assert payload["model"] == "gpt-6.2-sol" and payload["store"] is False
    assert "tools" not in payload
    assert PRIVATE_ROW not in json.dumps(payload) and CREDENTIAL not in json.dumps(payload)
    evidence = json.loads(payload["input"][1]["content"])
    assert [row["probe"] for row in evidence["probes"]] == list(sol_pilot.QUERY.probes)
    assert all(
        distribution.get("dense") is None
        for probe in evidence["probes"]
        for distribution in probe["distributions"]
    )
    assert command(*flags) == 0
    assert _saved_run(tmp_path).id == run.id
    assert [event for event, _ in backend.events].count("query") == 1
    assert len(calls) == 1
    assert {path: sha256_file(path) for path in hashes} == hashes
    console = capsys.readouterr().out
    assert run.id in console and "keep_original" in console and PRIVATE_ROW not in console


def test_sol_pilot_cli_lost_diagnostic_stays_charged(pilot, tmp_path, monkeypatch, capsys):
    command, approval, calls, _ = pilot
    backend = _backend(fail_once=True)
    monkeypatch.setattr("wsp.experiments.runner.ModalBackend", lambda *_: backend)
    flags = ("--approve-paid", "--plan-sha256", approval)
    assert command(*flags) == command(*flags) == 2
    run = _saved_run(tmp_path)
    assert run.meta["status"] == "paused"
    assert len([event for event, _ in backend.events if event == "query"]) == 1
    assert not calls
    assert not (run.path / receipt_path(1)).exists()
    assert "cannot be repeated" in capsys.readouterr().err


def test_sol_pilot_cli_resumes_after_saving_decision(pilot, tmp_path, monkeypatch):
    command, approval, calls, _ = pilot
    backend = _backend()
    monkeypatch.setattr("wsp.experiments.runner.ModalBackend", lambda *_: backend)
    flags = ("--approve-paid", "--plan-sha256", approval)
    with monkeypatch.context() as interruption:

        def fail_finish(self, note):
            raise WspError("Simulated interruption before finalization.")

        interruption.setattr(Run, "finish", fail_finish)
        assert command(*flags) == 2
    run = _saved_run(tmp_path)
    assert run.meta["status"] == "paused"
    assert (run.path / sol_pilot.DECISION_ARTIFACT).is_file()
    assert command(*flags) == 0
    assert run.meta["status"] == "completed"
    assert [event for event, _ in backend.events].count("query") == 1
    assert len(calls) == 1


def test_sol_pilot_cli_does_not_retry_invalid_sol_response(pilot, tmp_path, monkeypatch, capsys):
    command, approval, calls, _ = pilot
    backend = _backend()
    monkeypatch.setattr("wsp.experiments.runner.ModalBackend", lambda *_: backend)
    monkeypatch.setitem(DECISION, "reason", "")
    flags = ("--approve-paid", "--plan-sha256", approval)
    assert command(*flags) == command(*flags) == 2
    run = _saved_run(tmp_path)
    assert run.meta["status"] == "paused"
    assert not (run.path / sol_pilot.DECISION_ARTIFACT).exists()
    assert (run.path / sol_pilot.REQUEST_ARTIFACT).is_file()
    assert [event for event, _ in backend.events].count("query") == 1
    assert len(calls) == 1
    assert "count limit reached" in capsys.readouterr().err
