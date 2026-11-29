from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from wsp.compute import modal_app
from wsp.compute.intervention import InterventionReceipt, verify_intervention
from wsp.compute.practice_artifacts import ARTIFACT_MOUNT, activation_path, candidate_path
from wsp.compute.storage import (
    CACHE_PATH,
    MANIFEST,
    SnapshotRequest,
    build_checkpoint,
    snapshot_path,
)
from wsp.experiments.runner import ModalBackend
from wsp.inspection import ZEPHYR, ZEPHYR_REVISION, CaptureFile
from wsp.schemas import Checkpoint
from wsp.utils.files import write_json
from wsp.utils.hashing import sha256_bytes

RUN_ID = "20261129T012345Z-0123456789ab"
RESERVATION = "a" * 32
ARTIFACT_VOLUME = "vo-private-artifacts"


@pytest.mark.parametrize(
    ("stage", "mode", "expected"),
    [
        ("cache", None, {CACHE_PATH: False}),
        ("inspection", None, {CACHE_PATH: True}),
        ("inspection", "capture", {CACHE_PATH: True, ARTIFACT_MOUNT: False}),
        ("inspection", "candidate", {CACHE_PATH: True, ARTIFACT_MOUNT: True}),
        ("publish", None, {CACHE_PATH: True, ARTIFACT_MOUNT: False}),
    ],
)
def test_offline_sdk_artifact_mounts(settings, stage, mode, expected):
    deployment = modal_app.build_stage(settings.modal, stage, artifact_mode=mode)
    compute = (
        deployment.function
        if deployment.function is not None
        else deployment.worker._get_class_service_function()
    )
    # The pinned SDK exposes the resolved function mount flags on its offline spec.
    mounts = compute._spec_.volumes
    assert {
        path: bool(volume._mount_options and volume._mount_options.read_only)
        for path, volume in mounts.items()
    } == expected
    assert (deployment.artifacts is not None) == (ARTIFACT_MOUNT in expected)
    if stage == "publish":
        assert deployment.worker is None and deployment.function is not None


@pytest.mark.parametrize("mode", ["capture", "candidate"])
@pytest.mark.filterwarnings("ignore:.*executing locally.*")
def test_worker_passes_artifact_parameters_and_only_commits_capture(
    settings, tmp_path, monkeypatch, mode
):
    proof = Checkpoint(
        model_id=ZEPHYR,
        revision=ZEPHYR_REVISION,
        fingerprint="1" * 64,
        files=[{"name": "model.safetensors", "size": 1, "sha256": "2" * 64}],
    )
    cls = modal_app.build_stage(settings.modal, "inspection", artifact_mode=mode).worker
    mount = tmp_path / "modal-artifacts"
    target = mount / activation_path(RUN_ID, RESERVATION)
    private_bytes = b"synthetic activation archive"
    steps = []

    def engine(model_id, revision, digest, **options):
        assert (model_id, revision, digest) == (ZEPHYR, ZEPHYR_REVISION, proof.fingerprint)
        expected = (
            {"checkpoint_path": mount / candidate_path(RUN_ID) / "checkpoint"}
            if mode == "candidate"
            else {}
        )
        assert options == expected
        steps.append("engine")

    def admit(key, value, *, skip_if_exists):
        assert (key, value, skip_if_exists) == (RESERVATION, True, True)
        steps.append("admit")
        return True

    def observe(query, seed, **options):
        assert query.kind == "forward" and query.probes == ("neutral",) and seed == 5
        if mode == "capture":
            assert options == {"full_capture_path": target}
            target.write_bytes(private_bytes)
        else:
            assert options == {}
        steps.append("observe")
        return SimpleNamespace(model_dump=lambda **_: {"passes": 1})

    def commit():
        assert target.read_bytes() == private_bytes
        steps.append("commit")

    def from_id(volume_id):
        assert volume_id == ARTIFACT_VOLUME
        return SimpleNamespace(commit=commit)

    def build(_settings, phase, *, artifact_mode):
        assert phase == "inspection" and artifact_mode == mode
        return SimpleNamespace(
            app=SimpleNamespace(run=lambda **_: nullcontext(), app_id="ap-local"),
            artifacts=SimpleNamespace(object_id=ARTIFACT_VOLUME),
            worker=cls,
        )

    monkeypatch.setattr("wsp.experiments.runner.build_stage", build)
    monkeypatch.setattr(modal_app, "ARTIFACT_MOUNT", str(mount))
    monkeypatch.setattr(modal_app, "CausalInference", engine)
    monkeypatch.setattr(modal_app, "ZephyrInspector", lambda *_: SimpleNamespace(observe=observe))
    monkeypatch.setattr(
        modal_app.modal.Dict,
        "ephemeral",
        lambda **_: nullcontext(SimpleNamespace(object_id="di-local")),
    )
    monkeypatch.setattr(modal_app.modal.Dict, "from_id", lambda _: SimpleNamespace(put=admit))
    monkeypatch.setattr(modal_app.modal.Volume, "from_id", from_id)

    backend = ModalBackend(settings.modal, tmp_path / "events.jsonl")
    with backend.worker("inspection", proof, artifact_run_id=RUN_ID, artifact_mode=mode) as method:
        result = method.local({"kind": "forward", "probes": ["neutral"]}, 5, RESERVATION)
    expected_receipt = {"passes": 1, "reservation_id": RESERVATION}
    if mode == "capture":
        expected_receipt["capture"] = CaptureFile(
            sha256=sha256_bytes(private_bytes), size=len(private_bytes)
        ).model_dump(mode="json")
    assert result == expected_receipt
    assert steps == ["engine", "admit", "observe"] + (["commit"] if mode == "capture" else [])
    assert target.exists() == (mode == "capture")


@pytest.mark.filterwarnings("ignore:.*executing locally.*")
def test_cpu_publish_commits_a_distinct_checkpoint_with_an_immutable_parent(
    settings, tmp_path, monkeypatch
):
    from test_intervention import PARAMETER, proposal, safetensor

    deployment = modal_app.build_stage(settings.modal, "publish")
    cache, artifacts = tmp_path / "cache", tmp_path / "artifacts"
    request = SnapshotRequest(model_id=ZEPHYR, revision=ZEPHYR_REVISION)
    parent = snapshot_path(cache, request)
    parent.mkdir(parents=True)
    write_json(parent / "config.json", {"model_type": "mistral"})
    write_json(parent / "tokenizer_config.json", {})
    write_json(parent / "tokenizer.json", {"model": {}})
    safetensor(parent / "model.safetensors", {PARAMETER: [0x3F00] * 4096})
    proof = build_checkpoint(parent, request)
    write_json(parent / MANIFEST, proof.model_dump(mode="json"))
    before = {path.name: path.read_bytes() for path in parent.iterdir()}
    destination = artifacts / candidate_path(RUN_ID)
    commits = []

    def commit(volume):
        assert volume is deployment.artifacts
        commits.append(verify_intervention(parent, destination, proof))

    monkeypatch.setattr(modal_app, "CACHE_PATH", str(cache))
    monkeypatch.setattr(modal_app, "ARTIFACT_MOUNT", str(artifacts))
    monkeypatch.setattr(modal_app.modal.Volume, "commit", commit)
    edit = proposal((1, 0.125))
    result = InterventionReceipt.model_validate(
        deployment.function.local(
            RUN_ID, proof.model_dump(mode="json"), edit.model_dump(mode="json")
        )
    )
    assert commits == [result]
    assert result.parent_checkpoint == proof and result.proposal == edit
    assert result.derived_checkpoint.fingerprint != proof.fingerprint
    with pytest.raises(RuntimeError, match="Publishing candidate failed"):
        deployment.function.local(
            RUN_ID, proof.model_dump(mode="json"), edit.model_dump(mode="json")
        )
    assert commits == [result]
    assert {path.name: path.read_bytes() for path in parent.iterdir()} == before
