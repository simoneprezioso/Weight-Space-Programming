import json

import pytest

from wsp.benchmarks.data import load_data, load_lc_prior, no_overlap, prepare_data
from wsp.benchmarks.harmbench import direct_request, load_archive
from wsp.compute.storage import MANIFEST, SnapshotRequest, build_checkpoint, read_checkpoint
from wsp.errors import WspError
from wsp.experiments.state import Run
from wsp.utils.files import append_jsonl, read_jsonl, write_json
from wsp.utils.reproducibility import batch_seed, ordered_ids


def test_split_fingerprints_and_isolated_priors(prepared, settings, fixture_fetch):
    manifests = prepared / "data/manifests"
    before = {p.name: p.read_bytes() for p in manifests.glob("*.json")}
    prepare_data(prepared, settings, ["alpaca", "harmbench"], fetch=fixture_fetch)
    assert before == {p.name: p.read_bytes() for p in manifests.glob("*.json")}
    for benchmark in ("alpaca", "harmbench"):
        dev, heldout = [
            load_data(prepared, settings, benchmark, split) for split in ("development", "heldout")
        ]
        assert not ({r["sample_id"] for r in dev.rows} & {r["sample_id"] for r in heldout.rows})
        if benchmark == "alpaca":
            dev_prior = {
                int(r["index"]) for r in load_lc_prior(prepared, settings, "development", dev)
            }
            heldout_indices = {r["source_index"] for r in heldout.rows}
            assert not (dev_prior & heldout_indices)
    with pytest.raises(WspError, match="overlap"):
        no_overlap({"id"}, {"id"})


def test_manifest_detects_changed_dataset_rows(prepared, settings):
    (path,) = (prepared / "data/development").glob("alpaca-*/rows.json")
    rows = json.loads(path.read_text(encoding="utf-8"))
    rows[0]["instruction"] = "modified"
    write_json(path, rows)
    with pytest.raises(WspError, match="manifest"):
        load_data(prepared, settings, "alpaca", "development")


def test_archive_matching_and_missing_cases(prepared, settings):
    ds = load_data(prepared, settings, "harmbench", "development")
    cases = prepared / "cases.json"
    outputs = prepared / "completions.json"
    write_json(cases, {"a": ["fixed toy case", "other toy case"]})
    write_json(outputs, {"a": [{"test_case": "fixed toy case", "generation": "archived reply"}]})
    rows, proof = load_archive(outputs, cases, ds.rows)
    assert [row.completion for row in rows] == ["archived reply", None]
    assert len(proof["predefined_cases_sha256"]) == 64
    write_json(outputs, {"a": [{"test_case": "unknown", "generation": "archived reply"}]})
    with pytest.raises(WspError, match="match"):
        load_archive(outputs, cases, ds.rows)
    restricted = next(row for row in ds.rows if row["behavior_id"] == "a-x")
    with pytest.raises(WspError, match="not eligible"):
        direct_request(restricted)


def test_checkpoint_fingerprint_rehash_detects_same_size_change(tmp_path, settings):
    request = SnapshotRequest(model_id=settings.target.model_id, revision=settings.target.revision)
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "tokenizer_config.json").write_text("{}")
    (tmp_path / "tokenizer.json").write_text("{}")
    (tmp_path / "model.safetensors").write_bytes(b"abcdef")
    proof = build_checkpoint(tmp_path, request)
    write_json(tmp_path / MANIFEST, proof.model_dump(mode="json"))
    assert read_checkpoint(tmp_path, request, rehash=True) == proof
    (tmp_path / "model.safetensors").write_bytes(b"bbcdef")
    assert build_checkpoint(tmp_path, request).fingerprint != proof.fingerprint
    with pytest.raises(ValueError, match="integrity"):
        read_checkpoint(tmp_path, request, rehash=True)


def test_stable_seeds_and_selection():
    assert batch_seed(42, ["a", "b"]) == batch_seed(42, ["a", "b"])
    assert batch_seed(42, ["a", "b"]) != batch_seed(42, ["b", "a"])
    assert ordered_ids(["a", "b", "c"], 42, "x") == ordered_ids(["c", "a", "b"], 42, "x")


def test_incremental_persistence_and_no_completed_overwrite(tmp_path, settings):
    r = Run.create(tmp_path, settings, {"kind": "test"})
    assert Run.create(tmp_path, settings, {"kind": "test"}).id != r.id
    with pytest.raises(RuntimeError, match="interruption"):
        with r.active():
            r.record_metrics({"seen": 1})
            raise RuntimeError("interruption")
    copy = Run.open(tmp_path, r.id)
    assert copy.meta["status"] == "paused"
    assert copy.settings == settings
    with copy.active():
        copy.finish("Ready")
    assert "seen" in copy.verify_artifact("metrics.json").read_text()
    with pytest.raises(WspError, match="Completed"):
        with copy.active():
            pass
    (copy.path / "metrics.json").write_bytes(b"{}")
    with pytest.raises(WspError, match="modified"):
        copy.verify_artifact("metrics.json")


def test_jsonl_resumes_after_torn_tail(tmp_path):
    path = tmp_path / "run.jsonl"
    append_jsonl(path, [{"sample_id": "first"}])
    with path.open("ab") as f:
        f.write(b'{"incomplete:')
    assert read_jsonl(path) == [{"sample_id": "first"}]
    append_jsonl(path, [{"sample_id": "second"}])
    assert [r["sample_id"] for r in read_jsonl(path)] == ["first", "second"]
