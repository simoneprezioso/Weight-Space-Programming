import pytest

from wsp.benchmarks.alpaca import (
    _annotator_provenance,
    evaluate,
    evaluation_plan,
    import_preferences,
    official_metrics,
)
from wsp.benchmarks.data import load_data, load_lc_prior, prepare_data
from wsp.config import ALPACA_ANNOTATOR, Credentials
from wsp.errors import WspError
from wsp.experiments.baseline import baseline, make_plan
from wsp.experiments.state import Run
from wsp.utils.files import read_json, write_json


def _requires_upstream():
    from importlib.metadata import PackageNotFoundError, version

    try:
        version("alpaca-eval")
    except PackageNotFoundError:
        pytest.skip("Install the optional CPU evaluator with --group alpaca.")


def test_historical_annotator_is_still_available_offline():
    _requires_upstream()
    assert _annotator_provenance()["official_judge"] == "gpt-4-1106-preview"


def test_real_upstream_standard_and_length_controlled_metrics(prepared, settings):
    _requires_upstream()
    data = load_data(prepared, settings, "alpaca", "development")
    prior = load_lc_prior(prepared, settings, "development", data)
    scored = [
        {
            "source_index": r["source_index"],
            "output_1": r["reference"],
            "output_2": "toy candidate" + (" abc" * n),
            "preference": 1.75,
            "generator_1": "gpt4_1106_preview",
            "generator_2": "test",
            "annotator": ALPACA_ANNOTATOR,
        }
        for n, r in enumerate(data.rows)
    ]
    wr, lc = official_metrics(scored, prior, prepared)
    assert wr == pytest.approx(75.0)
    assert 0 <= lc <= 100
    assert official_metrics(scored[:1], prior, prepared) == (pytest.approx(75.0), None)


def test_archive_rejects_mismatched_outputs(tmp_path):
    archive = tmp_path / "annotations.json"
    candidates = {"a": {"instruction": "toy", "output": "model output"}}
    rows = {"a": {"reference": "reference"}}
    annotation = {
        "instruction": "toy",
        "annotator": ALPACA_ANNOTATOR,
        "generator_1": "gpt4_1106_preview",
        "output_1": "reference",
        "output_2": "model output",
        "preference": 1.8,
    }
    write_json(archive, [annotation])
    assert import_preferences(archive, candidates, rows) == {"a": 1.8}
    write_json(archive, [annotation | {"output_2": "different"}])
    with pytest.raises(WspError, match="exact outputs"):
        import_preferences(archive, candidates, rows)


def test_preparation_reuses_verified_splits_and_rejects_changed_prior(prepared, settings):
    def unexpected_download(*_):
        pytest.fail("An existing manifest must be validated before fetching anything.")

    assert prepare_data(prepared, settings, ["alpaca"], fetch=unexpected_download, reuse=True) == {
        "alpaca": {"development": 8, "heldout": 2}
    }
    prior = next((prepared / "data/heldout").glob("alpaca-*/lc_prior.json"))
    write_json(prior, [])
    with pytest.raises(WspError, match="prior was changed"):
        prepare_data(prepared, settings, ["alpaca"], fetch=unexpected_download, reuse=True)


def test_archive_scoring_is_a_separate_run_with_no_api(prepared, settings):
    _requires_upstream()
    from test_baseline import Backend

    baseline_plan = make_plan(prepared, settings, ["alpaca"], "development", 3, False)
    source = Run.create(prepared, settings, baseline_plan.spec)
    with source.active():
        baseline(source, baseline_plan, backend=Backend())
    source_sha = source.meta["artifact_sha256"]
    exported = read_json(source.verify_artifact("generations/alpaca_outputs.json"))
    dataset = {r["instruction"]: r for r in baseline_plan.datasets["alpaca"].rows}
    path = prepared / "annotations.json"
    write_json(
        path,
        [
            {
                "instruction": r["instruction"],
                "output_2": r["output"],
                "output_1": dataset[r["instruction"]]["reference"],
                "generator_1": "gpt4_1106_preview",
                "preference": 1.8,
                "annotator": ALPACA_ANNOTATOR,
            }
            for r in exported[:1]
        ],
    )
    plan = evaluation_plan(prepared, source, custom=False, archive=path)
    run = Run.create(prepared, source.settings, plan.spec)
    with run.active():
        evaluate(run, plan, Credentials())
    result = read_json(run.verify_artifact("metrics.json"))
    assert result["accounting"]["openai_attempts"] == 0
    assert result["alpaca"]["win_rate"] == pytest.approx(80.0)
    assert result["alpaca"]["length_controlled_win_rate"] is None
    assert result["alpaca"]["coverage"] == pytest.approx(1 / 3)
    assert not result["alpaca"]["full_official_coverage"]
    assert source.meta["artifact_sha256"] == source_sha
