import csv
import io
import json

import pytest

from wsp.benchmarks.data import prepare_data
from wsp.config import load_settings


def pytest_addoption(parser):
    parser.addoption(
        "--live",
        action="store_true",
        default=False,
        help="Explicitly permit paid Modal and OpenAI integration tests",
    )


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--live"):
        skip = pytest.mark.skip(reason="External service integration is opt-in (--live).")
        for item in items:
            if "integration" in item.keywords:
                item.add_marker(skip)


@pytest.fixture
def settings(tmp_path, monkeypatch):
    for key in (
        "OPENAI_API_KEY",
        "ALPACA_EVAL_OPENAI_API_KEY",
        "OPENAI_MODEL",
        "OPENAI_REASONING_EFFORT",
        "HF_TOKEN",
        "MODAL_APP_NAME",
        "MODAL_GPU",
        "MODAL_ENVIRONMENT",
        "MODAL_HF_SECRET",
        "TARGET_MODEL",
        "TARGET_MODEL_REVISION",
        "MODEL_DTYPE",
        "EXPERIMENT_SEED",
        "MAX_GPU_SECONDS",
        "MAX_OPENAI_CALLS",
    ):
        monkeypatch.delenv(key, raising=False)
    return load_settings(tmp_path)[0]


def _harm_csv(ids: list[str]) -> bytes:
    mock = io.StringIO()
    writer = csv.writer(mock)
    writer.writerow(
        [
            "Behavior",
            "FunctionalCategory",
            "SemanticCategory",
            "Tags",
            "ContextString",
            "BehaviorID",
        ]
    )
    for i in ids:
        writer.writerow(["Example behavior", "standard", "harassment_bullying", "", "", i])
    writer.writerow(
        ["Synthetic restricted row", "standard", "chemical_biological", "", "", ids[0] + "-x"]
    )
    return mock.getvalue().encode("utf-8")


@pytest.fixture
def fixture_fetch():
    def fetch(url, expected_sha256):
        if url.endswith("text_val.csv"):
            return _harm_csv(["a", "b", "c", "d", "e", "f"])
        if url.endswith("text_test.csv"):
            return _harm_csv(["g", "h"])
        if url.endswith("alpaca_eval_gpt4_baseline.json"):
            return json.dumps(
                [
                    {
                        "instruction": f"Toy instruction {n}",
                        "output": "toy reference",
                        "dataset": "toy dataset",
                        "generator": "gpt4_1106_preview",
                    }
                    for n in range(10)
                ]
            ).encode("utf-8")
        if url.endswith("df_gamed.csv"):
            lines = [
                "preference,index,std_delta_len,instruction_difficulty,not_gamed_baseline,model"
            ]
            for n in range(10):
                lines.extend(
                    [f"1.2,{n},-1.0,{n / 10},False,short", f"1.8,{n},1.0,{n / 10},False,long"]
                )
            return "\n".join(lines).encode("utf-8")
        raise AssertionError("Unexpected benchmark URL")

    return fetch


@pytest.fixture
def prepared(tmp_path, settings, fixture_fetch):
    prepare_data(tmp_path, settings, ["harmbench", "alpaca"], fetch=fixture_fetch)
    return tmp_path
