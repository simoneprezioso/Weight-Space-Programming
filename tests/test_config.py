from pathlib import Path

import pytest
from pydantic import ValidationError

from wsp.config import Credentials, load_settings
from wsp.errors import WspError


def test_config_defaults(settings):
    assert settings.target.model_id == "HuggingFaceH4/zephyr-7b-beta"
    assert len(settings.target.revision) == 40
    assert settings.modal.gpu == "L40S"
    assert settings.openai.model == "gpt-6.2-sol"
    assert settings.openai.reasoning_effort == "high"
    assert settings.budgets.max_openai_calls == 40
    assert "temperature" not in settings.generation.decoding_kwargs()


def test_env_overrides_and_no_secret_in_config(tmp_path, settings, monkeypatch):
    (tmp_path / ".env").write_text(
        "OPENAI_API_KEY=private-test\nMODAL_GPU=A100\nHF_TOKEN=hf-test\nTARGET_MODEL_REVISION=\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("MAX_GPU_SECONDS", "80")
    config, creds = load_settings(tmp_path)
    assert config.modal.gpu == "A100"
    assert config.target.revision == settings.target.revision
    assert config.budgets.max_gpu_seconds == 80
    assert creds.require_openai() == "private-test"
    assert "private-test" not in config.model_dump_json()
    assert "private-test" not in repr(creds)


def test_missing_credentials():
    creds = Credentials()
    assert creds.hf_token is None
    with pytest.raises(WspError, match="OPENAI_API_KEY"):
        creds.require_openai()
    with pytest.raises(WspError, match="ALPACA_EVAL_OPENAI_API_KEY"):
        creds.require_openai(judge=True)
    with pytest.raises(WspError, match="ALPACA_EVAL_OPENAI_API_KEY"):
        Credentials(openai_key="one").require_openai(judge=True)
    with pytest.raises(WspError, match="must differ"):
        Credentials(openai_key="same", judge_key="same").require_openai(judge=True)
    assert Credentials(openai_key="one", judge_key="two").require_openai(judge=True) == "two"


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("MODEL_DTYPE", "float32", "target.dtype"),
        ("TARGET_MODEL_REVISION", "main", "target.revision"),
        ("MAX_GPU_SECONDS", "-1", "budgets.max_gpu_seconds"),
        ("MODAL_GPU", "A100:2", "modal.gpu"),
        ("OPENAI_REASONING_EFFORT", "none", "nonzero"),
    ],
)
def test_invalid_env(tmp_path, settings, monkeypatch, key, value, match):
    monkeypatch.setenv(key, value)
    with pytest.raises(WspError, match=match):
        load_settings(tmp_path)


def test_nondefault_model_does_not_inherit_wrong_pin(tmp_path, settings, monkeypatch):
    monkeypatch.setenv("TARGET_MODEL", "other/model")
    monkeypatch.setenv("OPENAI_MODEL", "other-model")
    s, _ = load_settings(tmp_path)
    assert s.target.revision is None
    assert s.openai.usd_per_million is None


def test_config_validation_fails_closed(tmp_path, settings):
    invalid = settings.generation.model_dump() | {"top_p": 2}
    with pytest.raises(ValidationError):
        type(settings.generation).model_validate(invalid)
    with pytest.raises(WspError, match="Cannot read YAML"):
        load_settings(tmp_path, Path("does-not-exist.yml"))
