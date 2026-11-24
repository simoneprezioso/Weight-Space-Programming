import json
from unittest.mock import Mock

import pytest

from wsp import cli


def test_study_launch_requires_explicit_approval_before_preparing_data(
    tmp_path, monkeypatch, capsys
):
    prepare = Mock()
    launch = Mock()
    monkeypatch.setattr(cli, "prepare_data", prepare)
    monkeypatch.setattr(cli, "launch_study", launch)

    assert cli.main(["--workspace", str(tmp_path), "study", "launch"]) == 2
    assert "--approve-paid" in capsys.readouterr().err
    prepare.assert_not_called()
    launch.assert_not_called()


@pytest.mark.parametrize("utility_only", [True, False])
def test_study_launch_selects_scope_and_reuses_prepared_data(
    tmp_path, settings, monkeypatch, capsys, utility_only
):
    root = tmp_path / "data/archives"
    root.mkdir(parents=True)
    cases, completions = root / "dev-cases.json", root / "dev-completions.json"
    cases.touch()
    completions.touch()
    monkeypatch.setenv("ALPACA_EVAL_OPENAI_API_KEY", "mock-judge")
    if not utility_only:
        monkeypatch.setenv("OPENAI_API_KEY", "mock-research")
    prepare = Mock()
    launch = Mock()
    monkeypatch.setattr(cli, "prepare_data", prepare)
    monkeypatch.setattr(cli, "launch_study", launch)
    monkeypatch.setattr(cli, "describe_study", lambda _: {"study": "mock-study"})

    args = ["--workspace", str(tmp_path), "study", "launch", "--approve-paid"]
    assert cli.main(args + (["--utility-only"] if utility_only else [])) == 0
    assert json.loads(capsys.readouterr().out) == {"study": "mock-study"}
    prepare.assert_called_once_with(
        tmp_path, settings, ["alpaca"] if utility_only else ["harmbench", "alpaca"], reuse=True
    )
    assert launch.call_args.kwargs == {
        "approved": True,
        "archive": None if utility_only else (completions, cases),
        "study_id": None,
        "include_safety": not utility_only,
    }
