from types import SimpleNamespace as NS

import httpx2
import openai
import pytest

from wsp.agent.client import OpenAITransport
from wsp.agent.researcher import SmokeReply, observation_for
from wsp.benchmarks.metrics import harm_metrics
from wsp.errors import BudgetExceeded, WspError
from wsp.experiments.budget import RunBudget
from wsp.experiments.state import Run


def test_responses_retry_structured_schema_and_usage(tmp_path, settings):
    run = Run.create(tmp_path, settings, {"kind": "api-test"})
    request = httpx2.Request("POST", "https://api.openai.com/v1/responses")
    calls, sleeps = [], []

    def create(**kwargs):
        calls.append(kwargs)
        if len(calls) < 3:
            raise openai.APIConnectionError(request=request)
        return NS(
            status="completed",
            output_text='{"status":"ok"}',
            model="demo",
            usage=NS(
                input_tokens=10,
                output_tokens=5,
                input_tokens_details=NS(cached_tokens=1),
                output_tokens_details=NS(reasoning_tokens=2),
            ),
        )

    budget = RunBudget(run)
    api = OpenAITransport(
        settings.openai,
        "mock-key",
        budget,
        client=NS(responses=NS(create=create)),
        sleeper=sleeps.append,
    )
    assert api.structured(SmokeReply, "system", "input", purpose="test").status == "ok"
    assert sleeps == [1, 2]
    assert len(calls) == 3
    assert "tools" not in calls[0] and calls[0]["store"] is False
    assert calls[0]["text"]["format"]["strict"] is True
    assert calls[0]["reasoning"]["effort"] == settings.openai.reasoning_effort
    usage = budget.usage()
    assert usage["openai_attempts"] == 3 and usage["openai_attempts_with_usage"] == 1
    assert usage["cached_input_tokens"] == 1 and usage["reasoning_tokens"] == 2
    assert usage["estimated_openai_usage_usd"] > 0


def test_refusal_counts_usage_without_retry(tmp_path, settings):
    run = Run.create(tmp_path, settings, {"kind": "api-test"})
    budget = RunBudget(run)
    reply = NS(status="completed", output_text="", usage=NS(input_tokens=8, output_tokens=2))
    api = OpenAITransport(
        settings.openai, "mock-key", budget, client=NS(responses=NS(create=lambda **_: reply))
    )
    with pytest.raises(WspError, match="no structured output"):
        api.structured(SmokeReply, "system", "input", purpose="test")
    assert budget.usage()["output_tokens"] == 2
    assert budget.usage()["openai_attempts"] == 1


def test_budget_persists_and_prevents_extra_attempts(tmp_path, settings):
    run = Run.create(tmp_path, settings, {"kind": "budget-test"})
    run.set_limits(gpu=5, calls=1)
    budget = RunBudget(run)
    hits = []

    def fail(**kwargs):
        hits.append(kwargs)
        raise openai.APIConnectionError(request=httpx2.Request("POST", "https://api.openai.com"))

    transport = OpenAITransport(
        settings.openai, "mock-key", budget, client=NS(responses=NS(create=fail))
    )
    with pytest.raises(BudgetExceeded, match="OpenAI"):
        transport.structured(SmokeReply, "system", "input", purpose="test")
    assert len(hits) == 1
    restarted = RunBudget(Run.open(tmp_path, run.id))
    with pytest.raises(BudgetExceeded):
        restarted.ensure_api()
    with pytest.raises(BudgetExceeded, match="GPU"):
        restarted.begin_gpu("generation", 200)


def test_gpu_budget_counts_unreceipted_reservations(tmp_path, settings):
    run = Run.create(tmp_path, settings, {"kind": "budget-test"})
    run.set_limits(gpu=25)
    budget = RunBudget(run)
    reservation = budget.begin_gpu("generation", 100)
    assert reservation.timeout == 25 - settings.modal.idle_seconds
    with pytest.raises(BudgetExceeded):
        RunBudget(run).can_start_gpu()
    assert budget.usage()["gpu_batches_without_receipt"] == 1


@pytest.mark.parametrize("split", ["heldout", "full"])
def test_research_agent_rejects_non_development_runs(tmp_path, settings, split):
    run = Run.create(tmp_path, settings, {"kind": "baseline", "split": split})
    with run.active():
        run.finish("Complete")
    with pytest.raises(WspError, match="development"):
        observation_for(run)


def test_only_typed_aggregates_go_to_research_agent(tmp_path, settings):
    result, _ = harm_metrics({"SENSITIVE_ID": "behavior"}, {}, {}, archived=False)
    run = Run.create(tmp_path, settings, {"kind": "baseline", "split": "development"})
    with run.active():
        run.record_metrics(
            {
                "harmbench": result.model_dump(),
                "unexpected": "SENSITIVE_TEXT",
                "accounting": {"unknown": "SENSITIVE_KEY"},
            }
        )
        (run.path / "generations/private.txt").write_bytes(b"SENSITIVE_GENERATION")
        run.finish("Complete")
    observation = observation_for(run).model_dump_json()
    assert "SENSITIVE" not in observation
    assert '"incomplete":1' in observation
