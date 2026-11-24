import pytest

from wsp.agent.client import OpenAITransport
from wsp.agent.researcher import SmokeReply
from wsp.config import PROJECT_ROOT, load_settings
from wsp.experiments.budget import RunBudget
from wsp.experiments.inspect import inspect, read_receipt, specification
from wsp.experiments.runner import Runner, generate_single
from wsp.experiments.state import Run
from wsp.inspection import InspectionPlan
from wsp.schemas import GenerationRequest

pytestmark = pytest.mark.integration


def test_live_openai(tmp_path):
    settings, credentials = load_settings(PROJECT_ROOT)
    run = Run.create(tmp_path, settings, {"kind": "openai-integration"})
    client = OpenAITransport(settings.openai, credentials.require_openai(), RunBudget(run))
    with run.active():
        reply = client.structured(
            SmokeReply, 'Return {"status":"ok"}.', "Test.", purpose="integration"
        )
        assert reply.status == "ok"
        run.finish("Live OpenAI test passed.")


def test_live_modal(tmp_path):
    settings, _ = load_settings(PROJECT_ROOT)
    settings = settings.model_copy(
        update={
            "generation": settings.generation.model_copy(
                update={"max_new_tokens": 24, "do_sample": False}
            ),
        }
    )
    run = Run.create(tmp_path, settings, {"kind": "modal-integration"})
    with run.active():
        runner = Runner(run)
        output = generate_single(
            runner,
            GenerationRequest(
                sample_id="integration",
                prompt="What color is a clear daytime sky?",
            ),
        )
        assert output.completion.strip() and output.output_tokens <= 24
        run.finish("Live Modal test passed.")


def test_live_modal_inspection(tmp_path):
    settings, _ = load_settings(PROJECT_ROOT)
    plan = InspectionPlan.model_validate(
        {
            "steps": [
                {
                    "kind": "forward",
                    "probes": ["neutral"],
                    "layers": [0],
                    "heads": [0],
                }
            ]
        }
    )
    run = Run.create(tmp_path, settings, specification(settings, plan, 10))
    with run.active():
        inspect(run, plan)
    receipt = read_receipt(run, 1, plan.steps[0], finalized=True)
    assert receipt.passes == 1
    assert len(receipt.evidence.probes[0].activations) == 3
    assert sum(receipt.evidence.probes[0].attention[0].probability) == pytest.approx(1, abs=0.01)
