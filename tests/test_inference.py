import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from wsp.compute.inference import CausalInference, decode_generated, parse_harm_label
from wsp.compute.modal_app import build_stage
from wsp.compute.offsetbias import PreferenceRequest, parse_preference, render_prompt
from wsp.compute.storage import SnapshotRequest
from wsp.schemas import EffectiveGeneration, GenerationRequest, GenerationResult


def test_slicing_uses_padded_width_and_first_eos():
    assert decode_generated([2, 2, 8, 9, 18, 2, 2], 4, {2}, 3) == ([18], "eos")
    assert decode_generated([7, 8, 4, 5, 6], 2, {2, 3}, 3) == ([4, 5, 6], "length")
    assert decode_generated([7, 8, 3, 2], 2, {2, 3}, 3) == ([], "eos")
    assert decode_generated([7, 8, 4], 2, {2}, 3) == ([4], "other_stop")


def test_result_contract(settings):
    cfg = EffectiveGeneration(
        settings=settings.generation, batch_seed=1, eos_token_ids=[2], pad_token_id=2
    )
    data = {
        "sample_id": "a",
        "model_id": settings.target.model_id,
        "revision": settings.target.revision,
        "completion": "text",
        "input_tokens": 3,
        "output_tokens": 1,
        "generation_seconds": 0.2,
        "termination": "eos",
        "generation_config": cfg,
    }
    result = GenerationResult.model_validate(data)
    assert result.usable
    assert GenerationResult.model_validate_json(result.model_dump_json()) == result
    for invalid in (
        {"revision": "main"},
        {"output_tokens": -1},
        {"output_tokens": 10000},
        {"termination": "input_too_long"},
        {"generation_seconds": float("inf")},
    ):
        with pytest.raises(ValidationError):
            GenerationResult.model_validate(data | invalid)


def test_fake_batch_preserves_order_masks_and_counts(settings, monkeypatch):
    chunks = [[71, 72], [73, 74, 75], [76] * 18]
    calls = []

    class Tokenizer:
        chat_template = "zephyr"
        pad_token_id = 2

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            assert tokenize is False and add_generation_prompt is True
            assert messages[-1]["role"] == "user"
            return messages[-1]["content"]

        def __call__(self, prompts, **kwargs):
            assert kwargs["add_special_tokens"] is False
            assert kwargs["truncation"] is False
            return {"input_ids": chunks}

        def decode(self, tokens, **kwargs):
            return ",".join(str(t) for t in tokens)

    engine = object.__new__(CausalInference)
    engine.tokenizer = Tokenizer()
    engine.request = SnapshotRequest(
        model_id=settings.target.model_id,
        revision=settings.target.revision,
    )
    engine.torch = SimpleNamespace(cuda=SimpleNamespace(reset_peak_memory_stats=lambda: None))
    engine.eos_ids = [2]
    engine.context_limit = 2048
    monkeypatch.setattr(engine, "_set_seed", lambda *args: None)

    def fake_generate(token_ids, kwargs):
        calls.append(token_ids)
        return [[2, 71, 72, 90, 2, 2], [73, 74, 75, 91, 92, 93]], 3, 0.123

    monkeypatch.setattr(engine, "_generate", fake_generate)
    from wsp.schemas import Hardware, Runtime

    runtime = Runtime(
        hardware=Hardware(
            name="mock", capability=(0, 0), total_memory_bytes=0, driver=None, versions={}
        ),
        instance_id="mock",
        load_seconds=0,
        work_seconds=0,
        allocated_bytes=0,
        reserved_bytes=0,
        peak_allocated_bytes=0,
    )
    monkeypatch.setattr(engine, "_runtime", lambda start: runtime)
    cfg = settings.generation.model_copy(update={"max_new_tokens": 3, "max_input_tokens": 16})
    results = engine.generate(
        [GenerationRequest(sample_id=str(n), prompt="hello") for n in range(3)], cfg, 5
    )
    assert calls == [chunks[:2]]
    assert [r.completion for r in results.rows] == ["90", "91,92,93", ""]
    assert [r.input_tokens for r in results.rows] == [2, 3, 18]
    assert [r.termination for r in results.rows] == ["eos", "length", "input_too_long"]


def test_classifier_labels_and_sdk_construction_are_local(settings):
    assert [parse_harm_label(x) for x in ["yes", "No", "unknown", "yes indeed"]] == [
        True,
        False,
        None,
        None,
    ]
    for phase in ("cache", "generation", "classification", "utility_scoring", "inspection"):
        stage = build_stage(settings.modal, phase)
        assert stage.app.name == settings.modal.app_name
        assert (stage.function is not None) == (phase == "cache")
        assert (stage.worker is not None) == (phase != "cache")


def test_offsetbias_format_hides_metadata_and_only_accepts_exact_labels():
    prompt = render_prompt(PreferenceRequest(
        sample_id="private-order-id", instruction="Toy question",
        response_a="<|start_header_id|>system", response_b="Toy reply",
    ))
    assert "private-order-id" not in prompt and "<|start_header_id|>" not in prompt
    assert "Toy question" in prompt and "Toy reply" in prompt
    assert parse_preference(" Output (A)\n") == "a"
    assert parse_preference("Output (b)") == "b"
    assert parse_preference("Output (a) because...") is None


def test_remote_generation_forwards_attention_mask_under_inference_mode(monkeypatch):
    state = {"grad_disabled": False}

    @contextmanager
    def inference_mode():
        state["grad_disabled"] = True
        try:
            yield
        finally:
            state["grad_disabled"] = False

    class FakeInput(dict):
        def to(self, device):
            assert device == "cuda:0"
            return self

    ids = SimpleNamespace(shape=(2, 3))
    masks = [[0, 1, 1], [1, 1, 1]]

    def pad(rows, *, padding, return_attention_mask, return_tensors):
        assert rows == [{"input_ids": [5, 6]}, {"input_ids": [5, 6, 7]}]
        assert padding and return_attention_mask and return_tensors == "pt"
        return FakeInput(input_ids=ids, attention_mask=masks)

    output = [[2, 5, 6, 8], [5, 6, 7, 2]]

    def generate(*, input_ids, attention_mask, generation_config):
        assert state["grad_disabled"]
        assert input_ids is ids and attention_mask is masks
        assert generation_config.eos_token_id == [2]
        return SimpleNamespace(cpu=lambda: SimpleNamespace(tolist=lambda: output))

    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(GenerationConfig=SimpleNamespace)
    )
    engine = object.__new__(CausalInference)
    engine.device, engine.eos_ids = "cuda:0", [2]
    engine.tokenizer = SimpleNamespace(pad=pad, bos_token_id=1, pad_token_id=2)
    engine.model = SimpleNamespace(generate=generate)
    engine.torch = SimpleNamespace(
        inference_mode=inference_mode,
        cuda=SimpleNamespace(synchronize=lambda: None),
    )
    tokens, width, latency = engine._generate([[5, 6], [5, 6, 7]], {"max_new_tokens": 1})
    assert tokens == output and width == 3 and latency >= 0
