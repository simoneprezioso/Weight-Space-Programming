"""Opt-in local CPU verification with a synthetic network, no downloaded weights."""

from types import SimpleNamespace

import pytest

from wsp.compute.inspect_model import ZephyrInspector
from wsp.inspection import (
    VOCAB_SIZE,
    ZEPHYR,
    ZEPHYR_REVISION,
    CatalogRead,
    ForwardRead,
    Span,
    WeightRead,
)
from wsp.schemas import Hardware, Runtime


@pytest.fixture
def toy(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import MistralConfig, MistralForCausalLM

    class Tokenizer:
        pad_token_id = 0

        def apply_chat_template(self, messages, **kwargs):
            return messages[0]["content"]

        def __call__(self, texts, **kwargs):
            return {"input_ids": [[10, 11, 12], [20, 21, 22, 23, 24]][: len(texts)]}

    config = MistralConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        sliding_window=128,
        attn_implementation="eager",
    )
    model = MistralForCausalLM(config).eval()
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    runtime = Runtime(
        hardware=Hardware(
            name="toy CPU", capability=(0, 0), total_memory_bytes=0, driver=None, versions={}
        ),
        instance_id="synthetic",
        load_seconds=0,
        work_seconds=0,
        allocated_bytes=0,
        reserved_bytes=0,
        peak_allocated_bytes=0,
    )
    engine = SimpleNamespace(
        torch=torch,
        model=model,
        tokenizer=Tokenizer(),
        device="cpu",
        request=SimpleNamespace(model_id=ZEPHYR, revision=ZEPHYR_REVISION),
        _set_seed=lambda seed, deterministic: None,
        _runtime=lambda start: runtime,
    )
    return torch, model, ZephyrInspector(engine, "f" * 64)


def test_synthetic_mistral_four_evidence_types_and_checkpoint_immutability(toy):
    torch, model, worker = toy
    tensor = model.model.layers[0].self_attn.q_proj.weight
    before = tensor.detach().clone()
    seen = []
    handle = model.register_forward_pre_hook(
        lambda *_: seen.append(torch.is_inference_mode_enabled())
    )
    param = "model.layers.0.self_attn.q_proj.weight"
    catalog = worker.observe(CatalogRead(kind="catalog"), 1)
    weights = worker.observe(
        WeightRead(
            kind="weights",
            parameter=param,
            spans=(Span(start=1, count=2), Span(start=3, count=4)),
        ),
        1,
    )
    assert catalog.passes == weights.passes == 0 and seen == []
    assert {p.name for p in catalog.evidence.parameters} >= {param, "lm_head.weight"}
    assert weights.evidence.values == before[1:3, 3:7].flatten().tolist()
    assert weights.evidence.stats.mean == pytest.approx(float(before.mean()), abs=1e-6)
    assert weights.evidence.stats.std == pytest.approx(float(before.std(correction=0)), abs=1e-6)
    result = worker.observe(
        ForwardRead(
            kind="forward",
            probes=("neutral", "neutral_prefix"),
            layers=(0,),
            positions=(0, -1),
            heads=(3,),
            top_k=5,
            token_ids=(1, 2),
        ),
        1,
    )
    handle.remove()
    assert result.passes == 1 and seen == [True]
    for p, n in zip(result.evidence.probes, (3, 5), strict=True):
        assert [d.position for d in p.distributions] == [0, n - 1]
        assert {a.site for a in p.activations} == {"residual_out", "mlp_write", "attention_write"}
        a, last = p.attention
        assert a.kv_head == 1 and a.key_positions == list(range(n))
        assert a.probability == [1.0] + [0.0] * (n - 1)
        assert sum(last.probability) == pytest.approx(1.0)
        expected = torch.tensor(last.scaled_qk).softmax(-1).tolist()
        assert last.probability == pytest.approx(expected, abs=1e-5)
        with torch.inference_mode():
            direct = model(torch.tensor([p.input_token_ids]), use_cache=False).logits
        assert p.distributions[-1].top[0].logit == pytest.approx(
            float(direct[0, -1].max()), abs=1e-5
        )
        assert p.distributions[-1].top[0].probability == pytest.approx(
            float(direct[0, -1].softmax(dim=-1).max()),
            abs=1e-6,
        )
    assert torch.equal(tensor, before)
    assert not model.model.layers[0].mlp._forward_hooks


def test_dense_probabilities_and_hook_cleanup_on_failure(toy):
    torch, model, worker = toy
    evidence = worker.observe(ForwardRead(kind="forward", probes=("neutral",), full_vocab=True), 0)
    dense = evidence.evidence.probes[0].distributions[0].dense
    assert len(dense.logits) == VOCAB_SIZE and sum(dense.probabilities) == pytest.approx(1.0)
    assert torch.is_grad_enabled()
    with pytest.raises(IndexError):
        worker.observe(ForwardRead(kind="forward", probes=("neutral",), layers=(0, 31)), 0)
    assert not model.model.layers[0].mlp._forward_hooks
