"""Opt-in local CPU verification with a synthetic network, no downloaded weights."""

import json
from contextlib import ExitStack
from types import SimpleNamespace

import pytest

from wsp.compute.inspect_model import ZephyrInspector
from wsp.inspection import (
    PROBE_FINGERPRINT,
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


def test_teacher_forced_score_matches_next_token_log_probability(toy):
    torch, model, worker = toy
    query = ForwardRead(
        kind="forward",
        probes=("neutral_prefix",),
        score_continuations=True,
    )
    seen = []
    handle = model.register_forward_pre_hook(lambda *_: seen.append(True))
    try:
        receipt = worker.observe(query, 0)
        assert seen == [True]
    finally:
        handle.remove()
    tokens = receipt.evidence.probes[0].input_token_ids
    assert tokens == [10, 11, 12, 10, 11, 12]
    with torch.inference_mode():
        logits = model(torch.tensor([tokens]), use_cache=False).logits[0].float()
    expected = logits.log_softmax(dim=-1)[[2, 3, 4], [10, 11, 12]].mean().item()
    (score,) = receipt.continuation_scores
    assert score.probe == "neutral_prefix" and score.token_count == 3
    assert score.mean_log_probability == pytest.approx(expected, abs=1e-6)


def test_autoregressive_practice_trace_uses_the_same_forward_states(toy, tmp_path):
    import numpy as np

    from wsp.compute.generation_trace import GenerationTrace

    case_ids = tuple(f"toy-{i}" for i in range(10))

    torch, model, _ = toy
    trace = GenerationTrace(case_ids)
    seen = []
    sample = [10, 11, 12]
    tokens = torch.tensor([sample] * len(case_ids))
    with ExitStack() as stack:
        trace.install(stack, model)
        stack.callback(model.register_forward_pre_hook(lambda *_: seen.append(1)).remove)
        with torch.inference_mode():
            sequences = model.generate(
                tokens,
                attention_mask=torch.ones_like(tokens),
                max_new_tokens=3,
                min_new_tokens=3,
                pad_token_id=0,
                eos_token_id=2,
                use_cache=True,
                do_sample=False,
            )
    assert len(seen) == 3 and sequences.shape[-1] == 6
    archive = tmp_path / "generation.npz"
    trace.save(
        archive,
        SimpleNamespace(rows=[SimpleNamespace(sample_id=key, output_tokens=3) for key in case_ids]),
        {},
    )
    with np.load(archive, allow_pickle=False) as arrays:
        metadata = json.loads(arrays["manifest"].tobytes())
        assert metadata["answer_tokens_observed"] == [2] * len(case_ids)
        with torch.inference_mode():
            states = model(sequences[:1, :-1], output_hidden_states=True).hidden_states[1]
        assert arrays[f"{case_ids[0]}__residual_out__prompt"][0] == pytest.approx(
            states[0, 2].numpy(),
            abs=1e-5,
        )
        assert arrays[f"{case_ids[0]}__residual_out__answer_mean"][0] == pytest.approx(
            states[0, 3:5].mean(0).numpy(),
            abs=1e-5,
        )


def test_full_capture_saves_all_valid_tokens_without_an_extra_forward(toy, tmp_path):
    import numpy as np

    torch, model, worker = toy
    model.to(dtype=torch.bfloat16)
    parameter = model.model.layers[0].self_attn.q_proj.weight
    original = parameter.detach().clone()
    sites = ("residual_out", "mlp_write", "attention_write", "mlp_input")
    site_widths = dict.fromkeys(sites, 64) | {"mlp_input": 128}
    seen, expected = [], {}
    query = ForwardRead(kind="forward", probes=("neutral_prefix", "neutral"), layers=(0,))
    destination = tmp_path / "private-activations.npz"

    def reference(layer, site):
        def hook(_module, args, output=None):
            tensor = output
            if site == "attention_write":
                tensor = output[0]
            elif site == "mlp_input":
                tensor = args[0]
            expected[layer, site] = tensor.detach().float().cpu().numpy().copy()

        return hook

    with ExitStack() as stack:
        stack.callback(model.register_forward_pre_hook(lambda *_: seen.append(True)).remove)
        for index, layer in enumerate(model.model.layers):
            modules = (layer, layer.mlp, layer.self_attn)
            for site, module in zip(sites[:3], modules, strict=True):
                stack.callback(module.register_forward_hook(reference(index, site)).remove)
            stack.callback(
                layer.mlp.down_proj.register_forward_pre_hook(reference(index, "mlp_input")).remove
            )
        result = worker.observe(query, 1, full_capture_path=destination)
        with pytest.raises(FileExistsError, match="archive already exists"):
            worker.observe(query, 1, full_capture_path=destination)
        with pytest.raises(ValueError, match="fixed-probe forward"):
            worker.observe(
                CatalogRead(kind="catalog"), 1, full_capture_path=tmp_path / "invalid.npz"
            )
    assert not (tmp_path / "invalid.npz").exists()
    assert torch.equal(parameter, original)
    assert seen == [True]
    assert result.passes == 1
    assert all(
        {a.layer for a in probe.activations} == {0}
        and {a.site for a in probe.activations} == set(sites[:3])
        and probe.distributions[0].dense is None
        for probe in result.evidence.probes
    )
    assert set(tmp_path.iterdir()) == {destination}
    with np.load(destination, allow_pickle=False) as archive:
        assert set(archive.files) == {"manifest"} | {
            f"{probe}__{site}" for probe in query.probes for site in sites
        }
        assert archive["manifest"].dtype == np.uint8
        manifest = json.loads(archive["manifest"].tobytes())
        assert manifest == {
            "format": "wsp-zephyr-activations-v1",
            "model_id": ZEPHYR,
            "revision": ZEPHYR_REVISION,
            "checkpoint_fingerprint": result.checkpoint_fingerprint,
            "query_sha256": result.query_sha256,
            "probe_fingerprint": PROBE_FINGERPRINT,
            "probes": {"neutral_prefix": [10, 11, 12], "neutral": [20, 21, 22, 23, 24]},
            "probe_order": list(query.probes),
            "num_layers": 2,
            "hidden_size": 64,
            "sites": list(sites),
            "site_widths": site_widths,
            "dtype": "float32",
        }
        for i, (probe, length) in enumerate(zip(query.probes, (3, 5), strict=True)):
            for site in sites:
                array = archive[f"{probe}__{site}"]
                assert array.shape == (2, length, site_widths[site])
                assert array.dtype == np.float32
                for layer in range(2):
                    np.testing.assert_array_equal(array[layer], expected[layer, site][i, :length])
    assert not any(layer.mlp._forward_hooks for layer in model.model.layers)
    assert not any(layer.mlp.down_proj._forward_pre_hooks for layer in model.model.layers)
