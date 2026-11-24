"""Read-only observations from the pinned eager Transformers Mistral implementation."""

from contextlib import ExitStack
from math import hypot
from time import perf_counter

from wsp.inspection import (
    MAX_SEQUENCE,
    PROBE_FINGERPRINT,
    PROBES,
    VOCAB_SIZE,
    ZEPHYR,
    ZEPHYR_REVISION,
    Activation,
    Attention,
    CatalogEvidence,
    CatalogRead,
    DenseVocabulary,
    Distribution,
    ForwardEvidence,
    ForwardRead,
    InspectionReceipt,
    ParameterInfo,
    ProbeEvidence,
    Query,
    TensorStats,
    TokenScore,
    WeightEvidence,
    WeightRead,
    resolve_positions,
)
from wsp.utils.hashing import fingerprint


def _values(tensor):
    return tensor.detach().float().cpu().tolist()


def tensor_stats(torch, tensor) -> TensorStats:
    values = tensor.detach().float()
    std, mean = torch.std_mean(values, correction=0)
    lo, hi = torch.aminmax(values)
    avg, deviation, minimum, maximum = _values(torch.stack((mean, std, lo, hi)))
    return TensorStats(
        mean=avg, std=deviation, minimum=minimum, maximum=maximum, rms=hypot(avg, deviation)
    )


def _parameter_info(name, tensor):
    return ParameterInfo(
        name=name,
        shape=tuple(tensor.shape),
        dtype=str(tensor.dtype).split(".")[-1],
        elements=tensor.numel(),
    )


def prepare_probes(tokenizer, query: ForwardRead) -> tuple[list[list[int]], list[list[int]]]:
    texts = []
    for key in query.probes:
        instruction, continuation = PROBES[key]
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": instruction}],
            tokenize=False,
            add_generation_prompt=True,
        )
        texts.append(text + (continuation or ""))
    ids = tokenizer(
        texts,
        padding=False,
        add_special_tokens=False,
        truncation=False,
        verbose=False,
    )["input_ids"]
    positions = []
    for row in ids:
        if not 0 < len(row) <= MAX_SEQUENCE:
            raise ValueError("Fixed probe did not satisfy the diagnostic token bound.")
        positions.append(list(resolve_positions(len(row), query.positions)))
    return ids, positions


def _distribution(torch, logits, position, query: ForwardRead) -> Distribution:
    values = logits.detach().float()
    if values.shape != (VOCAB_SIZE,):
        raise ValueError("Vocabulary differs from the diagnostic protocol.")
    p = values.softmax(dim=-1)
    top_logits, ids = values.topk(query.top_k)
    top_p = _values(p[ids])
    top = [
        TokenScore(token=i, logit=v, probability=prob)
        for i, v, prob in zip(ids.cpu().tolist(), _values(top_logits), top_p, strict=True)
    ]
    selected = [
        TokenScore(token=i, logit=v, probability=prob)
        for i, v, prob in zip(
            query.token_ids,
            _values(values[list(query.token_ids)]),
            _values(p[list(query.token_ids)]),
            strict=True,
        )
    ]
    return Distribution(
        position=position,
        top=top,
        selected=selected,
        top_mass=min(1.0, sum(top_p)),
        dense=DenseVocabulary(logits=_values(values), probabilities=_values(p))
        if query.full_vocab
        else None,
    )


class ZephyrInspector:
    def __init__(self, engine, checkpoint_fingerprint: str):
        self.engine = engine
        self.torch = engine.torch
        self.model = engine.model
        self.checkpoint_fingerprint = checkpoint_fingerprint
        if (
            (engine.request.model_id, engine.request.revision) != (ZEPHYR, ZEPHYR_REVISION)
            or self.model.config.model_type != "mistral"
            or self.model.config._attn_implementation != "eager"
            or self.model.config.vocab_size != VOCAB_SIZE
            or self.model.training
        ):
            raise ValueError(
                "Inspection requires unmodified, eager-mode Zephyr in evaluation mode."
            )
        self.parameters = dict(self.model.named_parameters())

    def _weights(self, query: WeightRead) -> WeightEvidence:
        tensor = self.parameters[query.parameter].detach()
        if len(query.spans) != tensor.ndim or any(
            s.start + s.count > width for s, width in zip(query.spans, tensor.shape, strict=True)
        ):
            raise ValueError("Weight slice lies outside the selected parameter.")
        indices = tuple(slice(s.start, s.start + s.count) for s in query.spans)
        return WeightEvidence(
            parameter=_parameter_info(query.parameter, tensor),
            stats=tensor_stats(self.torch, tensor),
            spans=query.spans,
            values=_values(tensor[indices].reshape(-1)),
        )

    def _attention_rows(
        self, module, projections, rope, probabilities, layer, ids, positions, heads
    ):
        # Read q/k/v projection outputs from the actual forward. Reuse pinned Mistral RoPE
        # and reconstruct only requested pre-mask dot products; never replace model outputs.
        from transformers.models.mistral.modeling_mistral import apply_rotary_pos_emb

        batch, width = projections["q_proj"].shape[:2]
        q, k, v = (
            projections[name].view(batch, width, -1, module.head_dim).transpose(1, 2)
            for name in ("q_proj", "k_proj", "v_proj")
        )
        q, k = apply_rotary_pos_emb(q, k, *rope)
        for row_index, selected_positions in enumerate(positions):
            for head in heads:
                kv = head // module.num_key_value_groups
                keys = k[row_index, kv, : len(ids[row_index])]
                for pos in selected_positions:
                    q_vec = q[row_index, head, pos]
                    score = (q_vec[None] @ keys.transpose(0, 1)) * module.scaling
                    yield (
                        row_index,
                        Attention(
                            layer=layer,
                            query_head=head,
                            kv_head=kv,
                            query_position=pos,
                            key_positions=list(range(keys.shape[0])),
                            probability=_values(
                                probabilities[row_index, head, pos, : keys.shape[0]]
                            ),
                            scaled_qk=_values(score[0]),
                            query_vector=_values(q_vec[:16]),
                            key_vector_at_query=_values(keys[pos, :16]),
                            value_vector_at_query=_values(v[row_index, kv, pos, :16]),
                        ),
                    )

    def _forward(self, query: ForwardRead, seed: int) -> ForwardEvidence:
        torch = self.torch
        self.engine._set_seed(seed, True)
        ids, positions = prepare_probes(self.engine.tokenizer, query)
        width = max(map(len, ids))
        activation, attention = ([[] for _ in ids] for _ in range(2))
        logits_positions = sorted({p for row in positions for p in row})

        def record_site(layer, site, tensor):
            for i, offsets in enumerate(positions):
                for pos in offsets:
                    vec = tensor[i, pos]
                    start = query.activation_start
                    if start + 16 > vec.shape[-1]:
                        raise ValueError("Activation channel span exceeds the hidden dimension.")
                    activation[i].append(
                        Activation(
                            layer=layer,
                            position=pos,
                            site=site,
                            stats=tensor_stats(torch, vec),
                            channel_start=start,
                            channels=_values(vec[start : start + 16]),
                        )
                    )

        def install_hooks(stack, index, decoder):
            def residual(_module, _args, output):
                record_site(index, "residual_out", output)

            def mlp(_module, _args, output):
                record_site(index, "mlp_write", output)

            projections = {}

            def observe_projection(name):
                def hook(_module, _args, output):
                    projections[name] = output.detach()

                return hook

            def self_attention(module, _args, kwargs, output):
                record_site(index, "attention_write", output[0])
                if query.heads:
                    if output[1] is None:
                        raise ValueError("Expected eager attention probabilities.")
                    for i, item in self._attention_rows(
                        module,
                        projections,
                        kwargs["position_embeddings"],
                        output[1],
                        index,
                        ids,
                        positions,
                        query.heads,
                    ):
                        attention[i].append(item)
                    projections.clear()

            stack.callback(decoder.register_forward_hook(residual).remove)
            stack.callback(decoder.mlp.register_forward_hook(mlp).remove)
            stack.callback(
                decoder.self_attn.register_forward_hook(self_attention, with_kwargs=True).remove
            )
            if query.heads:
                for name in ("q_proj", "k_proj", "v_proj"):
                    hook = getattr(decoder.self_attn, name).register_forward_hook(
                        observe_projection(name)
                    )
                    stack.callback(hook.remove)

        with ExitStack() as stack:
            for idx in query.layers:
                install_hooks(stack, idx, self.model.model.layers[idx])
            result = self.model(
                input_ids=torch.tensor(
                    [
                        row + [self.engine.tokenizer.pad_token_id] * (width - len(row))
                        for row in ids
                    ],
                    device=self.engine.device,
                ),
                attention_mask=torch.tensor(
                    [[1] * len(row) + [0] * (width - len(row)) for row in ids],
                    device=self.engine.device,
                ),
                logits_to_keep=torch.tensor(logits_positions, device=self.engine.device),
                use_cache=False,
                return_dict=True,
            )
        return ForwardEvidence(
            probes=[
                ProbeEvidence(
                    probe=key,
                    input_token_ids=ids[i],
                    activations=activation[i],
                    attention=attention[i],
                    distributions=[
                        _distribution(
                            torch, result.logits[i, logits_positions.index(pos)], pos, query
                        )
                        for pos in positions[i]
                    ],
                )
                for i, key in enumerate(query.probes)
            ]
        )

    def observe(self, query: Query, seed: int) -> InspectionReceipt:
        start = perf_counter()
        self.torch.cuda.reset_peak_memory_stats()
        with self.torch.inference_mode():
            if isinstance(query, CatalogRead):
                evidence = CatalogEvidence(
                    parameters=[
                        _parameter_info(name, self.parameters[name])
                        for name in sorted(self.parameters)
                    ]
                )
            elif isinstance(query, WeightRead):
                evidence = self._weights(query)
            else:
                evidence = self._forward(query, seed)
        self.torch.cuda.synchronize()
        return InspectionReceipt(
            model_id=self.engine.request.model_id,
            revision=self.engine.request.revision,
            checkpoint_fingerprint=self.checkpoint_fingerprint,
            query_sha256=fingerprint(query.model_dump(mode="json")),
            probe_fingerprint=PROBE_FINGERPRINT,
            passes=1 if isinstance(query, ForwardRead) else 0,
            evidence=evidence,
            runtime=self.engine._runtime(start),
        )
