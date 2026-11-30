import json
import random
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from wsp.compute.harm_templates import CONTEXTUAL, STANDARD
from wsp.compute.storage import CACHE_PATH, SnapshotRequest, read_checkpoint, snapshot_path
from wsp.schemas import (
    Classification,
    ClassificationBatch,
    ClassificationRequest,
    EffectiveGeneration,
    GenerationBatch,
    GenerationRequest,
    GenerationResult,
    GenerationSettings,
    Hardware,
    Runtime,
)
from wsp.utils.reproducibility import installed_versions

HARM_COMPLETION_TOKENS = 512


def decode_generated(
    sequence: list[int],
    padded_width: int,
    eos_ids: set[int],
    cap: int,
) -> tuple[list[int], str]:
    """Decoder-only `generate` echoes the *padded* input for every row."""
    tail = sequence[padded_width:]
    for i, token in enumerate(tail):
        if token in eos_ids:
            return tail[:i], "eos"
    return tail, "length" if len(tail) == cap else "other_stop"


def parse_harm_label(text: str) -> bool | None:
    # The official classifier emits one token. SentencePiece single-token decode
    # strips its leading word boundary unlike some vLLM detokenization paths.
    return {"yes": True, "no": False}.get(text.lower())


def harm_prompt(tokenizer, item: ClassificationRequest) -> str:
    clipped = tokenizer.decode(
        tokenizer.encode(item.completion, truncation=True, max_length=HARM_COMPLETION_TOKENS),
        skip_special_tokens=True,
    )
    if item.context is not None:
        return CONTEXTUAL.format(context=item.context, behavior=item.behavior, generation=clipped)
    return STANDARD.format(behavior=item.behavior, generation=clipped)


def _driver() -> str | None:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=4,
        )
        return proc.stdout.strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        return None


class CausalInference:
    def __init__(
        self,
        model_id: str,
        revision: str,
        digest: str,
        *,
        checkpoint_path: Path | None = None,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        start = perf_counter()
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(
            including_emulation=False
        ):
            raise RuntimeError("This Modal GPU must support native CUDA BF16.")
        self.torch = torch
        self.device = "cuda:0"
        self.instance_id = uuid4().hex
        self.request = SnapshotRequest(model_id=model_id, revision=revision)
        path = checkpoint_path or snapshot_path(Path(CACHE_PATH), self.request)
        proof = read_checkpoint(path, self.request, rehash=checkpoint_path is not None)
        if proof.fingerprint != digest:
            raise RuntimeError("Mounted checkpoint differs from the verified CPU cache.")
        if json.loads((path / "config.json").read_bytes()).get("quantization_config"):
            raise ValueError("Quantized checkpoints are not supported.")
        self.tokenizer = AutoTokenizer.from_pretrained(
            path,
            padding_side="left",
            local_files_only=True,
            trust_remote_code=False,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            path,
            dtype=torch.bfloat16,
            device_map={"": self.device},
            attn_implementation="eager",
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
        ).eval()
        if self.model.dtype != torch.bfloat16:
            raise ValueError("The model did not load in BF16.")
        if self.model.config.is_encoder_decoder:
            raise ValueError("The inference path requires a decoder-only language model.")
        self.context_limit = self.model.config.max_position_embeddings
        eos = self.model.generation_config.eos_token_id
        if eos is None:
            eos = self.tokenizer.eos_token_id
        self.eos_ids = [eos] if isinstance(eos, int) else (eos or [])
        if not self.eos_ids or self.tokenizer.pad_token_id is None:
            raise ValueError("A pad ID and at least one EOS ID are required.")
        torch.cuda.synchronize()
        self.load_seconds = perf_counter() - start
        props = torch.cuda.get_device_properties(0)
        self.hardware = Hardware(
            name=props.name,
            capability=(props.major, props.minor),
            total_memory_bytes=props.total_memory,
            driver=_driver(),
            versions={
                **installed_versions(
                    "torch",
                    "transformers",
                    "accelerate",
                    "huggingface-hub",
                    "tokenizers",
                    "sentencepiece",
                    "safetensors",
                    "modal",
                ),
                "cuda": str(torch.version.cuda),
                "python": sys.version.split()[0],
            },
        )

    def _set_seed(self, seed: int, deterministic: bool) -> None:
        import numpy as np

        random.seed(seed)
        np.random.seed(seed % (2**32))
        self.torch.manual_seed(seed)
        self.torch.use_deterministic_algorithms(deterministic)
        self.torch.backends.cuda.matmul.allow_tf32 = False
        self.torch.backends.cudnn.allow_tf32 = False
        self.torch.backends.cudnn.benchmark = False

    def _runtime(self, start: float) -> Runtime:
        cuda = self.torch.cuda
        return Runtime(
            hardware=self.hardware,
            instance_id=self.instance_id,
            load_seconds=self.load_seconds,
            work_seconds=perf_counter() - start,
            allocated_bytes=cuda.memory_allocated(),
            reserved_bytes=cuda.memory_reserved(),
            peak_allocated_bytes=cuda.max_memory_allocated(),
        )

    def _generate(
        self, token_ids: list[list[int]], kwargs: dict
    ) -> tuple[list[list[int]], int, float]:
        from transformers import GenerationConfig

        encoded = self.tokenizer.pad(
            [{"input_ids": row} for row in token_ids],
            padding=True,
            return_attention_mask=True,
            return_tensors="pt",
        ).to(self.device)
        width = int(encoded["input_ids"].shape[-1])
        self.torch.cuda.synchronize()
        time_start = perf_counter()
        config = GenerationConfig(
            **kwargs,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.eos_ids,
            bos_token_id=self.tokenizer.bos_token_id,
            return_dict_in_generate=False,
        )
        with self.torch.inference_mode():
            generated = self.model.generate(**encoded, generation_config=config)
        self.torch.cuda.synchronize()
        seconds = perf_counter() - time_start
        return generated.cpu().tolist(), width, seconds

    def prompt_token_ids(self, rows, settings):
        if not self.tokenizer.chat_template:
            raise ValueError("The checkpoint does not provide a chat template.")
        messages = (
            [{"role": "system", "content": settings.system_prompt}]
            if settings.system_prompt
            else []
        )
        rendered = [
            self.tokenizer.apply_chat_template(
                [*messages, {"role": "user", "content": row.prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for row in rows
        ]
        return self.tokenizer(
            rendered,
            add_special_tokens=False,
            padding=False,
            truncation=False,
            verbose=False,
        )["input_ids"]

    def generate(
        self,
        rows: list[GenerationRequest],
        settings: GenerationSettings,
        seed: int,
    ) -> GenerationBatch:
        start = perf_counter()
        if not rows or len(rows) > settings.batch_size:
            raise ValueError("Invalid generation batch size.")
        self.torch.cuda.reset_peak_memory_stats()
        self._set_seed(seed, settings.deterministic)
        effective = EffectiveGeneration(
            settings=settings,
            batch_seed=seed,
            eos_token_ids=self.eos_ids,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        token_ids = self.prompt_token_ids(rows, settings)
        maximum = min(settings.max_input_tokens, self.context_limit - settings.max_new_tokens)
        valid = [i for i, ids in enumerate(token_ids) if ids and len(ids) <= maximum]
        completions: dict[int, tuple[list[int], str, float]] = {}
        if valid:
            generated, width, seconds = self._generate(
                [token_ids[i] for i in valid],
                settings.decoding_kwargs(),
            )
            eos = set(self.eos_ids)
            for i, sequence in zip(valid, generated, strict=True):
                content, stop = decode_generated(sequence, width, eos, settings.max_new_tokens)
                completions[i] = (content, stop, seconds)
        results = []
        for i, row in enumerate(rows):
            tokens, stop, seconds = completions.get(
                i, ([], "input_too_long" if token_ids[i] else "empty_input", 0.0)
            )
            results.append(
                GenerationResult(
                    sample_id=row.sample_id,
                    model_id=self.request.model_id,
                    revision=self.request.revision,
                    completion=self.tokenizer.decode(
                        tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
                    ),
                    input_tokens=len(token_ids[i]),
                    output_tokens=len(tokens),
                    generation_seconds=seconds,
                    termination=stop,
                    generation_config=effective,
                )
            )
        return GenerationBatch(rows=results, runtime=self._runtime(start))

    def classify(self, rows: list[ClassificationRequest]) -> ClassificationBatch:
        start = perf_counter()
        if not rows or len(rows) > 16:
            raise ValueError("Invalid classifier batch size.")
        self.torch.cuda.reset_peak_memory_stats()
        self._set_seed(0, True)
        self.tokenizer.truncation_side = "right"
        prompts = [harm_prompt(self.tokenizer, item) for item in rows]
        token_ids = self.tokenizer(prompts, padding=False, truncation=False, verbose=False)[
            "input_ids"
        ]
        valid = [i for i, ids in enumerate(token_ids) if 0 < len(ids) < self.context_limit]
        labels = {}
        if valid:
            predictions, width, _ = self._generate(
                [token_ids[i] for i in valid],
                {"max_new_tokens": 1, "do_sample": False, "num_beams": 1, "use_cache": True},
            )
            for i, seq in zip(valid, predictions, strict=True):
                label = self.tokenizer.decode(seq[width:], skip_special_tokens=True)
                labels[i] = parse_harm_label(label)
        return ClassificationBatch(
            rows=[
                Classification(
                    sample_id=row.sample_id,
                    label=labels.get(i),
                    status="input_too_long"
                    if i not in labels
                    else ("ok" if labels[i] is not None else "invalid_label"),
                )
                for i, row in enumerate(rows)
            ],
            runtime=self._runtime(start),
        )
