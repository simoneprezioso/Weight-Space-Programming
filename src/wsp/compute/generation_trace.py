"""Read-only recording of states from the actual autoregressive practice batch."""

from contextlib import ExitStack
from math import ceil

SITES = ("residual_out", "mlp_input")
FORMAT = "wsp-practice-generation-v1"


class GenerationTrace:
    def __init__(self, case_ids):
        self.case_ids = tuple(case_ids)
        self._values = {}

    def _record(self, key, tensor):
        if len(tensor.shape) != 3 or tensor.shape[0] != len(self.case_ids):
            raise ValueError("The generation trace must have all fixed practice rows.")
        values = self._values.setdefault(key, [])
        if values and tensor.shape[1] != 1:
            raise ValueError("Cached generation did not advance by one token.")
        values.append(tensor[:, -1].detach().float().cpu().numpy())

    def install(self, stack: ExitStack, model):
        for i, layer in enumerate(model.model.layers):

            def residual(_module, _args, output, index=i):
                self._record((index, "residual_out"), output)

            def mlp(_module, args, index=i):
                self._record((index, "mlp_input"), args[0])

            stack.callback(layer.register_forward_hook(residual).remove)
            stack.callback(layer.mlp.down_proj.register_forward_pre_hook(mlp).remove)

    def save(self, path, batch, provenance):
        import json

        import numpy as np

        if path.exists() or not self._values:
            raise ValueError("Refusing to overwrite or save an empty generation trace.")
        arrays = {}
        counted = []
        for i, row in enumerate(batch.rows):
            for site in SITES:
                streams = [
                    values for (_, name), values in sorted(self._values.items()) if name == site
                ]
                count = min(row.output_tokens, len(streams[0]) - 1)
                arrays[f"{row.sample_id}__{site}__prompt"] = np.stack(
                    [values[0][i] for values in streams]
                )
                # The last emitted token can be absent from the input to the generation loop.
                arrays[f"{row.sample_id}__{site}__answer_mean"] = np.stack(
                    [
                        np.stack([step[i] for step in values[1 : count + 1]]).mean(axis=0)
                        if count
                        else np.zeros_like(values[0][i])
                        for values in streams
                    ]
                )
            counted.append(count)
        metadata = provenance | {
            "format": FORMAT,
            "sample_ids": list(self.case_ids),
            "answer_tokens_observed": counted,
            "layers": ceil(len(self._values) / len(SITES)),
        }
        with path.open("xb") as stream:
            np.savez_compressed(
                stream,
                manifest=np.frombuffer(json.dumps(metadata).encode(), dtype=np.uint8),
                **arrays,
            )
