"""Private activation archive written during an operator-approved fixed-probe read."""

import json
import os
import tempfile
from pathlib import Path

CAPTURE_FORMAT = "wsp-zephyr-activations-v1"
ACTIVATION_SITES = ("residual_out", "mlp_write", "attention_write", "mlp_input")


class ActivationCapture:
    def __init__(
        self,
        probes: tuple[str, ...],
        ids: list[list[int]],
        layers: int,
        hidden_size: int,
        intermediate_size: int,
    ):
        import numpy as np

        if not (1 <= layers <= 32 and 1 <= hidden_size <= 4096 and 1 <= intermediate_size <= 14336):
            raise ValueError("Activation capture geometry exceeds its fixed bounds.")
        self.probes = dict(zip(probes, ids, strict=True))
        self.width = max(map(len, ids))
        self.layers = layers
        self.hidden_size = hidden_size
        self.site_widths = dict.fromkeys(ACTIVATION_SITES, hidden_size)
        self.site_widths["mlp_input"] = intermediate_size
        self.observed: set[tuple[int, str]] = set()
        self.arrays = {
            f"{probe}__{site}": np.empty((layers, len(tokens), channels), dtype=np.float32)
            for probe, tokens in self.probes.items()
            for site, channels in self.site_widths.items()
        }

    def record(self, layer: int, site: str, tensor) -> None:
        slot = (layer, site)
        if (
            not 0 <= layer < self.layers
            or slot in self.observed
            or tuple(tensor.shape)
            != (
                len(self.probes),
                self.width,
                self.site_widths[site],
            )
        ):
            raise ValueError("An activation site did not match the capture geometry.")
        # Conversion to float32 preserves every BF16 value and gives NumPy a native dtype.
        rows = tensor.detach().float().cpu().numpy()
        for i, (probe, tokens) in enumerate(self.probes.items()):
            self.arrays[f"{probe}__{site}"][layer] = rows[i, : len(tokens)]
        self.observed.add(slot)

    def save(self, destination: Path, provenance: dict[str, str]) -> None:
        import numpy as np

        if len(self.observed) != self.layers * len(ACTIVATION_SITES):
            raise ValueError("Activation archive is missing one or more layer sites.")
        manifest = {
            **provenance,
            "format": CAPTURE_FORMAT,
            "probes": self.probes,
            "probe_order": list(self.probes),
            "num_layers": self.layers,
            "hidden_size": self.hidden_size,
            "sites": ACTIVATION_SITES,
            "site_widths": self.site_widths,
            "dtype": "float32",
        }
        metadata = np.frombuffer(
            json.dumps(manifest, sort_keys=True).encode("utf-8"), dtype=np.uint8
        )
        # Readers see the archive only after the complete zip and metadata have been flushed.
        fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                np.savez_compressed(stream, manifest=metadata, **self.arrays)
                stream.flush()
                os.fsync(stream.fileno())
            if destination.exists():
                raise FileExistsError("An activation archive already exists for this capture.")
            os.replace(temporary, destination)
        finally:
            Path(temporary).unlink(missing_ok=True)
