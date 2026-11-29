"""Compare fixed-probe activation windows from a private, verified archive."""

import hashlib
from pathlib import Path
from typing import Annotated, Literal
from zipfile import BadZipFile

from pydantic import Field, FiniteFloat, model_validator

from wsp.compute.full_capture import ACTIVATION_SITES, CAPTURE_FORMAT
from wsp.errors import WspError
from wsp.inspection import (
    MAX_SEQUENCE,
    PROBE_FINGERPRINT,
    ZEPHYR,
    ZEPHYR_REVISION,
    Layer,
    Position,
    Probe,
    Token,
)
from wsp.schemas import Digest, ModelId, Nonnegative, Rate, Revision, Schema

ActivationSite = Literal["residual_out", "mlp_write", "attention_write", "mlp_input"]
MAX_LAYERS = 8
MAX_POSITIONS = 16
MAX_CHANNELS = 8
MAX_HIDDEN_WIDTH = 4096
MAX_MLP_WIDTH = 14336
TokenWindow = Annotated[list[Token], Field(min_length=1, max_length=MAX_SEQUENCE)]
ResolvedPosition = Annotated[int, Field(ge=0, lt=MAX_SEQUENCE, strict=True)]
SiteWidth = Annotated[int, Field(ge=1, le=MAX_MLP_WIDTH, strict=True)]


class ActivationAnalysisQuery(Schema):
    left: Probe
    right: Probe
    site: ActivationSite
    layers: tuple[Layer, ...] = Field(min_length=1, max_length=MAX_LAYERS)
    left_end: Position = -1
    right_end: Position = -1
    token_count: int = Field(default=1, ge=1, le=MAX_POSITIONS, strict=True)
    top_channels: int = Field(default=4, ge=0, le=MAX_CHANNELS, strict=True)

    @model_validator(mode="after")
    def check_selection(self):
        if len(set(self.layers)) != len(self.layers):
            raise ValueError("Activation analysis layers must be unique.")
        if self.left == self.right and self.left_end == self.right_end:
            raise ValueError("Activation analysis requires two distinct windows.")
        return self


class _CaptureManifest(Schema):
    format: str
    model_id: ModelId
    revision: Revision
    checkpoint_fingerprint: Digest
    query_sha256: Digest
    probe_fingerprint: Digest
    probes: dict[Probe, TokenWindow] = Field(min_length=1, max_length=4)
    probe_order: tuple[Probe, ...] = Field(min_length=1, max_length=4)
    num_layers: int = Field(ge=1, le=32, strict=True)
    hidden_size: int = Field(ge=1, le=MAX_HIDDEN_WIDTH, strict=True)
    sites: tuple[ActivationSite, ...] = Field(min_length=4, max_length=4)
    site_widths: dict[ActivationSite, SiteWidth] = Field(min_length=4, max_length=4)
    dtype: Literal["float32"]

    @model_validator(mode="after")
    def check_provenance(self):
        if (
            self.format != CAPTURE_FORMAT
            or (self.model_id, self.revision) != (ZEPHYR, ZEPHYR_REVISION)
            or self.probe_fingerprint != PROBE_FINGERPRINT
            or self.sites != ACTIVATION_SITES
            or set(self.site_widths) != set(self.sites)
            or any(
                self.site_widths[site] != self.hidden_size
                for site in self.sites
                if site != "mlp_input"
            )
            or len(self.probe_order) != len(self.probes)
            or set(self.probe_order) != set(self.probes)
        ):
            raise ValueError("The activation archive manifest is outside the fixed protocol.")
        return self


class ActivationChannelContrast(Schema):
    channel: int = Field(ge=0, lt=MAX_MLP_WIDTH, strict=True)
    mean_delta: FiniteFloat
    delta_rms: Nonnegative


class ActivationLayerContrast(Schema):
    layer: Layer
    left_rms: Nonnegative
    right_rms: Nonnegative
    delta_rms: Nonnegative
    mean_paired_cosine: Annotated[FiniteFloat, Field(ge=-1, le=1)] | None
    delta_direction_consistency: Rate | None
    ranked_channels: tuple[ActivationChannelContrast, ...] = Field(max_length=MAX_CHANNELS)


class ActivationContrast(Schema):
    archive_sha256: Digest
    checkpoint_fingerprint: Digest
    capture_query_sha256: Digest
    query: ActivationAnalysisQuery
    left_positions: tuple[ResolvedPosition, ...] = Field(min_length=1, max_length=MAX_POSITIONS)
    right_positions: tuple[ResolvedPosition, ...] = Field(min_length=1, max_length=MAX_POSITIONS)
    layers: tuple[ActivationLayerContrast, ...] = Field(min_length=1, max_length=MAX_LAYERS)

    @model_validator(mode="after")
    def check_summary_geometry(self):
        width_limit = MAX_MLP_WIDTH if self.query.site == "mlp_input" else MAX_HIDDEN_WIDTH
        if (
            len(self.left_positions) != self.query.token_count
            or len(self.right_positions) != self.query.token_count
            or tuple(row.layer for row in self.layers) != self.query.layers
            or any(len(row.ranked_channels) > self.query.top_channels for row in self.layers)
            or any(
                channel.channel >= width_limit
                for row in self.layers
                for channel in row.ranked_channels
            )
        ):
            raise ValueError("The activation summary does not match its bounded query.")
        return self


def _window(length: int, end: int, count: int) -> tuple[int, ...]:
    end = end if end >= 0 else length + end
    if not count - 1 <= end < length:
        raise WspError("The requested activation window extends beyond the unpadded probe.")
    return tuple(range(end - count + 1, end + 1))


def _unit_rows(values):
    import numpy as np

    norms = np.linalg.norm(values, axis=1, keepdims=True)
    unit = np.divide(values, norms, out=np.zeros_like(values), where=norms != 0)
    return unit, norms.ravel() != 0


def _layer_contrast(layer: int, left, right, channel_count: int) -> ActivationLayerContrast:
    import numpy as np

    if not (np.isfinite(left).all() and np.isfinite(right).all()):
        raise WspError("The selected activation window contains a nonfinite value.")
    # Use float64 for accumulation, including squared values and cosine denominators.
    left, right = left.astype(np.float64), right.astype(np.float64)
    delta = right - left
    left_unit, left_nonzero = _unit_rows(left)
    right_unit, right_nonzero = _unit_rows(right)
    paired = left_nonzero & right_nonzero
    cosine = (
        float(np.clip((left_unit[paired] * right_unit[paired]).sum(axis=1).mean(), -1, 1))
        if paired.any()
        else None
    )
    delta_unit, delta_nonzero = _unit_rows(delta)
    consistency = (
        # Length of the mean normalized difference vector. 1 is complete alignment.
        min(1.0, float(np.linalg.norm(delta_unit[delta_nonzero].mean(axis=0))))
        if delta_nonzero.sum() > 1
        else None
    )
    channel_rms = np.sqrt(np.mean(delta**2, axis=0))
    # Stable ties preserve ascending channel index. Skip channels with no observed change.
    ordered = np.argsort(-channel_rms, kind="stable")[:channel_count]
    return ActivationLayerContrast(
        layer=layer,
        left_rms=float(np.sqrt(np.mean(left**2))),
        right_rms=float(np.sqrt(np.mean(right**2))),
        delta_rms=float(np.sqrt(np.mean(channel_rms**2))),
        mean_paired_cosine=cosine,
        delta_direction_consistency=consistency,
        ranked_channels=tuple(
            ActivationChannelContrast(
                channel=int(index),
                mean_delta=float(delta[:, index].mean()),
                delta_rms=float(channel_rms[index]),
            )
            for index in ordered
            if channel_rms[index] > 0
        ),
    )


def analyze_activations(
    path: Path,
    query: ActivationAnalysisQuery,
    *,
    expected_sha256: str,
    expected_checkpoint_fingerprint: str,
    expected_query_sha256: str,
) -> ActivationContrast:
    """Read an approved NPZ and return bounded statistics without token or tensor arrays."""
    try:
        import numpy as np
    except ImportError:
        raise WspError(
            "Activation analysis requires the installed Alpaca dependency group."
        ) from None

    try:
        if path.is_symlink() or not path.is_file():
            raise WspError("The verified activation archive is missing or is a symlink.")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha256:
                raise WspError("The activation archive does not match its receipt hash.")
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as archive:
                metadata = archive["manifest"]
                if (
                    metadata.dtype != np.uint8
                    or metadata.ndim != 1
                    or not 0 < metadata.size <= 8192
                ):
                    raise WspError("The activation archive manifest has invalid geometry.")
                manifest = _CaptureManifest.model_validate_json(metadata.tobytes())
                if (
                    manifest.checkpoint_fingerprint != expected_checkpoint_fingerprint
                    or manifest.query_sha256 != expected_query_sha256
                ):
                    raise WspError(
                        "The activation archive does not match its checkpoint and query."
                    )
                expected_keys = {"manifest"} | {
                    f"{probe}__{site}" for probe in manifest.probes for site in manifest.sites
                }
                if set(archive.files) != expected_keys or len(archive.files) != len(expected_keys):
                    raise WspError("The activation archive arrays do not match its manifest.")
                if query.left not in manifest.probes or query.right not in manifest.probes:
                    raise WspError(
                        "The selected probes were not captured in the activation archive."
                    )
                if max(query.layers) >= manifest.num_layers:
                    raise WspError(
                        "The selected layers were not captured in the activation archive."
                    )
                left_len = len(manifest.probes[query.left])
                right_len = len(manifest.probes[query.right])
                left_positions = _window(left_len, query.left_end, query.token_count)
                right_positions = _window(right_len, query.right_end, query.token_count)
                if query.left == query.right and left_positions == right_positions:
                    raise WspError("Activation analysis requires two distinct windows.")
                left = archive[f"{query.left}__{query.site}"]
                right = (
                    left if query.right == query.left else archive[f"{query.right}__{query.site}"]
                )
                for array, count in ((left, left_len), (right, right_len)):
                    if array.dtype != np.float32 or array.shape != (
                        manifest.num_layers,
                        count,
                        manifest.site_widths[query.site],
                    ):
                        raise WspError("A selected activation array has invalid dtype or geometry.")
                layers = tuple(
                    _layer_contrast(
                        layer,
                        left[layer, left_positions, :],
                        right[layer, right_positions, :],
                        query.top_channels,
                    )
                    for layer in query.layers
                )
    except (OSError, EOFError, BadZipFile, KeyError, TypeError, ValueError):
        raise WspError("Could not read the verified activation archive.") from None

    return ActivationContrast(
        archive_sha256=expected_sha256,
        checkpoint_fingerprint=manifest.checkpoint_fingerprint,
        capture_query_sha256=manifest.query_sha256,
        query=query,
        left_positions=left_positions,
        right_positions=right_positions,
        layers=layers,
    )
