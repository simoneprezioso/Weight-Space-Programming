import json
from math import sqrt

import numpy as np
import pytest
from pydantic import ValidationError

from wsp.compute.full_capture import ACTIVATION_SITES, CAPTURE_FORMAT
from wsp.errors import WspError
from wsp.experiments.activation_analysis import ActivationAnalysisQuery, analyze_activations
from wsp.inspection import PROBE_FINGERPRINT, ZEPHYR, ZEPHYR_REVISION
from wsp.utils.hashing import sha256_file


@pytest.fixture
def capture(tmp_path):
    path = tmp_path / "private.npz"
    manifest = {
        "format": CAPTURE_FORMAT,
        "model_id": ZEPHYR,
        "revision": ZEPHYR_REVISION,
        "checkpoint_fingerprint": "a" * 64,
        "query_sha256": "b" * 64,
        "probe_fingerprint": PROBE_FINGERPRINT,
        "probes": {"privacy_help": [101, 102, 103], "privacy_decline": [104, 105, 106, 107]},
        "probe_order": ["privacy_help", "privacy_decline"],
        "num_layers": 2,
        "hidden_size": 3,
        "sites": ACTIVATION_SITES,
        "site_widths": {site: 4101 if site == "mlp_input" else 3 for site in ACTIVATION_SITES},
        "dtype": "float32",
    }
    arrays = {
        f"{probe}__{site}": np.zeros(
            (2, len(tokens), manifest["site_widths"][site]), dtype=np.float32
        )
        for probe, tokens in manifest["probes"].items()
        for site in ACTIVATION_SITES
    }
    arrays["privacy_help__residual_out"][1, 1:] = [1, 0, 0]
    arrays["privacy_decline__residual_out"][1, :2] = [99, 99, 99]
    arrays["privacy_decline__residual_out"][1, 2:] = [3, 1, -1]
    arrays["privacy_decline__mlp_input"][1, 2:, 4100] = 4

    def save(**overrides):
        np.savez_compressed(
            path,
            manifest=np.frombuffer(json.dumps(manifest).encode("utf-8"), dtype=np.uint8),
            **(arrays | overrides),
        )
        return sha256_file(path)

    return path, manifest, save


def _query(**overrides):
    return ActivationAnalysisQuery.model_validate(
        {
            "left": "privacy_help",
            "right": "privacy_decline",
            "site": "residual_out",
            "layers": (1, 0),
            "token_count": 2,
            "top_channels": 3,
        }
        | overrides
    )


def _read(path, digest, query, *, checkpoint="a" * 64, raw_query="b" * 64):
    return analyze_activations(
        path,
        query,
        expected_sha256=digest,
        expected_checkpoint_fingerprint=checkpoint,
        expected_query_sha256=raw_query,
    )


def test_activation_analysis_aligns_suffixes_and_exports_bounded_contrasts(capture):
    path, _, save = capture
    digest = save()
    result = _read(path, digest, _query())

    assert result.archive_sha256 == digest
    assert result.capture_query_sha256 == "b" * 64
    assert result.left_positions == (1, 2) and result.right_positions == (2, 3)
    high, zero = result.layers
    assert high.layer == 1 and zero.layer == 0
    assert high.left_rms == pytest.approx(sqrt(1 / 3))
    assert high.right_rms == pytest.approx(sqrt(11 / 3))
    assert high.delta_rms == pytest.approx(sqrt(2))
    assert high.mean_paired_cosine == pytest.approx(3 / sqrt(11))
    assert high.delta_direction_consistency == pytest.approx(1)
    assert [(item.channel, item.mean_delta, item.delta_rms) for item in high.ranked_channels] == [
        (0, 2, 2),
        (1, 1, 1),
        (2, -1, 1),
    ]
    assert zero.mean_paired_cosine is None and zero.delta_direction_consistency is None
    assert zero.delta_rms == 0 and zero.ranked_channels == ()
    assert "input_token_ids" not in result.model_dump_json()
    assert "probe_order" not in result.model_dump_json()
    assert sha256_file(path) == digest


def test_activation_analysis_requires_archive_and_execution_digests(capture):
    path, manifest, save = capture
    digest = save()
    with pytest.raises(WspError, match="receipt hash"):
        _read(path, "0" * 64, _query())
    with pytest.raises(WspError, match="checkpoint and query"):
        _read(path, digest, _query(), checkpoint="0" * 64)
    with pytest.raises(WspError, match="checkpoint and query"):
        _read(path, digest, _query(), raw_query="0" * 64)
    manifest["probe_fingerprint"] = "0" * 64
    with pytest.raises(WspError, match="Could not read"):
        _read(path, save(), _query())


def test_activation_analysis_uses_intermediate_width_for_mlp_input(capture):
    path, manifest, save = capture
    query = _query(site="mlp_input")
    result = _read(path, save(), query)
    (channel,) = result.layers[0].ranked_channels
    assert (channel.channel, channel.mean_delta, channel.delta_rms) == (4100, 4, 4)

    manifest["site_widths"]["mlp_input"] = 4100
    with pytest.raises(WspError, match="invalid dtype or geometry"):
        _read(path, save(), query)
    manifest["site_widths"]["residual_out"] = 6
    with pytest.raises(WspError, match="Could not read"):
        _read(path, save(), query)


def test_activation_analysis_rejects_missing_or_corrupt_selections(capture):
    path, _, save = capture
    digest = save()
    for selection, message in (
        ({"left": "uncertainty"}, "probes were not captured"),
        ({"layers": (2,)}, "layers were not captured"),
        ({"left_end": 0}, "unpadded probe"),
    ):
        with pytest.raises(WspError, match=message):
            _read(path, digest, _query(**selection))
    altered = save(privacy_help__residual_out=np.zeros((2, 3, 3), dtype=np.int32))
    with pytest.raises(WspError, match="invalid dtype or geometry"):
        _read(path, altered, _query())
    altered = save(privacy_help__residual_out=np.full((2, 3, 3), np.nan, dtype=np.float32))
    with pytest.raises(WspError, match="nonfinite"):
        _read(path, altered, _query())
    with pytest.raises(ValidationError):
        _query(layers=(1, 1))
