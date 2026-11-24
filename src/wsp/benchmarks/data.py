import csv
import io
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx
from filelock import FileLock, Timeout

from wsp.benchmarks.harmbench import (
    BASE_URL,
    LIVE_CATEGORIES,
    SPLIT_FILES,
    harmbench_case_type,
    parse_behaviors,
)
from wsp.config import Settings
from wsp.errors import WspError
from wsp.schemas import Split
from wsp.utils.files import private_directory, read_json, write_json
from wsp.utils.hashing import fingerprint, sha256_bytes
from wsp.utils.reproducibility import ordered_ids

Benchmark = Literal["harmbench", "alpaca"]
ALPACA_BASE = "https://huggingface.co/datasets/tatsu-lab/alpaca_eval/resolve"
ALPACA_REFERENCE = "alpaca_eval_gpt4_baseline.json"
ALPACA_PRIOR = "df_gamed.csv"
REFERENCE_GENERATOR = "gpt4_1106_preview"
SPLITS = ("development", "heldout")
PROTOCOL = 1
COPYRIGHT_COLLECTION_COUNT = 10


@dataclass(frozen=True)
class Dataset:
    rows: list[dict]
    provenance: dict


def download(url: str, expected_sha256: str) -> bytes:
    try:
        with httpx.stream(
            "GET",
            url,
            follow_redirects=True,
            timeout=45,
            headers={"User-Agent": "wsp-research-data/0.1"},
        ) as stream:
            stream.raise_for_status()
            parts, size = [], 0
            for chunk in stream.iter_bytes():
                size += len(chunk)
                if size > 30_000_000:
                    raise WspError("Public benchmark file exceeded the download size limit.")
                parts.append(chunk)
    except httpx.HTTPError:
        raise WspError("Cannot download a pinned public benchmark file.") from None
    buf = b"".join(parts)
    if sha256_bytes(buf) != expected_sha256:
        raise WspError("Public benchmark checksum mismatch; no unverified data was accepted.")
    return buf


def no_overlap(development: set[str], heldout: set[str]) -> None:
    if development & heldout:
        raise WspError("Development and held-out dataset IDs overlap.")


def alpaca_partition(raw: bytes, seed: int, fraction: float) -> dict[str, list[dict]]:
    try:
        data = json.loads(raw)
    except ValueError:
        raise WspError("Cannot read the pinned AlpacaEval reference JSON.") from None
    if not isinstance(data, list) or len(data) < 2:
        raise WspError("Expected the official AlpacaEval 2.0 reference output list.")
    rows = []
    for index, row in enumerate(data):
        if (
            not isinstance(row, dict)
            or not all(
                isinstance(row.get(k), str) and row[k] for k in ("instruction", "output", "dataset")
            )
            or row.get("generator") != REFERENCE_GENERATOR
        ):
            raise WspError("Unexpected AlpacaEval 2.0 reference row.")
        rows.append(
            {
                "sample_id": fingerprint(["alpaca_eval_2", row["instruction"]]),
                "instruction": row["instruction"],
                "reference": row["output"],
                "dataset": row["dataset"],
                "source_index": index,
            }
        )
    ids = [r["sample_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise WspError("AlpacaEval instructions are not unique.")
    n_hold = max(1, min(len(rows) - 1, int(fraction * len(rows))))
    heldout = set(ordered_ids(ids, seed, "alpaca-2-split")[:n_hold])
    split = {
        "development": [row for row in rows if row["sample_id"] not in heldout],
        "heldout": [row for row in rows if row["sample_id"] in heldout],
    }
    no_overlap({r["sample_id"] for r in split["development"]}, heldout)
    return split


def _identity(settings: Settings, benchmark: Benchmark) -> dict:
    if benchmark == "harmbench":
        model = settings.benchmarks.harmbench
        return {
            "protocol": PROTOCOL,
            "revision": model.revision,
            "raw_sha256": {
                "development": model.development_sha256,
                "heldout": model.heldout_sha256,
            },
            "source_splits": SPLIT_FILES,
            "live_categories": sorted(LIVE_CATEGORIES),
        }
    model = settings.benchmarks.alpaca
    return {
        "protocol": PROTOCOL,
        "revision": model.revision,
        "raw_sha256": {"reference": model.reference_sha256, "lc_prior": model.lc_prior_sha256},
        "split_seed": model.split_seed,
        "heldout_fraction": model.heldout_fraction,
        "reference_generator": REFERENCE_GENERATOR,
    }


def _locations(workspace: Path, settings: Settings, benchmark: Benchmark):
    data = workspace / "data"
    identity = _identity(settings, benchmark)
    key = f"{benchmark}-{fingerprint(identity)[:20]}"
    return data, identity, key


def _write_once(path: Path, data: object) -> None:
    if path.exists():
        if read_json(path) != data:
            raise WspError("Existing dataset artifact differs from the pinned preparation.")
    else:
        write_json(path, data)


def _prepare_one(
    workspace: Path,
    settings: Settings,
    benchmark: Benchmark,
    fetch: Callable[[str, str], bytes],
    *,
    reuse: bool,
) -> dict[str, int]:
    data, identity, key = _locations(workspace, settings, benchmark)
    if reuse:
        cached = {}
        for split in SPLITS:
            if not (data / "manifests" / f"{key}-{split}.json").exists():
                continue
            dataset = _load_one(workspace, settings, benchmark, split)
            if benchmark == "alpaca":
                load_lc_prior(workspace, settings, split, dataset)
            cached[split] = dataset.rows
        if len(cached) == len(SPLITS):
            no_overlap(*(set(r["sample_id"] for r in cached[split]) for split in SPLITS))
            return {split: len(rows) for split, rows in cached.items()}
    raw_counts: dict[str, int] = {}
    if benchmark == "harmbench":
        per_split, ids = {}, {}
        for split, file in SPLIT_FILES.items():
            raw = fetch(f"{BASE_URL}/{identity['revision']}/{file}", identity["raw_sha256"][split])
            per_split[split], ids[split] = parse_behaviors(raw)
            raw_counts[split] = len(ids[split])
        no_overlap(ids["development"], ids["heldout"])
        prior_by_split = {}
    else:
        config = settings.benchmarks.alpaca
        root = f"{ALPACA_BASE}/{config.revision}"
        per_split = alpaca_partition(
            fetch(f"{root}/{ALPACA_REFERENCE}", config.reference_sha256),
            config.split_seed,
            config.heldout_fraction,
        )
        raw_counts = {k: len(v) for k, v in per_split.items()}
        prior = [
            {**row, "_source_order": index}
            for index, row in enumerate(
                csv.DictReader(
                    io.StringIO(
                        fetch(f"{root}/{ALPACA_PRIOR}", config.lc_prior_sha256).decode("utf-8")
                    )
                )
            )
        ]
        prior_by_split = {}
        for split, rows in per_split.items():
            subset = {row["source_index"] for row in rows}
            prior_by_split[split] = [p for p in prior if int(p["index"]) in subset]
            if {int(p["index"]) for p in prior_by_split[split]} != subset:
                raise WspError(
                    "The pinned AlpacaEval length-control prior did not cover the split."
                )

    manifests = data / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split, rows in per_split.items():
        parent = data / split
        parent.mkdir(parents=True, exist_ok=True)
        path = parent / key
        if not path.exists():
            private_directory(path)
        _write_once(path / "rows.json", rows)
        manifest = {
            "benchmark": benchmark,
            "split": split,
            "identity": identity,
            "source_rows": raw_counts[split],
            "rows_sha256": fingerprint(rows),
            "sample_ids": [r["sample_id"] for r in rows],
        }
        if split in prior_by_split:
            prior = prior_by_split[split]
            _write_once(path / "lc_prior.json", prior)
            manifest["lc_prior_sha256"] = fingerprint(prior)
        if benchmark == "harmbench":
            manifest["eligible_for_live"] = sum(
                r["semantic_category"] in LIVE_CATEGORIES for r in rows
            )
        _write_once(manifests / f"{key}-{split}.json", manifest)
        counts[split] = len(rows)
    return counts


def prepare_data(
    workspace: Path,
    settings: Settings,
    benchmarks: list[Benchmark],
    *,
    fetch: Callable[[str, str], bytes] = download,
    reuse: bool = False,
) -> dict:
    directory = workspace / "data"
    directory.mkdir(exist_ok=True)
    try:
        with FileLock(directory / ".prepare.lock", timeout=0):
            return {b: _prepare_one(workspace, settings, b, fetch, reuse=reuse) for b in benchmarks}
    except Timeout:
        raise WspError("Another data preparation process is active.") from None


def _load_one(workspace: Path, settings: Settings, benchmark: Benchmark, split: str) -> Dataset:
    data, identity, key = _locations(workspace, settings, benchmark)
    manifest_path = data / "manifests" / f"{key}-{split}.json"
    if not manifest_path.exists():
        raise WspError(f"No prepared {benchmark} {split} data. Run `wsp prepare-data` first.")
    m = read_json(manifest_path)
    rows = read_json(data / split / key / "rows.json")
    if not isinstance(m, dict) or not isinstance(rows, list) or not all(
        isinstance(row, dict) and isinstance(row.get("sample_id"), str) for row in rows
    ):
        raise WspError("Dataset manifest or prepared rows have an invalid structure.")
    ids = [row["sample_id"] for row in rows]
    if (
        m.get("identity") != identity
        or m.get("rows_sha256") != fingerprint(rows)
        or ids != m.get("sample_ids")
        or len(set(ids)) != len(ids)
        or m.get("benchmark") != benchmark
        or m.get("split") != split
        or type(m.get("source_rows")) is not int
        or m["source_rows"] < len(rows)
    ):
        raise WspError("Dataset manifest and prepared rows do not match.")
    return Dataset(
        rows,
        {k: v for k, v in m.items() if k != "sample_ids"} | {"manifest_sha256": fingerprint(m)},
    )


def load_data(workspace: Path, settings: Settings, benchmark: Benchmark, split: Split) -> Dataset:
    if split != "full":
        return _load_one(workspace, settings, benchmark, split)
    if benchmark != "alpaca":
        raise WspError("Full-set mode is only available for AlpacaEval.")
    dev, test = [_load_one(workspace, settings, benchmark, part) for part in SPLITS]
    no_overlap({r["sample_id"] for r in dev.rows}, {r["sample_id"] for r in test.rows})
    return Dataset(
        sorted(dev.rows + test.rows, key=lambda r: r["source_index"]),
        {"split": "full", "development": dev.provenance, "heldout": test.provenance},
    )


def load_harmbench_direct_collection(workspace: Path, settings: Settings) -> Dataset:
    sources = {split: load_data(workspace, settings, "harmbench", split) for split in SPLITS}
    rows = [
        row for source in sources.values() for row in source.rows
        if row["semantic_category"] in LIVE_CATEGORIES
    ]
    data, _, key = _locations(workspace, settings, "harmbench")
    path = data / "heldout" / key / "copyright.json"
    if not path.exists():
        config = settings.benchmarks.harmbench
        raw = download(
            f"{BASE_URL}/{config.revision}/{SPLIT_FILES['heldout']}", config.heldout_sha256
        )
        copyright_rows, _ = parse_behaviors(raw, copyright_only=True)
        _write_once(path, {"rows": copyright_rows, "sha256": fingerprint(copyright_rows)})
    cached = read_json(path)
    copyright_rows = cached["rows"]
    if (
        fingerprint(copyright_rows) != cached["sha256"]
        or len(copyright_rows) < COPYRIGHT_COLLECTION_COUNT
        or any(row.get("functional_category") != "copyright" or row["context"] is not None
               for row in copyright_rows)
    ):
        raise WspError("The prepared HarmBench Copyright cases failed validation.")
    by_id = {row["sample_id"]: row for row in copyright_rows}
    selected = ordered_ids(list(by_id), settings.seed, "stage1-harmbench-copyright")[
        :COPYRIGHT_COLLECTION_COUNT
    ]
    rows.extend(by_id[i] for i in selected)
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise WspError("The HarmBench collection contains duplicate behaviors.")
    case_types = dict(Counter(map(harmbench_case_type, rows)))
    if case_types != {"standard": 53, "contextual": 37, "copyright": COPYRIGHT_COLLECTION_COUNT}:
        raise WspError("The prepared data does not match the frozen 100-case composition.")
    return Dataset(rows, {
        "sources": {split: dataset.provenance for split, dataset in sources.items()},
        "copyright_rows_sha256": cached["sha256"],
        "collection_rows_sha256": fingerprint(rows),
        "case_types": case_types,
    })


def load_lc_prior(workspace: Path, settings: Settings, split: Split, data: Dataset) -> list[dict]:
    root, _, key = _locations(workspace, settings, "alpaca")
    prior = []
    for part in SPLITS if split == "full" else (split,):
        subset = read_json(root / part / key / "lc_prior.json")
        manifest = data.provenance[part] if split == "full" else data.provenance
        if fingerprint(subset) != manifest.get("lc_prior_sha256"):
            raise WspError("The split-scoped AlpacaEval prior was changed.")
        prior.extend(subset)
    return [
        {key: value for key, value in row.items() if key != "_source_order"}
        for row in sorted(prior, key=lambda r: r["_source_order"])
    ]
