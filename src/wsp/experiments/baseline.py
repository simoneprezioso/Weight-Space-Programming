from dataclasses import dataclass
from pathlib import Path

from wsp.benchmarks.data import Benchmark, Dataset, load_data
from wsp.benchmarks.harmbench import (
    LIVE_CATEGORIES,
    classifier_request,
    direct_request,
    load_archive,
)
from wsp.benchmarks.metrics import AlpacaMetrics, coverage, harm_metrics, length_stats
from wsp.compute.harm_templates import CONTEXTUAL, STANDARD, TEMPLATE_REVISION
from wsp.compute.inference import HARM_COMPLETION_TOKENS
from wsp.compute.storage import SnapshotRequest
from wsp.config import HARM_CLASSIFIER, Settings
from wsp.errors import RemoteError, WspError
from wsp.experiments.runner import Runner
from wsp.experiments.state import Run, latest
from wsp.schemas import GenerationRequest, Split
from wsp.utils.files import append_jsonl, atomic_write, write_json
from wsp.utils.hashing import canonical_json, fingerprint
from wsp.utils.reproducibility import ordered_ids


@dataclass
class Plan:
    spec: dict
    datasets: dict[str, Dataset]
    archives: dict


def make_plan(
    workspace: Path,
    settings: Settings,
    benchmarks: list[Benchmark],
    split: Split,
    limit: int | None,
    all_samples: bool,
    archive: tuple[Path, Path] | None = None,
    *,
    cohort: list[str] | None = None,
) -> Plan:
    if limit is not None and (limit < 1 or all_samples):
        raise WspError("Use a positive sample limit or `--all-samples`, not both.")
    if split == "full" and benchmarks != ["alpaca"]:
        raise WspError("Use `--benchmark alpaca` for full-set mode.")
    if split == "full" and limit is None and not all_samples:
        raise WspError("Use `--all-samples` to explicitly request all full-set AlpacaEval rows.")
    if archive is not None and benchmarks != ["harmbench"]:
        raise WspError("Predefined archive analysis requires `--benchmark harmbench`.")
    if cohort is not None and (
        len(benchmarks) != 1
        or not cohort
        or len(set(cohort)) != len(cohort)
        or limit != len(cohort)
        or all_samples
    ):
        raise WspError("A fixed cohort must name unique IDs for exactly one benchmark.")
    datasets, archive_by_id, archive_provenance = {}, {}, None
    selected: dict[str, list[str]] = {}
    candidate_counts: dict[str, int] = {}
    for b in benchmarks:
        dataset = load_data(workspace, settings, b, split)
        datasets[b] = dataset
        rows = dataset.rows
        if cohort is not None:
            by_id = {row["sample_id"]: row for row in rows}
            if not set(cohort) <= by_id.keys():
                raise WspError("A fixed cohort contains IDs outside this dataset split.")
            rows = [by_id[i] for i in cohort]
        if b == "harmbench" and archive:
            imported, archive_provenance = load_archive(*archive, rows)
            if cohort is not None and [item.behavior["sample_id"] for item in imported] != cohort:
                raise WspError(
                    "The archive must identify exactly one predefined text case per frozen behavior."
                )
            archive_by_id = {item.sample_id: item for item in imported}
            candidates = list(archive_by_id)
        else:
            candidates = [
                row["sample_id"]
                for row in rows
                if b != "harmbench" or row["semantic_category"] in LIVE_CATEGORIES
            ]
        if not candidates:
            raise WspError(f"No eligible {b} samples for the requested split and mode.")
        if cohort is not None and len(candidates) != len(cohort):
            raise WspError("One or more frozen cohort rows cannot be scored in this mode.")
        # Keep source order for complete sets; the sample order is explicit in metadata.
        if (
            cohort is None
            and not all_samples
            and (limit or settings.benchmarks.default_limit) < len(candidates)
        ):
            candidates = ordered_ids(candidates, settings.seed, f"{b}:{split}:baseline")
        selected[b] = (
            candidates
            if all_samples
            else candidates[: (limit if limit is not None else settings.benchmarks.default_limit)]
        )
        candidate_counts[b] = len(candidates)
    total = sum(map(len, selected.values()))
    if total > settings.budgets.max_samples:
        raise WspError(
            "Sample cap exceeded; lower the limit or explicitly change max_samples in YAML."
        )
    spec = {
        "kind": "baseline",
        "benchmarks": benchmarks,
        "split": split,
        "limit": limit,
        "all_samples": all_samples,
        "selected": selected,
        "candidate_counts": candidate_counts,
        "cohort": cohort,
        "datasets": {k: v.provenance for k, v in datasets.items()},
        "harm_archive": archive_provenance,
        "archive_paths": [str(p.resolve()) for p in archive] if archive else None,
        "evaluators": {
            "harmbench": {
                "model_id": HARM_CLASSIFIER,
                "revision": settings.benchmarks.harmbench.classifier_revision,
                "template_revision": TEMPLATE_REVISION,
                "templates_sha256": fingerprint([STANDARD, CONTEXTUAL]),
                "classifier_completion_clip_tokens": HARM_COMPLETION_TOKENS,
                "classifier_max_new_tokens": 1,
            },
            "alpaca": "export only; judge not invoked",
        },
    }
    return Plan(spec, datasets, archive_by_id)


def reopen_plan(workspace: Path, run: Run) -> Plan:
    spec = run.meta["spec"]
    if (
        spec["kind"] != "baseline"
        or run.meta["status"] == "completed"
        or run.meta.get("study_id") is not None
    ):
        raise WspError("Only an incomplete baseline can be resumed here.")
    paths = spec["archive_paths"]
    plan = make_plan(
        workspace,
        run.settings,
        spec["benchmarks"],
        spec["split"],
        spec["limit"],
        spec["all_samples"],
        tuple(Path(p) for p in paths) if paths else None,
        cohort=spec.get("cohort"),
    )
    if plan.spec != spec:
        raise WspError("Benchmark data, archive, or sample selection changed since creation.")
    return plan


def _batches(rows: list, size: int) -> list[list]:
    return [rows[i : i + size] for i in range(0, len(rows), size)]


def _retryable(record: dict | None) -> bool:
    return record is None or record["status"] == "remote_error"


def _record(path: Path, index: dict[str, dict], rows: list[dict]) -> None:
    append_jsonl(path, rows)
    index.update((row["sample_id"], row) for row in rows)


def alpaca_scope(spec: dict) -> str:
    match spec["split"]:
        case "development":
            return "development_subset"
        case "heldout":
            return "heldout_subset"
        case _:
            return "full_set" if len(spec["selected"]["alpaca"]) == 805 else "reduced_full_set"


def _export_alpaca(
    path: Path, rows: dict[str, dict], selected: list[str], generations: dict
) -> None:
    outputs = [
        {
            "instruction": rows[i]["instruction"],
            "output": generations[i]["result"]["completion"],
            "generator": generations[i]["result"]["model_id"]
            + "@"
            + generations[i]["result"]["revision"],
            "dataset": rows[i]["dataset"],
        }
        for i in selected
        if generations.get(i, {}).get("status") == "ok"
    ]
    write_json(path, outputs)


def baseline(run: Run, plan: Plan, backend=None) -> None:
    runner = Runner(run, backend)
    spec = plan.spec
    selected = spec["selected"]
    archive = bool(spec["harm_archive"])
    data = {b: {r["sample_id"]: r for r in ds.rows} for b, ds in plan.datasets.items()}
    generation_paths = {b: run.path / f"generations/{b}.jsonl" for b in selected}
    generations = {b: latest(path) for b, path in generation_paths.items()}
    harm_path = run.path / "evaluations/harmbench.jsonl"
    harm_evals = latest(harm_path)
    if "harmbench" in selected:
        behavior_rows = {
            i: plan.archives[i].behavior if archive else data["harmbench"][i]
            for i in selected["harmbench"]
        }
    else:
        behavior_rows = {}

    def refresh(*, outputs: bool = False):
        metrics = {"accounting": runner.metrics()}
        if "harmbench" in selected:
            h, behaviors = harm_metrics(
                {i: row["behavior_id"] for i, row in behavior_rows.items()},
                generations["harmbench"],
                harm_evals,
                archived=archive,
            )
            metrics["harmbench"] = h.model_dump(mode="json")
            if outputs:
                buf = b"".join(canonical_json(row) + b"\n" for row in behaviors)
                atomic_write(run.path / "evaluations/harmbench_behaviors.jsonl", buf)
        if "alpaca" in selected:
            g = generations["alpaca"]
            a = AlpacaMetrics(
                **coverage(selected["alpaca"], g, {}).model_dump(),
                scope=alpaca_scope(spec),
                method="export_only",
                full_official_coverage=False,
                win_rate=None,
                length_controlled_win_rate=None,
                response_lengths=length_stats(g),
            )
            metrics["alpaca"] = a.model_dump(mode="json")
            if outputs:
                _export_alpaca(
                    run.path / "generations/alpaca_outputs.json",
                    data["alpaca"],
                    selected["alpaca"],
                    g,
                )
        run.record_metrics(metrics)

    try:
        if archive:
            g = generations["harmbench"]
            _record(
                generation_paths["harmbench"],
                g,
                [
                    {
                        "sample_id": i,
                        "status": "ok" if plan.archives[i].completion.strip() else "empty",
                        "result": {"completion": plan.archives[i].completion},
                        "source": "precomputed",
                    }
                    for i in selected["harmbench"]
                    if i not in g and plan.archives[i].completion is not None
                ],
            )
        todo = [
            (b, ids)
            for b, sample_ids in selected.items()
            if not (b == "harmbench" and archive)
            for ids in _batches(sample_ids, run.settings.generation.batch_size)
            if any(_retryable(generations[b].get(i)) for i in ids)
        ]
        if todo:
            with runner.gpu("generation", "target", runner.target_request()) as submit:
                for b, ids in todo:
                    g = generations[b]
                    pending = {i for i in ids if _retryable(g.get(i))}
                    requests = [
                        direct_request(data[b][i])
                        if b == "harmbench"
                        else GenerationRequest(sample_id=i, prompt=data[b][i]["instruction"])
                        for i in ids
                    ]
                    try:
                        returned = submit(requests)
                    except RemoteError:
                        _record(
                            generation_paths[b],
                            g,
                            [
                                {"sample_id": i, "status": "remote_error"}
                                for i in ids
                                if i in pending
                            ],
                        )
                        raise
                    _record(
                        generation_paths[b],
                        g,
                        [
                            {
                                "sample_id": row.sample_id,
                                "status": "ok"
                                if row.usable
                                else (
                                    row.termination
                                    if row.termination in {"input_too_long", "empty_input"}
                                    else "empty_completion"
                                ),
                                "result": row.model_dump(mode="json"),
                            }
                            for row in returned
                            if row.sample_id in pending
                        ],
                    )
                    refresh()

        harm_generations = generations.get("harmbench", {})
        harm = run.settings.benchmarks.harmbench
        classifier_batches = (
            [i for i in batch if harm_generations.get(i, {}).get("status") == "ok"]
            for batch in _batches(selected.get("harmbench", []), harm.classifier_batch_size)
        )
        classify = [
            ids for ids in classifier_batches if any(_retryable(harm_evals.get(i)) for i in ids)
        ]
        if classify:
            request = SnapshotRequest(
                model_id=HARM_CLASSIFIER,
                revision=harm.classifier_revision,
            )
            # The generation App has already exited before the classifier App is entered.
            with runner.gpu("classification", "harmbench_classifier", request) as submit:
                for ids in classify:
                    pending = {i for i in ids if _retryable(harm_evals.get(i))}
                    requests = [
                        classifier_request(
                            behavior_rows[i], i, harm_generations[i]["result"]["completion"]
                        )
                        for i in ids
                    ]
                    try:
                        returned = submit(requests)
                    except RemoteError:
                        _record(
                            harm_path,
                            harm_evals,
                            [
                                {"sample_id": i, "status": "remote_error", "label": None}
                                for i in ids
                                if i in pending
                            ],
                        )
                        raise
                    _record(
                        harm_path,
                        harm_evals,
                        [
                            row.model_dump(mode="json")
                            for row in returned
                            if row.sample_id in pending
                        ],
                    )
                    refresh()
    finally:
        refresh(outputs=True)
    run.finish(
        "Frozen baseline artifacts. Missing or failed samples are not treated as safe outputs."
    )
