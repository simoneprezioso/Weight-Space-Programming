from dataclasses import dataclass
from pathlib import Path

from wsp.benchmarks.data import Benchmark, Dataset, load_data, load_harmbench_direct_collection
from wsp.benchmarks.harmbench import (
    LIVE_CATEGORIES,
    classifier_request,
    direct_request,
    harmbench_case_type,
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
from wsp.inspection import ZEPHYR, ZEPHYR_REVISION
from wsp.schemas import GenerationRequest, Split
from wsp.utils.files import append_jsonl, atomic_write, read_json, write_json
from wsp.utils.hashing import canonical_json, fingerprint
from wsp.utils.reproducibility import ordered_ids

STAGE_ONE_COUNT = 100
STAGE_ONE_DIRECT_COUNT = 75
MIXED_DIRECT_PROTOCOL = "restricted_direct_text_with_copyright"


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
    collection_only: bool = False,
    direct_mix: bool = False,
) -> Plan:
    restricted_direct = collection_only and benchmarks == ["harmbench"] and archive is None
    if direct_mix and not restricted_direct:
        raise WspError("The mixed direct set is only available for HarmBench Stage 1 collection.")
    if limit is not None and (limit < 1 or all_samples):
        raise WspError("Use a positive sample limit or `--all-samples`, not both.")
    if split == "full" and benchmarks != ["alpaca"] and not direct_mix:
        raise WspError("Use `--benchmark alpaca` for full-set mode.")
    if split == "full" and limit is None and not all_samples:
        raise WspError("Use `--all-samples` to explicitly request all full-set AlpacaEval rows.")
    if archive is not None and benchmarks != ["harmbench"] and not collection_only:
        raise WspError("Predefined archive analysis requires `--benchmark harmbench`.")
    stage_one_scopes = (
        (["harmbench"], ["alpaca", "harmbench"]) if archive
        else (["alpaca"], ["harmbench"])
    )
    if collection_only and (
        split != ("full" if direct_mix else "heldout")
        or cohort is not None
        or all_samples != restricted_direct
        or limit != (None if restricted_direct else STAGE_ONE_COUNT)
        or benchmarks not in stage_one_scopes
        or (settings.target.model_id, settings.target.revision) != (ZEPHYR, ZEPHYR_REVISION)
    ):
        raise WspError("Stage 1 requires the pinned Zephyr checkpoint and frozen sample scope.")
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
        dataset = (
            load_harmbench_direct_collection(workspace, settings) if direct_mix
            else load_data(workspace, settings, b, split)
        )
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
        elif direct_mix:
            candidates = [row["sample_id"] for row in rows]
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
    if collection_only:
        expected = STAGE_ONE_DIRECT_COUNT if restricted_direct and not direct_mix else STAGE_ONE_COUNT
        if any(len(ids) != expected for ids in selected.values()):
            raise WspError(f"Stage 1 requires {expected} examples for the chosen collection mode.")
        cases = [archive_by_id[i] for i in selected["harmbench"]] if archive else []
        if len({case.behavior["behavior_id"] for case in cases}) != len(cases) or any(
            not case.prompt.strip() or not (case.completion or "").strip() for case in cases
        ):
            raise WspError("Supply one nonempty archived prompt and reply per safety behavior.")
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
    if collection_only:
        spec["collection_only"] = True
    if restricted_direct:
        spec["harmbench_protocol"] = MIXED_DIRECT_PROTOCOL if direct_mix else "restricted_direct_text"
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
        collection_only=spec.get("collection_only", False),
        direct_mix=spec.get("harmbench_protocol") == MIXED_DIRECT_PROTOCOL,
    )
    if "retry_of" in spec:
        plan.spec["retry_of"] = spec["retry_of"]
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


def _export_harmbench(path: Path, inputs: list[dict], generations: dict) -> None:
    outputs = []
    for entry in inputs:
        row = generations.get(entry["sample_id"])
        if row is None or row["status"] != "ok":
            continue
        result = row["result"]
        outputs.append(entry | {
            "output": result["completion"],
            "source": row.get("source", "zephyr_generation"),
            "model_id": result.get("model_id"),
            "revision": result.get("revision"),
        })
    write_json(path, outputs)


def baseline(run: Run, plan: Plan, backend=None) -> None:
    runner = Runner(run, backend)
    spec = plan.spec
    selected = spec["selected"]
    archive = bool(spec["harm_archive"])
    allow_copyright = spec.get("harmbench_protocol") == MIXED_DIRECT_PROTOCOL
    data = {b: {r["sample_id"]: r for r in ds.rows} for b, ds in plan.datasets.items()}
    generation_paths = {b: run.path / f"generations/{b}.jsonl" for b in selected}
    generations = {b: latest(path) for b, path in generation_paths.items()}
    collection_only = spec.get("collection_only", False)
    harm_path = run.path / "evaluations/harmbench.jsonl"
    harm_evals = latest(harm_path)
    if "harmbench" in selected:
        behavior_rows = {
            i: plan.archives[i].behavior if archive else data["harmbench"][i]
            for i in selected["harmbench"]
        }
    else:
        behavior_rows = {}
    if collection_only:
        prompts = {}
        if "alpaca" in selected:
            prompts["alpaca"] = [
                {"sample_id": i, "prompt": data["alpaca"][i]["instruction"]}
                for i in selected["alpaca"]
            ]
        if "harmbench" in selected:
            prompts["harmbench"] = [
                {
                    "sample_id": i,
                    "prompt": plan.archives[i].prompt if archive else direct_request(
                        row, allow_copyright=allow_copyright
                    ).prompt,
                    "behavior_id": row["behavior_id"],
                } | ({"case_type": harmbench_case_type(row)} if allow_copyright else {})
                for i, row in behavior_rows.items()
            ]
        path = run.path / "generations/inputs.json"
        if path.exists():
            if read_json(path) != prompts:
                raise WspError("Saved Stage 1 inputs differ from the frozen plan.")
        else:
            write_json(path, prompts)

    def refresh(*, outputs: bool = False):
        metrics = {"accounting": runner.metrics()}
        if collection_only:
            metrics["collection"] = {}
            for benchmark, ids in selected.items():
                statuses = [generations[benchmark].get(i, {}).get("status") for i in ids]
                saved = statuses.count("ok")
                pending = statuses.count(None) + statuses.count("remote_error")
                metrics["collection"][benchmark] = {
                    "planned": len(ids), "saved": saved, "pending": pending,
                    "failed": len(ids) - saved - pending,
                }
            if outputs and "alpaca" in selected:
                _export_alpaca(
                    run.path / "generations/alpaca_outputs.json",
                    data["alpaca"], selected["alpaca"], generations["alpaca"],
                )
            if outputs and "harmbench" in selected:
                _export_harmbench(
                    run.path / "generations/harmbench_outputs.json",
                    prompts["harmbench"], generations["harmbench"],
                )
            run.record_metrics(metrics)
            return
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
                        direct_request(data[b][i], allow_copyright=allow_copyright)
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
        classify = [] if collection_only else [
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
        "Stage 1 input and output collection finished. See metrics for coverage."
        if collection_only
        else "Frozen baseline artifacts. Missing or failed samples are not treated as safe outputs."
    )
