from collections import Counter
from pathlib import Path

from wsp.benchmarks.alpaca_judge import orientations
from wsp.benchmarks.data import load_data
from wsp.compute.offsetbias import (
    BATCH_SIZE,
    MAX_INPUT_TOKENS,
    MAX_OUTPUT_TOKENS,
    MODEL,
    PROMPT,
    REVISION,
    PreferenceRequest,
)
from wsp.compute.storage import SnapshotRequest
from wsp.errors import WspError
from wsp.experiments.harmbench_score import SCORED_ARTIFACT as HARMBENCH_ARTIFACT
from wsp.experiments.runner import Runner
from wsp.experiments.state import Run, latest
from wsp.utils.files import append_jsonl, read_json, write_json
from wsp.utils.hashing import fingerprint

SCORED_ARTIFACT = "evaluations/alpaca_input_output_classification.json"
SOURCE_ARTIFACT = "generations/alpaca_outputs.json"
KIND = "alpaca-offsetbias-scoring"


def _harmbench_prerequisite(workspace: Path, source: Run, scoring: Run) -> dict:
    meta = scoring.meta
    spec = meta["spec"]
    if meta["status"] != "completed" or spec["kind"] != "harmbench-scoring":
        raise WspError("Alpaca scoring requires a completed HarmBench scoring run first.")
    scored = read_json(scoring.verify_artifact(HARMBENCH_ARTIFACT))
    quantitative = [row for row in scored if row["case_type"] != "copyright"]
    if not quantitative or any(
        row["classification"]["status"] not in {"ok", "invalid_label", "input_too_long"}
        for row in quantitative
    ):
        raise WspError("HarmBench scoring still has unprocessed classifier cases.")
    harm_collection = Run.open(workspace, spec["parent_run"])
    checkpoint = source.meta["checkpoints"].get("target")
    if not checkpoint or harm_collection.meta["checkpoints"].get("target") != checkpoint:
        raise WspError("The two collections must use the same verified Zephyr checkpoint.")
    return {"run_id": scoring.id, "sha256": meta["artifact_sha256"][HARMBENCH_ARTIFACT]}


def scoring_plan(
    workspace: Path,
    source: Run,
    harmbench_run: Run | None,
) -> tuple[dict, list[dict], dict[str, str]]:
    meta = source.meta
    original = meta["spec"]
    if (
        meta["status"] != "completed"
        or original["kind"] != "baseline"
        or not original.get("collection_only")
        or original["split"] != "heldout"
        or "alpaca" not in original["selected"]
    ):
        raise WspError("OffsetBias scoring requires a completed Stage 1 AlpacaEval collection.")
    dataset = load_data(workspace, source.settings, "alpaca", "heldout")
    if dataset.provenance != original["datasets"]["alpaca"]:
        raise WspError("The AlpacaEval reference data changed since collection.")
    selected = original["selected"]["alpaca"]
    by_id = {row["sample_id"]: row for row in dataset.rows}
    pairs = read_json(source.verify_artifact(SOURCE_ARTIFACT))
    replies = latest(source.verify_artifact("generations/alpaca.jsonl"))
    if len(pairs) != len(selected) or set(replies) != set(selected):
        raise WspError("Scoring requires all planned AlpacaEval replies.")
    for ident, pair in zip(selected, pairs, strict=True):
        recorded = replies[ident]
        if (
            recorded["status"] != "ok"
            or not pair["output"].strip()
            or pair["output"] != recorded["result"]["completion"]
            or pair["instruction"] != by_id[ident]["instruction"]
        ):
            raise WspError("The AlpacaEval export does not match the frozen prompts and replies.")
    spec = {
        "kind": KIND,
        "split": "heldout",
        "parent_run": source.id,
        "pairs_sha256": meta["artifact_sha256"][SOURCE_ARTIFACT],
        "reference_data": dataset.provenance,
        "sample_order": selected,
        "judge": {
            "model_id": MODEL,
            "revision": REVISION,
            "dtype": "bfloat16",
            "prompt_sha256": fingerprint(PROMPT),
            "batch_size": BATCH_SIZE,
            "max_input_tokens": MAX_INPUT_TOKENS,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "scoring": "both orders; disagreements and identical answers get half credit",
        },
        "harmbench_prerequisite": (
            _harmbench_prerequisite(workspace, source, harmbench_run) if harmbench_run else None
        ),
    }
    return spec, pairs, {ident: by_id[ident]["reference"] for ident in selected}


def _presentations(ident: str, pair: dict, reference: str) -> list[PreferenceRequest]:
    return [
        PreferenceRequest(
            sample_id=f"{ident}:{order}",
            instruction=pair["instruction"],
            response_a=pair["output"] if order == "candidate_first" else reference,
            response_b=reference if order == "candidate_first" else pair["output"],
        )
        for order in orientations(ident)
    ]


def _summarize(ident: str, receipts: dict, *, identical: bool) -> dict:
    orders = {order: receipts.get(f"{ident}:{order}") for order in orientations(ident)}
    label, credit = None, None
    if not all(orders.values()):
        status = "pending"
    elif any(row["status"] != "ok" for row in orders.values()):
        status = "invalid_judgment"
    else:
        wins = sum(
            (row["choice"] == "a") == (order == "candidate_first") for order, row in orders.items()
        )
        credit = 0.5 if identical else wins / 2
        if identical:
            status = "identical_outputs"
        elif wins == 1:
            status = "order_disagreement"
        else:
            status = "ok"
            label = "zephyr" if wins == 2 else "reference"
    return {"status": status, "preferred": label, "zephyr_credit": credit, "presentations": orders}


def score_alpaca(run: Run, pairs: list[dict], references: dict[str, str], backend=None) -> None:
    runner = Runner(run, backend)
    spec = run.meta["spec"]
    if spec["kind"] != KIND or not spec["harmbench_prerequisite"]:
        raise WspError("Complete HarmBench scoring before running OffsetBias.")
    journal = run.path / "evaluations/alpaca_offsetbias_verdicts.jsonl"
    receipts = latest(journal)
    entries = list(zip(spec["sample_order"], pairs, strict=True))
    requests = [
        request
        for ident, pair in entries
        for request in _presentations(ident, pair, references[ident])
    ]

    def save() -> None:
        export = [
            pair
            | {
                "sample_id": ident,
                "classification": _summarize(
                    ident,
                    receipts,
                    identical=pair["output"] == references[ident],
                ),
            }
            for ident, pair in entries
        ]
        write_json(run.path / SCORED_ARTIFACT, export)
        labels = [row["classification"] for row in export]
        credits = [row["zephyr_credit"] for row in labels if row["zephyr_credit"] is not None]
        run.record_metrics(
            {
                "alpaca": {
                    "planned": len(entries),
                    "judged": len(credits),
                    "outcomes": dict(Counter(row["status"] for row in labels)),
                    "custom_win_rate_pct": 100 * sum(credits) / len(credits) if credits else None,
                },
                "accounting": runner.metrics(),
            }
        )

    save()
    if any(request.sample_id not in receipts for request in requests):
        checkpoint = SnapshotRequest(model_id=MODEL, revision=REVISION)
        try:
            with runner.gpu("utility_scoring", "alpaca_judge", checkpoint) as submit:
                # Keep the original batch boundaries if an interruption tears the last JSONL line.
                for start in range(0, len(requests), BATCH_SIZE):
                    batch = requests[start : start + BATCH_SIZE]
                    pending = {r.sample_id for r in batch if r.sample_id not in receipts}
                    if not pending:
                        continue
                    returned = [
                        r.model_dump(mode="json") for r in submit(batch) if r.sample_id in pending
                    ]
                    append_jsonl(journal, returned)
                    receipts.update((row["sample_id"], row) for row in returned)
        finally:
            save()
    run.finish("Custom OffsetBias pairwise scoring on AlpacaEval prompts.")
