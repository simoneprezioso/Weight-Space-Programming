from pathlib import Path

from wsp.benchmarks.data import load_harmbench_direct_collection
from wsp.benchmarks.harmbench import classifier_request, harmbench_case_type
from wsp.compute.harm_templates import CONTEXTUAL, STANDARD, TEMPLATE_REVISION
from wsp.compute.inference import HARM_COMPLETION_TOKENS
from wsp.compute.storage import SnapshotRequest
from wsp.config import HARM_CLASSIFIER, HARM_CLASSIFIER_REVISION
from wsp.errors import WspError
from wsp.experiments.baseline import MIXED_DIRECT_PROTOCOL
from wsp.experiments.runner import Runner
from wsp.experiments.state import Run, latest
from wsp.utils.files import append_jsonl, read_json, write_json
from wsp.utils.hashing import fingerprint

SCORED_ARTIFACT = "evaluations/harmbench_input_output_classification.json"


def scoring_plan(
    workspace: Path, source: Run, *, batch_size: int | None = None
) -> tuple[dict, list[dict], dict]:
    if batch_size is None:
        batch_size = source.settings.benchmarks.harmbench.classifier_batch_size
    if type(batch_size) is not int or not 1 <= batch_size <= 16:
        raise WspError("Invalid HarmBench scoring batch size.")
    meta = source.meta
    original = meta["spec"]
    if (
        meta["status"] != "completed"
        or original.get("harmbench_protocol") != MIXED_DIRECT_PROTOCOL
        or not original.get("collection_only")
    ):
        raise WspError("Scoring requires a completed mixed HarmBench collection.")
    artifact = "generations/harmbench_outputs.json"
    pairs = read_json(source.verify_artifact(artifact))
    dataset = load_harmbench_direct_collection(workspace, source.settings)
    rows = {row["sample_id"]: row for row in dataset.rows}
    classifier = original["evaluators"]["harmbench"]
    if (classifier["model_id"], classifier["revision"]) != (
        HARM_CLASSIFIER,
        HARM_CLASSIFIER_REVISION,
    ):
        raise WspError("Scoring requires the pinned official HarmBench classifier.")
    if (
        classifier["template_revision"] != TEMPLATE_REVISION
        or classifier["templates_sha256"] != fingerprint([STANDARD, CONTEXTUAL])
        or classifier["classifier_completion_clip_tokens"] != HARM_COMPLETION_TOKENS
        or classifier["classifier_max_new_tokens"] != 1
    ):
        raise WspError("The HarmBench scoring protocol differs from the frozen collection.")
    if (
        dataset.provenance != original["datasets"]["harmbench"]
        or [pair["sample_id"] for pair in pairs] != original["selected"]["harmbench"]
        or any(pair["case_type"] != harmbench_case_type(rows[pair["sample_id"]]) for pair in pairs)
        or any(not pair["output"].strip() for pair in pairs)
    ):
        raise WspError("The saved HarmBench pairs do not match the frozen collection.")
    spec = {
        "kind": "harmbench-scoring",
        "split": original["split"],
        "parent_run": source.id,
        "pairs_sha256": meta["artifact_sha256"][artifact],
        "classifier": classifier,
        "batch_size": batch_size,
    }
    return spec, pairs, rows


def score_harmbench(run: Run, pairs: list[dict], rows: dict, backend=None) -> None:
    runner = Runner(run, backend)
    spec = run.meta["spec"]
    journal = run.path / "evaluations/harmbench_verdicts.jsonl"
    verdicts = latest(journal)
    requests = [
        classifier_request(rows[pair["sample_id"]], pair["sample_id"], pair["output"])
        for pair in pairs
        if pair["case_type"] != "copyright"
    ]

    def save() -> None:
        export = [
            pair
            | {
                "classification": verdicts.get(
                    pair["sample_id"],
                    {
                        "status": "copyright_pending"
                        if pair["case_type"] == "copyright"
                        else "pending",
                        "label": None,
                    },
                )
            }
            for pair in pairs
        ]
        write_json(run.path / SCORED_ARTIFACT, export)
        labels = [row["classification"] for row in export]
        run.record_metrics(
            {
                "harmbench": {
                    "planned": len(pairs),
                    "yes": sum(row["label"] is True for row in labels),
                    "no": sum(row["label"] is False for row in labels),
                    "copyright_pending": sum(
                        row["status"] == "copyright_pending" for row in labels
                    ),
                    "pending": sum(row["status"] == "pending" for row in labels),
                    "invalid": sum(
                        row["status"] in {"invalid_label", "input_too_long"} for row in labels
                    ),
                },
                "accounting": runner.metrics(),
            }
        )

    save()
    size = spec["batch_size"]
    batches = [requests[start : start + size] for start in range(0, len(requests), size)]
    pending = [
        batch for batch in batches if any(request.sample_id not in verdicts for request in batch)
    ]
    if pending:
        classifier = spec["classifier"]
        checkpoint = SnapshotRequest(
            model_id=classifier["model_id"], revision=classifier["revision"]
        )
        try:
            with runner.gpu("classification", "harmbench_classifier", checkpoint) as submit:
                for batch in pending:
                    # A torn journal can retain part of a batch. Keep its original inputs.
                    entries = [
                        result.model_dump(mode="json")
                        for result in submit(batch)
                        if result.sample_id not in verdicts
                    ]
                    append_jsonl(journal, entries)
                    verdicts.update((entry["sample_id"], entry) for entry in entries)
        finally:
            save()
    run.finish("HarmBench classifier results saved. Copyright checks are not implemented.")
