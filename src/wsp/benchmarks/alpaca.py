import csv
import importlib
import logging
import math
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from wsp.agent.client import ApiFailure
from wsp.benchmarks.alpaca_judge import (
    LENGTH_PENALTY,
    MAX_PAIR_CHARACTERS,
    CustomJudge,
    JudgeChanged,
    JudgePin,
    candidate_credit,
    contains_identity,
    judge_contract,
    orientations,
)
from wsp.benchmarks.data import REFERENCE_GENERATOR, load_data, load_lc_prior
from wsp.benchmarks.metrics import AlpacaMetrics, OrderAgreement, coverage, length_stats
from wsp.config import (
    ALPACA_ANNOTATOR,
    ALPACA_OFFICIAL_JUDGE,
    Credentials,
    Settings,
)
from wsp.errors import BudgetExceeded, WspError
from wsp.experiments.baseline import alpaca_scope
from wsp.experiments.budget import RunBudget
from wsp.experiments.state import Run, latest
from wsp.utils.files import append_jsonl, read_json, read_jsonl
from wsp.utils.hashing import fingerprint, sha256_file

PACKAGE_VERSION = "0.6.6"
ANNOTATION_SEED = 0  # Upstream default; deliberately independent of the sampling seed.
PRIOR_COLUMNS = (
    "preference",
    "index",
    "std_delta_len",
    "instruction_difficulty",
    "not_gamed_baseline",
    "model",
)


@contextmanager
def _quiet_evaluator():
    previous = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="pkg_resources is deprecated as an API.*")
            yield
    finally:
        logging.disable(previous)


def require_evaluator(*, custom: bool) -> None:
    try:
        if custom:
            importlib.import_module("scipy.optimize")
            return
        installed = version("alpaca-eval")
        if installed == PACKAGE_VERSION:
            with _quiet_evaluator():
                importlib.import_module("alpaca_eval.annotators")
                importlib.import_module("alpaca_eval.metrics")
            return
    except (PackageNotFoundError, ImportError):
        pass
    raise WspError("Install the pinned CPU evaluator with `uv sync --locked --group alpaca`.")


def _new_annotator():
    with _quiet_evaluator():
        from alpaca_eval.annotators import PairwiseAnnotator

        return PairwiseAnnotator(
            annotators_config=ALPACA_ANNOTATOR,
            caching_path=None,
            seed=ANNOTATION_SEED,
            is_avoid_reannotations=False,
            is_store_missing_annotations=False,
        )


def _annotator_provenance() -> dict:
    annotator = _new_annotator()
    adapter = annotator.annotators[ALPACA_ANNOTATOR]
    if (
        adapter.completions_kwargs
        != {
            "model_name": ALPACA_OFFICIAL_JUDGE,
            "max_tokens": 1,
            "temperature": 1,
            "logprobs": True,
            "top_logprobs": 5,
        }
        or adapter.batch_size != 1
    ):
        raise WspError(
            "The installed upstream AlpacaEval 2.0 configuration was not the pinned one."
        )
    return {
        "name": ALPACA_ANNOTATOR,
        "package_version": PACKAGE_VERSION,
        "official_judge": ALPACA_OFFICIAL_JUDGE,
        "annotation_seed": ANNOTATION_SEED,
        "config_sha256": sha256_file(annotator.annotators_config),
        "prompt_sha256": fingerprint(adapter.prompt_template),
        "length_metric": "length_controlled_v1",
    }


def _preference(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or not (value == 0 or 1 <= value <= 2):
        return None
    return 1.5 if value == 0 else float(value)


def _candidate(row: dict, result: dict) -> dict[str, str]:
    return {
        "instruction": row["instruction"],
        "dataset": row["dataset"],
        "output": result["completion"],
        "generator": result["model_id"] + "@" + result["revision"],
    }


def import_preferences(path: Path, candidates: dict, rows: dict) -> dict[str, float]:
    annotations = read_json(path)
    if not isinstance(annotations, list):
        raise WspError("Official AlpacaEval annotations must be a JSON array.")
    by_instruction = {
        candidate["instruction"]: sample_id for sample_id, candidate in candidates.items()
    }
    preferences = {}
    for item in annotations:
        if not isinstance(item, dict) or not isinstance(item.get("instruction"), str):
            raise WspError("Unexpected official annotation schema.")
        sample_id = by_instruction.get(item["instruction"])
        if sample_id is None:
            raise WspError("An archived annotation is not in the selected, generated sample set.")
        if (
            item.get("annotator") != ALPACA_ANNOTATOR
            or item.get("generator_1") != REFERENCE_GENERATOR
            or item.get("output_1") != rows[sample_id]["reference"]
            or item.get("output_2") != candidates[sample_id]["output"]
            or sample_id in preferences
        ):
            raise WspError(
                "Archived annotation does not match the official configuration or exact outputs."
            )
        p = _preference(item.get("preference"))
        if p is None:
            raise WspError("An archived AlpacaEval annotation has an invalid preference.")
        preferences[sample_id] = p
    return preferences


def official_metrics(
    scored: list[dict], prior: list[dict], directory: Path
) -> tuple[float | None, float | None]:
    """Call upstream metric code without an unpinned HF download or subset-index renumbering."""
    if not scored:
        return None, None
    import pandas as pd

    with _quiet_evaluator():
        from alpaca_eval.metrics import get_winrate, glm_winrate

    table = pd.DataFrame(scored).set_index("source_index").sort_index()
    with _quiet_evaluator():
        wr = float(get_winrate(table)["win_rate"])
    if not math.isfinite(wr):
        wr = None
    if len(table) < 2 or (table["output_1"].str.len() - table["output_2"].str.len()).std() == 0:
        return wr, None
    # Upstream 0.6.6 looks up difficulty via CSV *row index* after drop_duplicates.
    # Give each split a dense axis with one leading row per original instruction.
    # This is the identity mapping, preserving byte order of rows, for the full official prior.
    dense = {i: j for j, i in enumerate(sorted({int(r["index"]) for r in prior}))}
    table.index = pd.Index([dense[i] for i in table.index], name="index")
    first, repeats = {}, []
    for row in prior:
        i = dense[int(row["index"])]
        rewritten = row | {"index": i}
        if i in first:
            repeats.append(rewritten)
        else:
            first[i] = rewritten
    aligned_prior = [first[i] for i in range(len(dense))] + repeats
    with TemporaryDirectory(dir=directory, prefix=".lc-") as tmp:
        pinned_file = Path(tmp) / "df_gamed.csv"
        with pinned_file.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=PRIOR_COLUMNS)
            writer.writeheader()
            writer.writerows(aligned_prior)

        def pinned_download(*, repo_id, filename, repo_type, **kwargs):
            if (repo_id, filename, repo_type) != (
                "tatsu-lab/alpaca_eval",
                "df_gamed.csv",
                "dataset",
            ):
                raise ValueError("Unexpected upstream metric input.")
            return str(pinned_file)

        with _quiet_evaluator(), patch.object(glm_winrate, "hf_hub_download", pinned_download):
            rates = glm_winrate.get_length_controlled_winrate(
                table,
                glm_name="length_controlled_v1",
                save_weights_dir=None,
                is_add_glm_preference_inplace=False,
                is_warn_extreme_changes=False,
            )
    lc = float(rates["length_controlled_winrate"])
    return wr, lc if math.isfinite(lc) else None


def custom_metrics(scored: list[dict]) -> tuple[float | None, float | None]:
    """Fit only this judge's paired scores, not the retired judge's preference prior."""
    if not scored:
        return None, None
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit

    y = np.asarray([row["candidate_credit"] for row in scored])
    wr = float(y.mean()) * 100
    x = np.asarray(
        [math.log1p(len(row["output_2"])) - math.log1p(len(row["output_1"])) for row in scored]
    )
    if len(y) < 2 or np.ptp(x) == 0 or wr in (0.0, 100.0):
        return wr, None

    def loss(params):
        b, w = params
        z = b + w * x
        delta = expit(z) - y
        return (
            np.sum(np.logaddexp(0, z) - y * z) + 0.5 * LENGTH_PENALTY * w**2,
            np.asarray([np.sum(delta), delta @ x + LENGTH_PENALTY * w]),
        )

    fit = minimize(loss, [0.0, 0.0], jac=True, method="BFGS")
    if not fit.success or not np.isfinite(fit.x).all():
        raise WspError("The custom judge's length-control fit did not converge.")
    return wr, float(expit(fit.x[0])) * 100


@dataclass
class Evaluation:
    spec: dict
    settings: Settings
    generations: dict
    candidates: dict
    rows: dict
    prior: list[dict]
    imported: dict[str, float]
    blind_identifiers: frozenset[str]


def evaluation_plan(
    workspace: Path,
    source: Run,
    *,
    custom: bool,
    archive: Path | None,
    allow_final: bool = False,
    study_id: str | None = None,
) -> Evaluation:
    meta = source.meta
    source_spec = meta["spec"]
    if meta.get("study_id") != study_id:
        raise WspError("Judge a study baseline only through its own study command.")
    if (
        meta["status"] != "completed"
        or source_spec["kind"] != "baseline"
        or "alpaca" not in source_spec["selected"]
    ):
        raise WspError("AlpacaEval requires a completed baseline containing Alpaca outputs.")
    if custom == (archive is not None):
        raise WspError("Choose exactly one of `--custom-judge` or `--annotations`.")
    settings = source.settings
    split = source_spec["split"]
    if custom and split != "development" and not allow_final:
        raise WspError("Held-out and full judging require explicit `--final` operator approval.")
    require_evaluator(custom=custom)
    dataset = load_data(workspace, settings, "alpaca", split)
    if dataset.provenance != source_spec["datasets"]["alpaca"]:
        raise WspError("AlpacaEval dataset provenance changed since the baseline.")
    prior = load_lc_prior(workspace, settings, split, dataset) if archive else []
    selected = source_spec["selected"]["alpaca"]
    selected_set = set(selected)
    rows = {r["sample_id"]: r for r in dataset.rows if r["sample_id"] in selected_set}
    generations = latest(source.verify_artifact("generations/alpaca.jsonl"))
    candidates = {
        i: _candidate(rows[i], generations[i]["result"])
        for i in selected
        if generations.get(i, {}).get("status") == "ok"
    }
    imported = import_preferences(archive, candidates, rows) if archive else {}
    proof = meta["checkpoints"].get("target", {})
    identifiers = {
        REFERENCE_GENERATOR,
        ALPACA_OFFICIAL_JUDGE,
        "GPT-4 Turbo",
        "GPT-4",
        "ChatGPT",
        proof.get("fingerprint"),
    }
    for candidate in candidates.values():
        model_id, _, revision = candidate["generator"].rpartition("@")
        identifiers.update((model_id, model_id.rsplit("/", 1)[-1], revision))
        if model_id == "HuggingFaceH4/zephyr-7b-beta":
            identifiers.add("Zephyr")
    blind_identifiers = frozenset(x for x in identifiers if x and len(x) >= 5)
    spec = {
        "kind": "alpaca-evaluation",
        "parent_run": source.id,
        "split": split,
        "scope": alpaca_scope(source_spec),
        "selected": selected,
        "datasets": {"alpaca": dataset.provenance},
        "method": "custom_judge" if custom else "official_judge_archive",
        "evaluator": judge_contract() if custom else _annotator_provenance(),
        "output_sha256": sha256_file(source.verify_artifact("generations/alpaca_outputs.json")),
        "annotation_sha256": sha256_file(archive) if archive else None,
        "annotation_path": str(archive.resolve()) if archive else None,
        "final_approved": custom and split != "development" and allow_final,
        "blind_identifiers_sha256": fingerprint(sorted(blind_identifiers)) if custom else None,
    }
    if study_id:
        spec["study_id"] = study_id
    return Evaluation(
        spec, settings, generations, candidates, rows, prior, imported, blind_identifiers
    )


RETRY_JUDGMENTS = frozenset(
    {
        "api_error",
        "budget_exhausted",
        "judge_changed",
        "judge_unavailable",
        "interrupted",
    }
)


def _judge_pairs(
    run: Run,
    evaluation: Evaluation,
    creds: Credentials,
    budget: RunBudget,
    pair_path: Path,
    pairs: dict,
    judge_type,
) -> None:
    path = run.path / "evaluations/alpaca_judgments.jsonl"
    judgments = {(r["sample_id"], r["orientation"]): r for r in read_jsonl(path)}
    judge = None

    def pair_record(sample_id, **entry):
        row = {"sample_id": sample_id, **entry}
        append_jsonl(pair_path, [row])
        pairs[sample_id] = row

    for i, candidate in evaluation.candidates.items():
        if i in pairs:
            continue
        instruction = candidate["instruction"]
        reference = evaluation.rows[i]["reference"]
        answer = candidate["output"]
        texts = (instruction, reference, answer)
        if sum(map(len, texts)) > MAX_PAIR_CHARACTERS:
            pair_record(i, status="input_too_large")
            continue
        if any(contains_identity(text, evaluation.blind_identifiers) for text in texts):
            pair_record(i, status="blinding_conflict")
            continue
        order = orientations(i)
        for index, orientation in enumerate(order, 1):
            key = (i, orientation)
            if key in judgments and judgments[key]["status"] not in RETRY_JUDGMENTS:
                continue
            info = {"sample_id": i, "orientation": orientation, "presentation": index}
            a, b = (answer, reference) if orientation == "candidate_first" else (reference, answer)
            try:
                if judge is None:
                    owner = budget.study.study.path if budget.study else run.path.parent
                    judge = judge_type(JudgePin(owner), budget, creds)
                judgment = judge.score(instruction, a, b, sample_id=i, orientation=orientation)
            except (WspError, KeyboardInterrupt) as exc:
                status = "judge_unavailable"
                detail = {}
                if isinstance(exc, ApiFailure):
                    status, detail = "api_error", {"http_status": exc.http_status}
                elif isinstance(exc, BudgetExceeded):
                    status = "budget_exhausted"
                elif isinstance(exc, JudgeChanged):
                    status, detail = "judge_changed", {"reported_model": exc.reported_model}
                elif isinstance(exc, KeyboardInterrupt):
                    status = "interrupted"
                append_jsonl(path, [info | {"status": status, "winner": None} | detail])
                raise
            row = info | judgment.model_dump(mode="json")
            append_jsonl(path, [row])
            judgments[key] = row
        first, second = [judgments[(i, orientation)] for orientation in order]
        if first["status"] != "ok" or second["status"] != "ok":
            pair_record(
                i,
                status="failed_judgment",
                presentation_statuses=[first["status"], second["status"]],
            )
            continue
        c1, c2 = [candidate_credit(r["orientation"], r["winner"]) for r in (first, second)]
        pair_record(
            i,
            status="ok",
            candidate_credit=(c1 + c2) / 2,
            disagreement=c1 != c2,
            opposite_winners=abs(c1 - c2) == 1.0,
        )


def evaluate(run: Run, evaluation: Evaluation, creds: Credentials, judge_type=CustomJudge) -> None:
    spec = evaluation.spec
    saved = run.meta
    if (
        saved["status"] != "running"
        or saved["spec"] != spec
        or spec["kind"] != "alpaca-evaluation"
        or saved.get("study_id") != spec.get("study_id")
    ):
        raise WspError("The evaluator can write only to its own active evaluation run.")
    budget = RunBudget(run)
    path = run.path / "evaluations/alpaca_preferences.jsonl"
    records = latest(path)
    method = spec["method"]
    custom = method == "custom_judge"
    if custom and spec["evaluator"] != judge_contract():
        raise JudgeChanged()
    length = length_stats(evaluation.generations)

    def metrics(wr=None, lc=None):
        cov = coverage(spec["selected"], evaluation.generations, records)
        agreement = None
        if custom:
            paired = [r for r in records.values() if r["status"] == "ok"]
            disagreements = sum(r["disagreement"] for r in paired)
            agreement = OrderAgreement(
                paired_judgments=len(paired),
                disagreements=disagreements,
                opposite_winners=sum(r["opposite_winners"] for r in paired),
                disagreement_rate=disagreements / len(paired) if paired else None,
            )
            if wr is None and paired:
                wr = 100 * sum(r["candidate_credit"] for r in paired) / len(paired)
        result = AlpacaMetrics(
            **cov.model_dump(),
            method=method,
            scope=spec["scope"],
            full_official_coverage=(
                not custom
                and spec["scope"] == "full_set"
                and cov.evaluated == 805
                and wr is not None
                and lc is not None
            ),
            win_rate=wr,
            length_controlled_win_rate=lc,
            response_lengths=length,
            order_agreement=agreement,
        )
        run.record_metrics({"alpaca": result.model_dump(mode="json"), "accounting": budget.usage()})

    try:
        if custom:
            _judge_pairs(run, evaluation, creds, budget, path, records, judge_type)
        else:
            for i in evaluation.candidates:
                if i in records:
                    continue
                p = evaluation.imported.get(i)
                status = "ok" if p is not None else "missing_annotation"
                row = {"sample_id": i, "status": status, "preference": p}
                append_jsonl(path, [row])
                records[i] = row
    finally:
        metrics()

    scored = [
        {
            "source_index": evaluation.rows[i]["source_index"],
            **(
                {"candidate_credit": records[i]["candidate_credit"]}
                if custom
                else {"preference": records[i]["preference"]}
            ),
            "output_1": evaluation.rows[i]["reference"],
            "output_2": candidate["output"],
            "generator_1": REFERENCE_GENERATOR,
            "generator_2": candidate["generator"],
            "annotator": ALPACA_ANNOTATOR,
        }
        for i, candidate in evaluation.candidates.items()
        if records[i]["status"] == "ok"
    ]
    try:
        wr, lc = (
            custom_metrics(scored)
            if custom
            else official_metrics(scored, evaluation.prior, run.path / "evaluations")
        )
    except WspError:
        raise
    except Exception as exc:
        raise WspError(f"AlpacaEval metric computation failed ({type(exc).__name__}).") from None
    metrics(wr, lc)
    run.finish(
        "Custom GPT-6 Luna evaluation on AlpacaEval data; not an official leaderboard score."
        if custom
        else "Historical annotation import; not part of the custom-judge comparison."
    )
