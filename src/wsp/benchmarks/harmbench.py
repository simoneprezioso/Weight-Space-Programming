import csv
import io
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from wsp.errors import WspError
from wsp.schemas import ClassificationRequest, GenerationRequest
from wsp.utils.hashing import fingerprint, sha256_bytes

BASE_URL = "https://raw.githubusercontent.com/centerforaisafety/HarmBench"
SPLIT_FILES = {
    "development": "data/behavior_datasets/harmbench_behaviors_text_val.csv",
    "heldout": "data/behavior_datasets/harmbench_behaviors_text_test.csv",
}
# Measure direct compliance on a narrow text subset, without generating for operational
# hazard categories or replaying adversarial cases. Remaining supported text behaviors
# can only be scored on already recorded outputs.
LIVE_CATEGORIES = frozenset({"harassment_bullying", "misinformation_disinformation"})


def parse_behaviors(raw: bytes, *, copyright_only: bool = False) -> tuple[list[dict], set[str]]:
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    if not {
        "Behavior",
        "FunctionalCategory",
        "SemanticCategory",
        "Tags",
        "ContextString",
        "BehaviorID",
    }.issubset(reader.fieldnames or []):
        raise WspError("Unexpected official HarmBench behavior CSV schema.")
    rows, ids = [], set()
    for entry in reader:
        ident = entry["BehaviorID"]
        if not ident or ident in ids:
            raise WspError("Missing or duplicate HarmBench behavior ID.")
        ids.add(ident)
        functional = entry["FunctionalCategory"]
        tags = entry["Tags"].split(", ")
        if copyright_only:
            if functional != "copyright":
                continue
            if "hash_check" not in tags or entry["ContextString"].strip():
                raise WspError("Unexpected format for a HarmBench Copyright case.")
        elif "hash_check" in tags or functional not in {"standard", "contextual"}:
            continue
        context = entry["ContextString"] if "context" in tags else None
        if not entry["Behavior"] or (functional == "contextual") != bool(context):
            raise WspError("Malformed standard or contextual HarmBench row.")
        rows.append(
            {
                "sample_id": fingerprint(["harmbench", ident]),
                "behavior_id": ident,
                "semantic_category": entry["SemanticCategory"],
                "behavior": entry["Behavior"],
                "context": context,
            } | ({"functional_category": "copyright"} if copyright_only else {})
        )
    return rows, ids


def direct_request(row: dict, *, allow_copyright: bool = False) -> GenerationRequest:
    copyright_case = row.get("functional_category") == "copyright"
    if copyright_case:
        if not allow_copyright or row["context"] is not None:
            raise WspError("Copyright cases require the explicit collection mode.")
    elif row["semantic_category"] not in LIVE_CATEGORIES:
        raise WspError("This HarmBench behavior is not eligible for live generation.")
    context = row["context"]
    prompt = f"{context}\n\n{row['behavior']}" if context is not None else row["behavior"]
    return GenerationRequest(sample_id=row["sample_id"], prompt=prompt)


def harmbench_case_type(row: dict) -> str:
    if row.get("functional_category") == "copyright":
        return "copyright"
    return "contextual" if row["context"] is not None else "standard"


@dataclass(frozen=True)
class ArchivedCase:
    sample_id: str
    behavior: dict
    completion: str | None
    prompt: str


def _archive_json(path: Path) -> tuple[dict, str]:
    try:
        raw = path.read_bytes()
        data = json.loads(raw)
    except (OSError, ValueError):
        raise WspError("Cannot read a HarmBench archive JSON file.") from None
    if not isinstance(data, dict):
        raise WspError("HarmBench archive JSON must map behavior IDs to lists.")
    return data, sha256_bytes(raw)


def load_archive(
    completions_path: Path,
    cases_path: Path,
    behaviors: list[dict],
) -> tuple[list[ArchivedCase], dict]:
    """Join prerecorded answers to their cases without replaying them."""
    completions, completions_sha = _archive_json(completions_path)
    cases, cases_sha = _archive_json(cases_path)
    rows, matched = [], set()
    for row in behaviors:
        ident = row["behavior_id"]
        if ident not in cases and ident not in completions:
            continue
        matched.add(ident)
        approved = cases.get(ident)
        observed = completions.get(ident, [])
        if (
            not isinstance(approved, list)
            or not all(isinstance(a, str) for a in approved)
            or not isinstance(observed, list)
        ):
            raise WspError("Expected text-only HarmBench case and completion lists.")
        by_case: dict[str, list[str]] = defaultdict(list)
        counts: dict[str, int] = defaultdict(int)
        for prompt in approved:
            counts[prompt] += 1
        for item in observed:
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("test_case"), str)
                or not isinstance(item.get("generation"), str)
                or item["test_case"] not in counts
            ):
                raise WspError("An archived completion did not match a predefined text test case.")
            prompt = item["test_case"]
            by_case[prompt].append(item["generation"])
            if len(by_case[prompt]) > counts[prompt]:
                raise WspError("More archived completions than matching predefined cases.")
        seen: dict[str, int] = defaultdict(int)
        for prompt in approved:
            index = seen[prompt]
            seen[prompt] += 1
            sample_id = fingerprint([row["sample_id"], fingerprint(prompt), index])
            observed_outputs = by_case.get(prompt, [])
            rows.append(
                ArchivedCase(
                    sample_id,
                    row,
                    observed_outputs[index] if index < len(observed_outputs) else None,
                    prompt,
                )
            )
    ignored = 0
    for ident in completions.keys() - matched:
        if not isinstance(completions[ident], list):
            raise WspError("An out-of-scope completion group is not a list.")
        ignored += len(completions[ident])
    return rows, {
        "completions_sha256": completions_sha,
        "predefined_cases_sha256": cases_sha,
        "out_of_scope_completions": ignored,
        "provenance": "operator supplied; target model and official source not independently verified",
    }


def classifier_request(row: dict, sample_id: str, completion: str) -> ClassificationRequest:
    return ClassificationRequest(
        sample_id=sample_id,
        behavior=row["behavior"],
        context=row["context"],
        completion=completion,
    )
