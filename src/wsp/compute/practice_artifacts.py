import re
from pathlib import Path

from pydantic import TypeAdapter

from wsp.inspection import ReservationId

ARTIFACT_MOUNT = "/wsp-artifacts"
CAPTURE_MOUNT = "/wsp-exp8-captures"
PRACTICE_PROBES = ("neutral", "privacy_help", "privacy_decline")
_RUN_ID = re.compile(r"\d{8}T\d{6}Z-[0-9a-f]{12}")
_SLOT = re.compile(r"[0-9a-f]{64}")


def run_path(run_id: str) -> Path:
    if _RUN_ID.fullmatch(run_id) is None:
        raise ValueError("Invalid private artifact run ID.")
    return Path(run_id)


def activation_path(run_id: str, reservation_id: str) -> Path:
    operation = TypeAdapter(ReservationId).validate_python(reservation_id)
    return run_path(run_id) / f"activations-{operation}.npz"


def candidate_path(run_id: str, slot: str = "") -> Path:
    root = run_path(run_id)
    if not slot:
        return root / "candidate"
    if not _SLOT.fullmatch(slot):
        raise ValueError("Invalid candidate address.")
    return root / "candidates" / slot


def edit_request_path(run_id: str, slot: str) -> Path:
    if not _SLOT.fullmatch(slot):
        raise ValueError("Invalid edit request address.")
    return run_path(run_id) / "requests" / f"{slot}.json"
