import platform
import sys
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version

from wsp.utils.hashing import fingerprint


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def installed_versions(*names: str) -> dict[str, str]:
    result = {}
    for name in names:
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            continue
    return result


def local_provenance() -> dict:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "implementation": sys.implementation.name,
        "packages": installed_versions(
            "wsp-research",
            "modal",
            "openai",
            "httpx",
            "pydantic",
            "alpaca-eval",
            "numpy",
            "pandas",
            "scikit-learn",
            "scipy",
            "datasets",
            "patsy",
            "setuptools",
        ),
    }


def batch_seed(seed: int, sample_ids: list[str]) -> int:
    return int(fingerprint([seed, sample_ids])[:16], 16) % (2**63)


def ordered_ids(ids: list[str], seed: int, domain: str) -> list[str]:
    return sorted(ids, key=lambda i: (fingerprint([seed, domain, i]), i))
