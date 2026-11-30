"""Stream an operator-verified private artifact to local storage."""

import hashlib
import os
import re
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from pathlib import Path, PureWindowsPath

from filelock import FileLock, Timeout

from wsp.compute.storage import MANIFEST, SnapshotRequest, read_checkpoint
from wsp.errors import WspError
from wsp.schemas import Checkpoint
from wsp.utils.files import private_directory
from wsp.utils.hashing import canonical_json, fingerprint, sha256_bytes, sha256_file

STAGING_DIRECTORY = ".wsp-receive"


@contextmanager
def _locked_staging(destination: Path, root: Path):
    directory = root / STAGING_DIRECTORY
    try:
        private_directory(directory)
    except FileExistsError:
        pass
    if directory.is_symlink() or not directory.is_dir():
        raise WspError("Private transfer staging must be a directory without links.")
    key = fingerprint(os.path.normcase(str(destination.parent.resolve() / destination.name)))
    part = directory / f"{key}.part"
    try:
        with FileLock(directory / f"{key}.lock", timeout=0):
            if part.exists() or part.is_symlink():
                if part.is_symlink() or not part.is_file():
                    raise WspError("An interrupted private transfer has an unexpected artifact.")
                part.unlink()
            try:
                yield part
            finally:
                part.unlink(missing_ok=True)
    except Timeout:
        raise WspError("Another process is writing this private artifact.") from None


def _verify_file(path: Path, size: int, sha256: str) -> None:
    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_size != size
        or sha256_file(path) != sha256
    ):
        raise WspError("An existing file differs from the expected private artifact.")


def receive_verified_file(
    destination: Path, size: int, sha256: str, chunks: Callable[[], Iterable[bytes]]
) -> Path:
    """Resume a file by hash or publish it atomically after confirming size and digest."""
    return _receive_verified_file(destination, size, sha256, chunks, destination.parent.parent)


def _receive_verified_file(
    destination: Path,
    size: int,
    sha256: str,
    chunks: Callable[[], Iterable[bytes]],
    staging_root: Path,
) -> Path:
    if type(size) is not int or size < 0 or not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise WspError("The private file receipt has an invalid size or digest.")
    try:
        with _locked_staging(destination, staging_root) as staging:
            if destination.exists() or destination.is_symlink():
                _verify_file(destination, size, sha256)
                return destination
            digest = hashlib.sha256()
            received = 0
            with staging.open("xb") as stream:
                for chunk in chunks():
                    if not isinstance(chunk, bytes) or len(chunk) > size - received:
                        raise WspError("The private file stream exceeded its declared size.")
                    digest.update(chunk)
                    stream.write(chunk)
                    received += len(chunk)
                if received != size or digest.hexdigest() != sha256:
                    raise WspError("The private file stream did not match its size and digest.")
                stream.flush()
                os.fsync(stream.fileno())
            try:
                # Both operations publish atomically and fail if the destination exists.
                if os.name == "nt":
                    staging.rename(destination)
                else:
                    os.link(staging, destination)
            except FileExistsError:
                _verify_file(destination, size, sha256)
        return destination
    except OSError:
        raise WspError("Cannot persist the verified private file.") from None


def export_verified_checkpoint(
    destination: Path, proof: Checkpoint, chunks: Callable[[str], Iterable[bytes]]
) -> Path:
    """Resume downloading a checkpoint one verified file at a time, manifest last."""
    names = {file.name for file in proof.files}
    if (
        len({name.casefold() for name in names}) != len(proof.files)
        or any(
            not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name)
            or name.endswith(".")
            or PureWindowsPath(name).is_reserved()
            for name in names
        )
        or MANIFEST.casefold() in {name.casefold() for name in names}
        or proof.fingerprint != fingerprint([f.model_dump(mode="json") for f in proof.files])
    ):
        raise WspError("The checkpoint export receipt has an invalid inventory or fingerprint.")
    request = SnapshotRequest(model_id=proof.model_id, revision=proof.revision)
    manifest = destination / MANIFEST
    # Keep interrupted shard transfers above the evaluation artifact tree so
    # their partial bytes cannot be included in a finalized run manifest.
    staging_root = destination.parent.parent
    try:
        if not destination.exists():
            try:
                private_directory(destination)
            except FileExistsError:
                pass
        if (
            destination.is_symlink()
            or not destination.is_dir()
            or any(file.name not in names | {MANIFEST} for file in destination.iterdir())
        ):
            raise WspError("The private checkpoint destination has an unrelated artifact.")
        if manifest.exists() or manifest.is_symlink():
            with _locked_staging(manifest, staging_root):
                if (
                    manifest.is_symlink()
                    or read_checkpoint(destination, request, rehash=True) != proof
                ):
                    raise WspError(
                        "The existing checkpoint export differs from the expected proof."
                    )
            return destination
        for file in proof.files:
            _receive_verified_file(
                destination / file.name,
                file.size,
                file.sha256,
                lambda: chunks(file.name),
                staging_root,
            )
        blob = canonical_json(proof.model_dump(mode="json")) + b"\n"
        _receive_verified_file(
            manifest, len(blob), sha256_bytes(blob), lambda: (blob,), staging_root
        )
        if read_checkpoint(destination, request) != proof:
            raise WspError("The exported checkpoint inventory differs from the expected proof.")
        return destination
    except (OSError, ValueError):
        raise WspError("Cannot independently verify the checkpoint export.") from None
