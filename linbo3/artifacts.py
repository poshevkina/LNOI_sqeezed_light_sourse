"""Portable paths and atomic writes for published calculation outputs."""

from contextlib import contextmanager
from datetime import datetime, timezone
import errno
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep

import numpy as np


def digest_json(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_json(path):
    return read_artifact_document(path)[0]


def read_artifact_document(path):
    """Return the payload and the versioned reference metadata."""
    with Path(path).open(encoding="utf-8-sig") as file:
        value = json.load(file)
    metadata = value.pop("_artifact", None) if isinstance(value, dict) else None
    if metadata is not None:
        if not isinstance(metadata, dict) or metadata.get("schema_version") != 1:
            raise ValueError(f"Unsupported artifact schema: {path}")
    return value, metadata


def relative_path(base, target):
    try:
        return Path(os.path.relpath(target, base)).as_posix()
    except ValueError:
        # Windows cannot make a path relative across drive letters.
        return Path(target).resolve().as_posix()


@contextmanager
def file_lock(path, *, wait=True):
    """Hold an OS lock released automatically when the process exits."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt

            while True:
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as error:
                    if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
                    if not wait:
                        raise BlockingIOError(errno.EAGAIN, "Lock already held", path) from error
                    sleep(.1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


@contextmanager
def atomic_path(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as file:
        temporary = Path(file.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    with atomic_path(path) as temporary:
        temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def artifact_document(path, value, *, kind=None, related=()):
    """Add portable metadata while keeping the scientific recipe and its identity intact."""
    path = Path(path)
    references = {}
    for target in related:
        target = Path(target)
        references[relative_path(path.parent, target)] = file_hash(target) if target.is_file() else None
    metadata = dict(schema_version=1, kind=kind or path.stem, references=references)
    return {"_artifact": metadata, **value}


def write_manifest(path, value, *, kind=None, related=()):
    write_json(path, artifact_document(path, value, kind=kind, related=related))


def save_arrays(path, payload):
    with atomic_path(path) as temporary:
        np.savez_compressed(temporary, **payload)


def write_csv(path, table, **kwargs):
    with atomic_path(path) as temporary:
        table.to_csv(temporary, index=False, **kwargs)


def results_root_for(path):
    """Resolve results/ from a path inside one of its COMSOL runs or studies."""
    path = Path(path).resolve()
    for parent in (path, *path.parents):
        if parent.parent.name == "comsol" and (parent / "config.json").is_file():
            return parent.parent.parent
        if parent.parent.name == "studies" and (parent.parent.parent / "comsol").is_dir():
            return parent.parent.parent
    return None


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def latest_directory(root, manifest_name):
    manifests = list(Path(root).glob(f"*/{manifest_name}"))
    def freshness(path):
        value = read_json(path)
        return value.get("completed_at", value.get("started_at", "")), path.stat().st_mtime_ns, path.name

    return max(manifests, key=freshness).parent if manifests else None
