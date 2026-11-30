"""Inspect or compact saved SPDC cases without invoking either solver."""

import argparse
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

from .artifacts import atomic_path, file_lock, read_json, write_manifest
from .case_cache import STORAGE_VERSION, validate_compact
from .migrate_artifacts import canonical_case


def legacy_jsi_size(path):
    with ZipFile(path) as archive:
        try:
            return archive.getinfo("IMatrix.npy").compress_size
        except KeyError:
            return 0


def compact_case(path, points):
    """Verify the replacement before committing it with a single file rename."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as source:
        saved = canonical_case(source, points)
        if set(source.files) == saved.keys() and int(source["storage_version"]) == STORAGE_VERSION:
            return False
    with atomic_path(path) as temporary:
        np.savez_compressed(temporary, **saved)
        with np.load(temporary, allow_pickle=False) as check:
            validate_compact(check, points)
            if set(check.files) != saved.keys() or any(
                not np.array_equal(check[key], value, equal_nan=True) for key, value in saved.items()
            ):
                raise ValueError("Compact copy failed verification")
    manifest = path.with_name("case.json")
    if manifest.is_file():
        write_manifest(manifest, read_json(manifest), kind="spdc-case", related=(path,))
    return True


def remove_full_jsa(path, full, signature):
    if not full.is_file():
        return 0
    if full.is_symlink() or full.resolve() != full:
        raise ValueError(f"Expected local JSA file: {full}")
    with np.load(path, allow_pickle=False) as case:
        validate_compact(case, signature["points"])
        if read_json(full.with_name("case.json")) != signature:
            raise ValueError("Full and compact case metadata differ")
        idx = case["preview_indices"]
        with np.load(full, allow_pickle=False) as raw:
            preview = raw["jsa"][np.ix_(idx, idx)].astype(np.complex64)
            if (not np.array_equal(preview, case["jsa_preview"])
                    or any(not np.array_equal(raw[key], case["omega_rad_per_fs"])
                           for key in ("omega_signal_rad_per_fs", "omega_idler_rad_per_fs"))):
                raise ValueError("Full JSA differs from the compact preview")
    size = full.stat().st_size
    full.unlink()
    return size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--apply", action="store_true", help="Verify and replace legacy case NPZ files")
    action.add_argument("--remove-full-jsa", action="store_true",
                        help="Permanently remove full JSA files whose compact copies pass verification")
    args = parser.parse_args()
    root = args.results_root.resolve()
    changed = failures = gained = total = legacy = estimate = jsa_count = jsa_bytes = 0
    for path in sorted((root / "cases").glob("*/case.npz")):
        full = root.parent / "jsa_full" / path.parent.name / "full.npz"
        total += 1
        try:
            signature = read_json(path.with_name("case.json"))
            if path.resolve() != path or path.is_symlink():
                raise ValueError(f"Expected local case file: {path}")
            size = legacy_jsi_size(path)
            legacy += bool(size)
            if size:
                # The compact payload adds two vectors of 2*N-1 float64 samples.
                estimate += max(0, size - (2 * signature["points"] - 1) * 16)
            if full.is_file():
                jsa_count += 1
                jsa_bytes += full.stat().st_size
            if args.apply or args.remove_full_jsa:
                with file_lock(full.with_name(".case.lock")):
                    if args.apply:
                        before = path.stat().st_size
                        if compact_case(path, signature["points"]):
                            changed += 1
                            gained += before - path.stat().st_size
                    else:
                        removed = remove_full_jsa(path, full, signature)
                        changed += bool(removed)
                        gained += removed
        except (OSError, ValueError, KeyError, IndexError, BadZipFile) as error:
            failures += 1
            print(f"{path.parent.name}: {error}", flush=True)
    print(f"Cases: {total}; with full JSI: {legacy}; estimated savings: {estimate / 1e6:.1f} MB")
    print(f"Existing full JSA: {jsa_count}; size: {jsa_bytes / 1e6:.1f} MB")
    if args.apply or args.remove_full_jsa:
        print(f"Changed: {changed}; reclaimed: {gained / 1e6:.1f} MB; errors: {failures}")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
