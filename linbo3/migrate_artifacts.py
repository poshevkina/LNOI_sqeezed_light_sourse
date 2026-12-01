"""Stage and verify the current artifact format without running a solver."""

import argparse
import csv
import json
from hashlib import file_digest
from pathlib import Path
from shutil import copy2

import numpy as np
import pandas as pd

from .artifacts import artifact_document, atomic_path, file_hash, relative_path, write_json
from .case_cache import STORAGE_VERSION, projections, validate_compact, validate_summary_row
from .maintenance import maintenance_guard
from .saved_modes import validate_modal_table


ROOTS = ("results", "field_maps", "jsa_full")
PATH_KEYS = {"npz", "mph", "model", "comsol_path", "field_reference", "source_2d"}
CASE_ALIASES = {
    "w_grid": "omega_rad_per_fs",
    "lmb_grid": "wavelength_nm",
    "S": "singular_values",
    "normalized_eigenvalues": "schmidt_weights",
    "plot_omega_rad_per_fs": "preview_omega_rad_per_fs",
    "preview_omega_signal_rad_per_fs": "preview_omega_rad_per_fs",
    "preview_omega_idler_rad_per_fs": "preview_omega_rad_per_fs",
}


def canonical_case(arrays, points):
    arrays = dict(arrays)
    for old, new in CASE_ALIASES.items():
        if old in arrays:
            value = arrays.pop(old)
            if not np.array_equal(arrays.setdefault(new, value), value, equal_nan=True):
                raise ValueError(f"Conflicting arrays: {old}, {new}")
    if "IMatrix" in arrays:
        full = arrays.pop("IMatrix")
        projected = projections(arrays["omega_rad_per_fs"], full)
        for key, value in projected.items():
            if not np.array_equal(arrays.setdefault(key, value), value):
                raise ValueError(f"Saved projection differs: {key}")
        idx = arrays["preview_indices"]
        if not np.array_equal(arrays["plot_jsi"], full[np.ix_(idx, idx)]):
            raise ValueError("Saved preview differs from the full matrix")
    arrays["storage_version"] = np.asarray(STORAGE_VERSION)
    validate_compact(arrays, points)
    return arrays


def _load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _artifact_kind(path, data, metadata):
    if path.name == "case.json":
        return "spdc-full" if (path.parent / "full.npz").is_file() else "spdc-case"
    if path.stem.endswith("_field") and "field_sha256" in data:
        return "comsol-field-reference"
    if path.name == "settings.json":
        if "field_sha256" in data:
            return "comsol-fields"
        if "isolated" in data:
            return "comsol-cross-section"
        if "section_sha256" in data:
            return "comsol-sbend-result"
    return metadata["kind"] if metadata else path.stem


def _verify_modal_reference(path, payload):
    field = (path.parent / payload["npz"]).resolve()
    csv_path = path.with_name(path.name.removesuffix("_field.json") + "_raw.csv")
    if not field.is_file() or not csv_path.is_file():
        return 0
    with field.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != payload["field_sha256"]:
            raise ValueError(f"Modal reference checksum differs: {path}")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as arrays:
            table = pd.read_csv(csv_path, float_precision="round_trip")
            validate_modal_table(table, arrays["wavelength_um"], arrays["neff"], arrays["outer_solnum"],
                                 arrays["solnum"], wavelengths=payload["wavelengths_um"], label=path)
    return len(table)


class ArtifactMigration:
    def __init__(self, project, staging):
        self.project = Path(project).resolve(strict=True)
        self.staging = Path(staging).resolve()
        if any(self.staging.is_relative_to(self.project / name) for name in ROOTS):
            raise ValueError("Choose a staging directory outside the artifact roots")

    def files(self, pattern):
        for name in ROOTS:
            root = self.project / name
            yield from (path for path in sorted(root.rglob(pattern)) if path.is_file() and not path.is_symlink()
                        and not any(part.startswith('.') for part in path.relative_to(root).parts))

    def plan(self):
        manifests = list(self.files("*.json"))
        cases = list(self.files("case.npz"))
        tables = list(self.files("*.csv"))
        return manifests, cases, tables

    def _references(self, path, values, missing):
        targets = set()
        for key in PATH_KEYS:
            value = values.get(key)
            if not isinstance(value, str) or not value.strip():
                continue
            candidate = Path(value)
            if key == "model" and candidate.suffix.lower() != ".mph":
                continue
            target = (path.parent / candidate).resolve()
            if not target.is_file() and key == "model" and not candidate.is_absolute():
                project_model = (self.project / candidate).resolve()
                if project_model.is_file():
                    target = project_model
            if not target.is_file() and not target.is_dir():
                missing.add((path.relative_to(self.project).as_posix(), key, value))
            if target.is_relative_to(self.project) and not target.is_dir():
                targets.add(target)
        return targets

    def stage(self):
        manifests, cases, tables = self.plan()
        changed, missing = {}, set()
        checked_mode_rows = 0
        for path in cases:
            source_hash = file_hash(path)
            metadata = _load(path.with_suffix(".json"))
            with np.load(path, allow_pickle=False) as source:
                arrays = canonical_case(source, metadata["points"])
                if set(source.files) == arrays.keys() and int(source["storage_version"]) == STORAGE_VERSION:
                    continue
            relative = path.relative_to(self.project)
            destination = self.staging / "new" / relative
            with atomic_path(destination) as temporary:
                np.savez_compressed(temporary, **arrays)
                with np.load(temporary, allow_pickle=False) as saved:
                    if set(saved.files) != arrays.keys() or any(
                        not np.array_equal(saved[key], value, equal_nan=True) for key, value in arrays.items()
                    ):
                        raise ValueError(f"Staged arrays differ: {relative}")
            changed[relative.as_posix()] = source_hash

        for path in manifests:
            source_hash = file_hash(path)
            data = _load(path)
            if not isinstance(data, dict):
                continue
            metadata = data.pop("_artifact", None)
            if metadata is not None and metadata.get("schema_version") != 1:
                raise ValueError(f"Unsupported artifact schema: {path}")
            related = self._references(path, data, missing)
            if path.with_suffix(".npz").is_file():
                related.add(path.with_suffix(".npz"))
            if "recipe" in data and (path.parent / "sections.npz").is_file():
                related.add(path.parent / "sections.npz")
            if path.name == "settings.json" and "field_sha256" in data:
                related.add(path.parent / "field.npz")
            if path.name == "settings.json" and "isolated" in data:
                related.add(path.parent / "modes.npz")
            if path.name == "case.json" and (path.parent / "full.npz").is_file():
                related.add(path.parent / "full.npz")
            if metadata:
                related.update((path.parent / target).resolve() for target in metadata["references"])
            kind = _artifact_kind(path, data, metadata)
            if kind == "comsol-field-reference":
                checked_mode_rows += _verify_modal_reference(path, data)
            value = artifact_document(path, data, kind=kind, related=sorted(related))
            for target in related:
                if target.is_relative_to(self.project) and target.relative_to(self.project).as_posix() in changed:
                    staged = self.staging / "new" / target.relative_to(self.project)
                    value["_artifact"]["references"][relative_path(path.parent, target)] = file_hash(staged)
            if metadata == value["_artifact"]:
                continue
            relative = path.relative_to(self.project)
            destination = self.staging / "new" / relative
            write_json(destination, value)
            if _load(destination) != value:
                raise ValueError(f"Staged manifest differs: {relative}")
            changed[relative.as_posix()] = source_hash

        checked_rows = 0
        for path in tables:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                rows = csv.DictReader(stream)
                if set(rows.fieldnames or ()) & PATH_KEYS:
                    for row in rows:
                        self._references(path, row, missing)
                        if row.get("case_key") and row.get("npz"):
                            source = (path.parent / row["npz"]).resolve()
                            if source.is_file() and source.is_relative_to(self.project):
                                relative = source.relative_to(self.project)
                                candidate = self.staging / "new" / relative if relative.as_posix() in changed else source
                                with np.load(candidate, allow_pickle=False) as arrays:
                                    validate_summary_row(arrays, _load(source.with_suffix(".json")), row)
                                checked_rows += 1
        report = dict(changed=changed, staged_sha256={key: file_hash(self.staging / "new" / key) for key in changed},
                      unresolved=sorted(missing), checked_tables=len(tables), checked_case_rows=checked_rows,
                      checked_mode_rows=checked_mode_rows)
        write_json(self.staging / "migration.json", report)
        return report

    def install(self):
        report = _load(self.staging / "migration.json")
        with maintenance_guard(self.project / "results"):
            changes = []
            referenced = {}
            for relative, checksum in report["changed"].items():
                path = self.project / relative
                if path.resolve() != path or not any(path.is_relative_to(self.project / name) for name in ROOTS):
                    raise ValueError(f"Unexpected migration destination: {relative}")
                staged = self.staging / "new" / relative
                staged_hash = file_hash(staged)
                if staged_hash != report["staged_sha256"][relative]:
                    raise ValueError(f"Staged file changed: {relative}")
                current = file_hash(path)
                if current == staged_hash:
                    continue
                if current != checksum:
                    raise ValueError(f"Source changed after staging: {relative}")
                if path.suffix == ".json":
                    for reference, expected in _load(staged)["_artifact"]["references"].items():
                        target = (path.parent / reference).resolve()
                        new_hash = report["staged_sha256"].get(relative_path(self.project, target))
                        if new_hash is None:
                            if target not in referenced:
                                referenced[target] = file_hash(target) if target.is_file() else None
                            new_hash = referenced[target]
                        if new_hash != expected:
                            raise ValueError(f"Referenced file changed after staging: {target}")
                changes.append((path, staged, self.staging / "previous" / relative))
            for path, _, backup in changes:
                backup.parent.mkdir(parents=True, exist_ok=True)
                if not backup.exists():
                    copy2(path, backup)
            for path, staged, _ in changes:
                with atomic_path(path) as temporary:
                    copy2(staged, temporary)
        return len(changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--staging", type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--stage", action="store_true")
    action.add_argument("--install", action="store_true")
    args = parser.parse_args()
    migration = ArtifactMigration(args.project, args.staging or args.project / ".artifact-migration")
    if args.install:
        print(f"Installed {migration.install()} files")
    elif args.stage:
        report = migration.stage()
        print(f"Staged {len(report['changed'])} files. Unresolved links: {len(report['unresolved'])}")
    else:
        manifests, cases, tables = migration.plan()
        print(f"Plan: {len(manifests)} manifests, {len(cases)} compact cases, {len(tables)} report tables")


if __name__ == "__main__":
    main()
