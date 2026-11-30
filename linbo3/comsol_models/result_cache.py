"""Verified storage of COMSOL 3D results and prepared models."""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path

import numpy as np

from ..artifacts import digest_json, file_hash, file_lock, read_artifact_document, read_json, save_arrays, write_manifest
from .coupler_3d.analysis import OutputPlane
from ..modal_projection import OutputModes


@dataclass(frozen=True)
class SBendResult:
    path: Path
    recipe: dict
    modes: dict
    section_sha256: tuple
    sha256: str

    @property
    def settings(self):
        return deepcopy(self.recipe["parameters"])

    @contextmanager
    def open_arrays(self):
        with self.path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != self.sha256:
                raise ValueError(f"Изменились данные S-изгиба: {self.path}")
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as data:
                yield data

    def arrays(self):
        with self.open_arrays() as data:
            return {key: data[key] for key in data.files}

    @property
    def amplitudes(self):
        with self.open_arrays() as data:
            return data["amplitudes"]

    def output_fields(self):
        """Return the saved complex E/H at the outlet reference plane."""
        with self.open_arrays() as data:
            return data["electric"][-1], data["magnetic"][-1]

    @property
    def output_modes(self):
        with self.open_arrays() as data:
            if "output_basis_e" not in data:
                raise ValueError("В архиве отсутствует выходной базис. Нужен прогон с опцией spatial.")
            return OutputModes.from_arrays(data, self.modes["outgoing"])


@dataclass(frozen=True)
class SBendArtifacts:
    folder: Path
    export_path: Path
    recipe: dict

    @property
    def output_path(self):
        return self.folder / "sections.npz"

    @property
    def completed_path(self):
        return self.folder / "settings.json"


@dataclass(frozen=True)
class StraightCouplerResult:
    path: Path
    recipe: dict
    sha256: str

    @property
    def settings(self):
        return deepcopy(self.recipe)

    def arrays(self):
        with self.path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != self.sha256:
                raise ValueError(f"Result checksum changed: {self.path}")
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as data:
                return {key: data[key] for key in data.files}

    @property
    def bma_neff(self):
        return self.arrays()["bma_neff"]


@dataclass(frozen=True)
class StraightArtifacts:
    folder: Path
    recipe: dict

    @property
    def prepared(self):
        return self.folder / "model.mph"

    @property
    def solved(self):
        return self.folder / "solved.mph"

    @property
    def fields(self):
        return self.folder / "sections.npz"

    @property
    def completion(self):
        return self.folder / "complete.json"


class ComsolResultCache:
    def __init__(self, comsol_root):
        self.root = Path(comsol_root)
        self.sbend_root = self.root / "sbend"

    @staticmethod
    def save_plane(path, plane, recipe):
        path = Path(path)
        if path.suffix.lower() != ".npz":
            raise ValueError("Choose a .npz path for the output plane")
        manifest = path.with_suffix(".json")
        with file_lock(path.with_suffix(".lock")):
            if path.exists() or manifest.exists():
                raise FileExistsError(f"Choose a new output path: {path}")
            plane.validate()
            save_arrays(path, vars(plane))
            try:
                write_manifest(manifest, recipe, kind="comsol-straight-output-plane", related=(path,))
            except BaseException:
                path.unlink(missing_ok=True)
                raise
        return path


    @staticmethod
    def load_plane(path):
        path = Path(path)
        recipe, meta = read_artifact_document(path.with_suffix(".json"))
        if not meta or meta.get("kind") != "comsol-straight-output-plane" or recipe.get("version") != 1:
            raise ValueError(f"Unsupported straight-coupler output plane: {path}")
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != meta.get("references", {}).get(path.name):
                raise ValueError(f"Output plane checksum changed: {path}")
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as data:
                plane = OutputPlane(data["x_m"], data["y_m"], float(data["z_m"]), int(data["direction"]),
                                    data["electric"], data["magnetic"], data["poynting_z_w_m2"])
        plane.validate()
        return plane, recipe

    def straight(self, recipe):
        key = f"{recipe['family'].lower()}-{digest_json(recipe)[:16]}"
        return StraightArtifacts(self.root / "coupler-3d-numeric" / key, deepcopy(recipe))

    @staticmethod
    def load_straight(location):
        try:
            stored = read_json(location.completion)
            checksum = file_hash(location.fields)
            if stored == dict(location.recipe, sha256=checksum,
                              prepared_sha256=file_hash(location.prepared)):
                return StraightCouplerResult(location.fields, deepcopy(location.recipe), checksum)
        except (OSError, ValueError, KeyError):
            return None

    @staticmethod
    def prepared_straight(location):
        try:
            checksum = file_hash(location.prepared)
        except OSError:
            return None
        for manifest in (location.prepared.with_suffix(".json"), location.completion):
            try:
                stored = read_json(manifest)
                stored.pop("sha256", None)
                if stored == dict(location.recipe, prepared_sha256=checksum):
                    return location.prepared
            except (AttributeError, OSError, ValueError, KeyError):
                continue

    def _ensure_straight_mph(self, location, prepare):
        if self.prepared_straight(location) is None:
            prepare(location.prepared)
            write_manifest(location.prepared.with_suffix(".json"),
                           dict(location.recipe, prepared_sha256=file_hash(location.prepared)),
                           kind="comsol-mph-export", related=(location.prepared,))
        return location.prepared

    def prepare_straight(self, location, prepare):
        with file_lock(location.folder / ".case.lock"):
            return self._ensure_straight_mph(location, prepare)

    @staticmethod
    def saved_straight_solution(location):
        path = location.solved
        try:
            stored = read_json(path.with_suffix(".json"))
            if stored == dict(location.recipe, sha256=file_hash(path),
                              prepared_sha256=file_hash(location.prepared)):
                return path
        except (OSError, ValueError, KeyError):
            return None

    def solve_straight(self, location, *, prepare, compute, allow_compute, keep_solution=False):
        result = self.load_straight(location)
        if result is not None and (not keep_solution or self.saved_straight_solution(location)):
            return result
        if not allow_compute:
            raise FileNotFoundError(f"No verified Frequency Domain result: {location.fields}")
        with file_lock(location.folder / ".case.lock"):
            result = self.load_straight(location)
            if result is not None and (not keep_solution or self.saved_straight_solution(location)):
                return result
            error_path = location.folder / "error.json"
            try:
                prepared = self._ensure_straight_mph(location, prepare)
                save_arrays(location.fields, compute(prepared))
                write_manifest(location.completion,
                               dict(location.recipe, sha256=file_hash(location.fields),
                                    prepared_sha256=file_hash(prepared)),
                               kind="comsol-numeric-bma-result", related=(location.fields, prepared))
                if keep_solution:
                    path = location.solved
                    write_manifest(path.with_suffix(".json"),
                                   dict(location.recipe, sha256=file_hash(path),
                                        prepared_sha256=file_hash(prepared)),
                                   kind="comsol-solved-mph", related=(path, prepared))
            except Exception as error:
                write_manifest(error_path, {"error": str(error)})
                raise
            error_path.unlink(missing_ok=True)
            return self.load_straight(location)

    @staticmethod
    def load_sbend_output(path):
        """Read a saved spatial output on disk without COMSOL or a 2D basis lookup."""
        path = Path(path)
        if path.suffix != ".npz":
            path /= "sections.npz"
        metadata = read_json(path.with_name("settings.json"))
        result = SBendResult(path, metadata.get("recipe", {}), metadata["modes"],
                             tuple(metadata.get("section_sha256", ())), metadata["sha256"])
        return result.output_modes

    def sbend(self, parameters, source_hash, sections):
        recipe = dict(version=3, source_sha256=source_hash, parameters=deepcopy(parameters),
                      sections=[dict(section) for section in sections])
        stem = "-".join((parameters["name"], parameters["family"].lower(), parameters["side"]))
        case_id = f"{stem}-{digest_json(recipe)[:16]}"
        return SBendArtifacts(self.sbend_root / case_id, self.sbend_root / "exports" / f"{case_id}.mph", recipe)

    @staticmethod
    def _verified(location, manifest, data, checksums):
        if len(checksums) != 3 or not all(checksums):
            return None
        try:
            stored = read_json(manifest)
            if (stored["recipe"] == location.recipe and stored["section_sha256"] == list(checksums)
                    and isinstance(stored["modes"], dict) and stored["sha256"] == file_hash(data)):
                return stored
        except (KeyError, OSError, TypeError, ValueError):
            return None

    def load_sbend(self, location, checksums):
        stored = self._verified(location, location.completed_path, location.output_path, checksums)
        if stored is not None:
            return SBendResult(location.output_path, stored["recipe"], stored["modes"],
                               tuple(stored["section_sha256"]), stored["sha256"])

    def prepared_sbend(self, location, checksums):
        path = location.export_path
        if self._verified(location, path.with_suffix(".json"), path, checksums) is not None:
            return path

    def solve_sbend(self, location, checksums, modes, compute, *, allow_compute):
        result = self.load_sbend(location, checksums)
        if result is not None:
            return result
        if not allow_compute:
            raise FileNotFoundError(f"Нет проверенного расчёта Frequency Domain: {location.output_path}")
        with file_lock(location.folder / ".case.lock"):
            result = self.load_sbend(location, checksums)
            if result is not None:
                return result
            error_path = location.folder / "error.json"
            try:
                recovery = location.export_path.parent / "recovery" / location.export_path.name
                save_arrays(location.output_path, compute(location.folder, recovery))
                self._record(location, location.completed_path, location.output_path, checksums,
                             modes, "comsol-sbend-result")
            except Exception as error:
                write_manifest(error_path, {"error": str(error)})
                raise
            error_path.unlink(missing_ok=True)
            return self.load_sbend(location, checksums)

    def prepare_sbend(self, location, checksums, modes, prepare):
        path = location.export_path
        with file_lock(path.with_suffix(".lock")):
            if self.prepared_sbend(location, checksums) is None:
                prepare(location.folder, path)
                self._record(location, path.with_suffix(".json"), path, checksums, modes, "comsol-mph-export")
        return path

    @staticmethod
    def _record(location, manifest, data, checksums, modes, kind):
        write_manifest(manifest, dict(recipe=location.recipe, modes=modes, section_sha256=list(checksums),
                                     sha256=file_hash(data)), kind=kind, related=(data,))
