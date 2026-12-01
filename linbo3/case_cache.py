"""Share SPDC numerical cases between studies, independent of their reports."""

import hashlib
import json
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import pandas as pd

from .artifacts import (
    digest_json, file_hash, file_lock, read_artifact_document, read_json,
    relative_path, results_root_for, save_arrays, write_manifest,
)
from .frequency import LIGHT_SPEED_M_PER_FS
from .spdc import PulseConfig, sum_frequency_distribution


CASE_VERSION = 1
PREVIEW_POINTS = 129
STORAGE_VERSION = 3


def projections(grid, jsi):
    omega_sum, mass = sum_frequency_distribution(grid, jsi)
    step = grid[1] - grid[0]
    return dict(S_s=jsi.sum(axis=0) * step, S_i=jsi.sum(axis=1) * step,
                omega_sum=omega_sum, sum_frequency_mass=mass)


def validate_compact(case, points):
    preview_size = min(points, PREVIEW_POINTS)
    shapes = {
        "omega_rad_per_fs": (points,), "wavelength_nm": (points,), "schmidt_weights": (points,),
        "S_s": (points,), "S_i": (points,),
        "preview_indices": (preview_size,), "jsa_preview": (preview_size, preview_size),
        "plot_jsi": (preview_size, preview_size), "omega_sum": (2 * points - 1,),
        "sum_frequency_mass": (2 * points - 1,), "K": (),
    }
    if ("IMatrix" in case or int(case["storage_version"]) != STORAGE_VERSION
            or any(np.shape(case[name]) != shape or not np.isfinite(case[name]).all()
                   for name, shape in shapes.items())):
        raise ValueError("Invalid compact SPDC case")
    expected = np.rint(np.linspace(0, points - 1, preview_size)).astype(int)
    if (not np.array_equal(case["preview_indices"], expected)
            or not np.isclose(case["sum_frequency_mass"].sum(), 1.0)
            or not np.isclose(case["schmidt_weights"].sum(), 1.0)
            or not np.isclose(case["K"], 1 / np.sum(case["schmidt_weights"]**2))):
        raise ValueError("Invalid preview grid or weights")


def validate_summary_row(case, metadata, row):
    if metadata.get("case_key") != row["case_key"]:
        raise ValueError("Ключ случая не совпадает со сводкой")
    points = int(metadata["points"])
    validate_compact(case, points)
    checks = dict(K=float(case["K"]), N_POINTS=points, t_fs=metadata["pulse_fwhm_fs"],
                  DW=metadata["half_window_rad_per_fs"], width_um=metadata["width_um"])
    if "degree" in row:
        checks["degree"] = int(str(metadata["method"]).removeprefix("poly"))
    for key, value in checks.items():
        if key in row and not np.isclose(float(row[key]), value, rtol=1e-10, atol=1e-12):
            raise ValueError(f"Строка отчёта и случай расходятся: {key}")


def _summarize_spectrum(spectrum, jsi):
    grid = spectrum.angular_frequency_rad_per_fs
    step = grid[1] - grid[0]
    signal, idler = jsi.sum(axis=0) * step, jsi.sum(axis=1) * step
    border = (jsi[0, :].sum() + jsi[-1, :].sum()
              + jsi[1:-1, 0].sum() + jsi[1:-1, -1].sum()) / jsi.sum()
    return dict(
        omega_rad_per_fs=grid, wavelength_nm=spectrum.wavelength_nm,
        singular_values=spectrum.singular_values, schmidt_weights=spectrum.schmidt_weights,
        K=spectrum.schmidt_number, Lambda_um=abs(spectrum.signed_poling_period_um),
        Lambda_signed_um=spectrum.signed_poling_period_um, delta_k0_per_m=spectrum.delta_k0_per_m,
        S_s=signal, S_i=idler, S_s_norm=signal / signal.max(), S_i_norm=idler / idler.max(),
        border_fraction=border,
    )


def _checked_manifest(path, manifest):
    stored, metadata = read_artifact_document(manifest)
    if metadata is not None:
        references = metadata.get("references", {})
        checksum = references.get(relative_path(manifest.parent, path))
        if checksum is not None and file_hash(path) != checksum:
            raise ValueError(f"Изменился спектральный файл: {path}")
    return stored


@dataclass(frozen=True)
class SpectralResult:
    path: Path
    values: dict
    reused: bool
    case_key: str | None = None

    @property
    def schmidt_number(self):
        return float(self.values["K"])

    @property
    def marginal_spectra(self):
        return self.values["S_s"], self.values["S_i"]

    @property
    def preview(self):
        if "plot_jsi" in self.values:
            return self.values["jsa_preview"], self.values["plot_jsi"]
        with SpectrumCache.open_arrays(self.path) as saved:
            points = len(saved["omega_rad_per_fs"])
            indices = np.rint(np.linspace(0, points - 1, min(points, PREVIEW_POINTS))).astype(int)
            selection = np.ix_(indices, indices)
            jsa = saved["fMatrix"][selection].astype(np.complex64) if "fMatrix" in saved else None
            return jsa, saved["IMatrix"][selection]


class SpectrumCache:
    def __init__(self, results_root=None):
        self.results_root = Path(results_root) if results_root is not None else None

    def compact(self, modes, fits, settings, *, method, width, compute, reuse=True):
        path, full, signature = self._compact_paths(self.results_root, modes, fits, settings, method=method, width=width)
        if compute is None:
            values = self._read_compact(path, signature)
            if values is None:
                raise FileNotFoundError(f"Нет проверенного спектрального случая: {path}")
            return SpectralResult(path, values, True, signature["case_key"])
        values, reused = self.resolve_compact(path, full, signature, compute, reuse=reuse)
        return SpectralResult(path, values, reused, signature["case_key"])

    @staticmethod
    def local_path(folder, study, width, degree, pump_mode, pulse, length_m, save_jsa):
        digest = hashlib.sha256()
        settings = dict(
            version=2, fit_coordinate="omega_rad_per_fs", pulse=asdict(pulse),
            width=width, degree=degree, length_m=length_m,
            wavelength_um=study.pump_wavelength_um, save_jsa=save_jsa,
            pump_mode=pump_mode, signal_mode=study.signal_mode, idler_mode=study.idler_mode,
        )
        digest.update(json.dumps(settings, sort_keys=True).encode())
        modes, fits = study.triplet(width, degree, pump_mode)
        for mode, poly in zip(modes, fits, strict=True):
            for values in (mode.wavelength_um, mode.neff, poly.coef, poly.domain, poly.window):
                digest.update(np.asarray([len(values)], dtype="<i8").tobytes())
                digest.update(np.asarray(values, dtype="<f8").tobytes())
        return Path(folder) / f"{pulse.tag}_d{degree}_p{pump_mode}_{digest.hexdigest()[:20]}.npz"

    @staticmethod
    @contextmanager
    def open_arrays(path):
        path = Path(path)
        manifest = path.with_name("case.json") if path.name in ("case.npz", "full.npz") else path.with_suffix(".json")
        if manifest.is_file():
            _checked_manifest(path, manifest)
        with np.load(path, allow_pickle=False) as saved:
            yield saved

    @staticmethod
    def report_path(folder, row):
        path = (Path(folder) / row["npz"]).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        if read_json(path.with_name("case.json")).get("case_key") != row["case_key"]:
            raise ValueError(f"Ключ случая не совпадает со сводкой: {path}")
        return path

    def read_report_case(self, folder, row):
        path = self.report_path(folder, row)
        metadata = read_json(path.with_name("case.json"))
        with self.open_arrays(path) as saved:
            values = {key: saved[key] for key in saved.files}
        validate_summary_row(values, metadata, row)
        return SpectralResult(path, values, True, metadata["case_key"])

    @staticmethod
    def prune_local(folder, expected):
        from .storage import remove_owned

        folder = Path(folder)
        keep = {path.name for path in expected}
        for path in folder.glob("*.npz"):
            if path.name not in keep:
                with file_lock(path.with_suffix(".lock")):
                    remove_owned(path, folder)
                    manifest = path.with_suffix(".json")
                    if manifest.is_file():
                        remove_owned(manifest, folder)

    def local(self, path, compute, *, save_jsa=False, reuse=True):
        path = Path(path)
        if reuse and (values := self._read_local(path)) is not None:
            return SpectralResult(path, values, True)
        if compute is None:
            raise FileNotFoundError(f"Нет проверенного полного спектрального случая: {path}")
        with file_lock(path.with_suffix(".lock")):
            if reuse and (values := self._read_local(path)) is not None:
                return SpectralResult(path, values, True)
            spectrum = compute()
            jsi = spectrum.jsi
            values = _summarize_spectrum(spectrum, jsi)
            values["IMatrix"] = jsi
            if save_jsa:
                values["fMatrix"] = spectrum.jsa
            save_arrays(path, values)
            write_manifest(path.with_suffix(".json"), {"points": len(values["omega_rad_per_fs"])},
                           kind="spdc-full-local", related=(path,))
        return SpectralResult(path, {key: value for key, value in values.items() if key not in {"IMatrix", "fMatrix"}},
                              False)

    def _read_local(self, path):
        try:
            with self.open_arrays(path) as saved:
                if {"IMatrix", "K", "omega_rad_per_fs"} <= set(saved.files):
                    return {key: saved[key] for key in saved.files if key not in {"IMatrix", "fMatrix"}}
        except (OSError, ValueError, KeyError, BadZipFile):
            return None

    @staticmethod
    def _compact_paths(results_root, modes, fits, settings, *, method, width):
        """Return portable public and local paths for an exact numerical case."""
        recipe = dict(version=CASE_VERSION, c_m_per_fs=LIGHT_SPEED_M_PER_FS,
                      fit_coordinate="omega_rad_per_fs", width_um=float(width), method=method,
                      pump_wavelength_um=float(settings["pump_wavelength_um"]),
                      length_m=float(settings["length_m"]), pulse_fwhm_fs=float(settings["pulse_fwhm_fs"]),
                      half_window_rad_per_fs=float(settings["half_window_rad_per_fs"]),
                      points=int(settings["points"]), mode_count=int(settings.get("mode_count", 0)),
                      extrapolate=bool(settings.get("extrapolate", False)))
        key = hashlib.sha256(digest_json(recipe).encode("ascii"))
        for mode, poly in zip(modes, fits, strict=True):
            for array in (mode.wavelength_um, mode.neff, poly.coef, poly.domain, poly.window):
                key.update(np.asarray([len(array)], dtype="<i8").tobytes())
                key.update(np.asarray(array, dtype="<f8").tobytes())
        case_key = key.hexdigest()
        root = Path(results_root)
        # The canonical location depends only on the computation, not report labels.
        label = (f"w{width:g}_{method}_{recipe['pulse_fwhm_fs']:g}fs_"
                 f"N{recipe['points']}_DW{recipe['half_window_rad_per_fs']:g}__{case_key[:24]}")
        path = root / "cases" / label / "case.npz"
        full = root.parent / "jsa_full" / label / "full.npz"
        signature = dict(**recipe, case_key=case_key)
        return path, full, signature

    @staticmethod
    def _read_compact(path, signature):
        metadata = path.with_name("case.json")
        if not path.is_file() or not metadata.is_file():
            return None
        try:
            stored = _checked_manifest(path, metadata)
            if stored["case_key"] != signature["case_key"]:
                return None
            with np.load(path, allow_pickle=False) as file:
                public = {key: file[key] for key in file.files}
            validate_compact(public, signature["points"])
            return public
        except (OSError, ValueError, KeyError, BadZipFile):
            return None

    @staticmethod
    def save_compact(path, signature, spectrum):
        grid = spectrum.angular_frequency_rad_per_fs
        jsa = spectrum.jsa
        jsi = spectrum.jsi
        public = _summarize_spectrum(spectrum, jsi)
        omega_sum, mass = sum_frequency_distribution(grid, jsi)
        preview = np.rint(np.linspace(0, len(grid) - 1, min(len(grid), PREVIEW_POINTS))).astype(int)
        public.update(storage_version=np.asarray(STORAGE_VERSION), omega_sum=omega_sum, sum_frequency_mass=mass,
                      preview_indices=preview, preview_omega_rad_per_fs=grid[preview],
                      jsa_preview=jsa[np.ix_(preview, preview)].astype(np.complex64),
                      plot_jsi=jsi[np.ix_(preview, preview)])
        if spectrum.signal_modes is not None:
            public.update(signal_modes=spectrum.signal_modes, idler_modes=spectrum.idler_modes)
        validate_compact(public, signature["points"])
        save_arrays(path, public)
        write_manifest(path.with_name("case.json"), signature, kind="spdc-case", related=(path,))
        return public

    @classmethod
    def resolve_compact(cls, path, local_full_path, signature, compute, *, reuse=True):
        """Serialize concurrent attempts to compute the same compact case."""
        from .maintenance import maintenance_guard

        root = path.parents[2] if path.parent.parent.name == "cases" else path.parent
        with maintenance_guard(root):
            if reuse and (values := cls._read_compact(path, signature)) is not None:
                return values, True
            with file_lock(local_full_path.with_name(".case.lock")):
                if reuse and (values := cls._read_compact(path, signature)) is not None:
                    return values, True
                return cls.save_compact(path, signature, compute()), False

    @classmethod
    def sweep_path(cls, folder, study, width, degree, pump_mode, pulse, length_m, save_jsa):
        root = results_root_for(folder)
        if root is None:
            return cls.local_path(folder, study, width, degree, pump_mode, pulse, length_m, save_jsa)
        modes, fits = study.triplet(width, degree, pump_mode)
        settings = pulse.settings(study.pump_wavelength_um, length_m)
        path, _, _ = cls._compact_paths(root, modes, fits, settings, method=f"poly{degree}", width=width)
        return path

    @classmethod
    def reported_case(cls, cache, spatial, width, label, summary, manifest, points):
        rows = summary.loc[summary.width_um.eq(width) & summary.pump_label.eq(label)]
        if len(rows) != 1:
            raise ValueError(f"Неоднозначный случай JSI: w={width:g}, {label}")
        row = rows.iloc[0]
        if int(row.N_POINTS) != points:
            raise ValueError("Сетка JSI не соответствует запрошенной")
        duration, window = float(row.t_fs), float(row.DW)
        if not np.isfinite([duration, window]).all() or min(duration, window) <= 0:
            raise ValueError("Некорректные параметры сохранённого импульса")
        if pd.notna(row.get("case_key")):
            return cls.report_path(Path(cache).parent, row), PulseConfig(duration, window, points)

        study = spatial.study
        durations = [int(duration), duration] if duration.is_integer() else [duration]
        for value in durations:
            pulse = PulseConfig(value, window, points)
            path = cls.sweep_path(cache, study, width, study.degrees[0], study.pump_map[width][label],
                                  pulse, manifest.get("length_m", .12), False)
            if path.is_file():
                return path, pulse
        raise FileNotFoundError(
            f"Нет спектрального случая для t={duration:g} фс, DW=±{window:g}, w={width:g}, {label}. "
            "Сначала выполни расчёт серии."
        )

    @staticmethod
    def sum_frequency(saved):
        if "omega_sum" in saved and "sum_frequency_mass" in saved:
            return saved["omega_sum"], saved["sum_frequency_mass"]
        return sum_frequency_distribution(saved["omega_rad_per_fs"], saved["IMatrix"])
