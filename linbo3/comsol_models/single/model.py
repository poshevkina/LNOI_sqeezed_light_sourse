"""The original 2D LNOI waveguide and its PUMP/IS extraction contract."""

from functools import partial
from pathlib import Path

import numpy as np

from ...artifacts import digest_json, file_hash, read_json, relative_path
from ...comsol_session import open_model
from ..cache import ComsolRunStore, FieldCache, ModalTask
from ..paths import material_directory
from .solver import MATERIAL_TABLES, MODEL_DIR, configure_model, solve_modal_fields


MODEL_PATH = MODEL_DIR / "god_save_me_compact.mph"
EXTRACTION_VERSION = 2


def _validate_solver_config(config):
    widths = config["widths_um"]
    if not widths or len(set(widths)) != len(widths) or not np.isfinite(widths).all() or min(widths) <= 0:
        raise ValueError("Укажи различные положительные ширины в widths_um")
    field_grid = config["field_grid"]
    if len(field_grid) != 2 or any(type(n) is not int or n < 2 for n in field_grid):
        raise ValueError("field_grid должен содержать два целых размера от 2")
    if type(config["cores"]) is not int or config["cores"] < 1:
        raise ValueError("cores должен быть положительным целым числом")
    modes = config["modes"]
    if modes is not None and (type(modes) is not int or modes < 1):
        raise ValueError("modes должен быть null или положительным целым числом")
    geometry = config["geometry"]
    if not isinstance(geometry, dict) or "w" in geometry:
        raise ValueError("Укажи геометрию в geometry, а ширины в widths_um")
    return sorted(widths)


def _solver_grids(config):
    pump = config["pump_wavelength_um"]
    bands = {}
    for band, anchor in (("PUMP", pump), ("IS", 2 * pump)):
        span = config["bands"][band]
        start, stop, count = span["start_um"], span["stop_um"], span["points"]
        if not 0 < start < stop or not np.isfinite(stop) or type(count) is not int or count < 2:
            raise ValueError(f"{band}: нужен конечный возрастающий диапазон и минимум две точки")
        if not start <= anchor <= stop:
            raise ValueError(f"{band}: диапазон не покрывает опорную точку {anchor:g} мкм")
        grid = np.linspace(start, stop, count)
        if not np.any(grid == anchor):
            if count < 3:
                raise ValueError(f"{band}: для опорной точки внутри диапазона нужны минимум три точки")
            distance = np.abs(grid[1:-1] - anchor)
            tied = np.isclose(distance, distance.min(), rtol=1e-12, atol=1e-15)
            grid[np.flatnonzero(tied)[0] + 1] = anchor
        if not np.all(np.diff(grid) > 0):
            raise ValueError(f"{band}: длины волн должны строго возрастать")
        bands[band] = grid
    return bands


class SingleWaveguide2D:
    def __init__(self, model_path=MODEL_PATH, *, results_root="results", widths_um=(), bands=None,
                 pump_wavelength_um=None, field_grid=(81, 61), geometry=None, mode_count=None, cores=2,
                 workspace=None):
        self.model_path = Path(model_path).resolve(strict=True)
        self.workspace = workspace
        self.results_root = workspace.results_root if workspace is not None else Path(results_root).resolve()
        self.field_cache = workspace.fields if workspace is not None else FieldCache(self.results_root.parent / "field_maps")
        self.run_store = workspace.comsol_runs if workspace is not None else ComsolRunStore()
        self.widths_um = tuple(widths_um)
        self.bands = {} if bands is None else bands
        self.pump_wavelength_um = pump_wavelength_um
        self.field_grid = tuple(field_grid)
        self.geometry = {} if geometry is None else geometry
        self.mode_count = mode_count
        self.cores = cores

    def open(self, *, label=""):
        return open_model(self.model_path, cores=self.cores, label=label)

    def configure(self, model, *, width_um, wavelengths_um):
        configure_model(model, self.model_path, wavelengths_um, width_um, self.geometry, self.mode_count)

    @classmethod
    def from_config(cls, path, *, workspace=None):
        path = Path(path).resolve(strict=True)
        values = read_json(path)
        return cls(path.parent / values["model"], results_root=path.parent / values["output_dir"],
                   widths_um=values["widths_um"], bands=values["bands"], geometry=values["geometry"],
                   pump_wavelength_um=values["pump_wavelength_um"], field_grid=values["field_grid"],
                   mode_count=values["modes"], cores=values["cores"], workspace=workspace)

    @classmethod
    def run_config(cls, path):
        try:
            return cls.from_config(path).modes(solve=True).run_dir
        except (KeyError, TypeError) as error:
            raise ValueError(f"Проверь поля файла настроек {path}: {error}") from error

    def _fingerprint(self):
        directory = material_directory(self.model_path, MODEL_DIR)
        return {
            "model_sha256": file_hash(self.model_path),
            "material_sha256": {name: file_hash(directory / name) for name in MATERIAL_TABLES.values()},
        }

    def _configuration(self, *, widths_um=None, bands=None, pump_wavelength_um=None, field_grid=None,
                       geometry=None, mode_count=None, cores=None):
        widths_um = self.widths_um if widths_um is None else widths_um
        bands = self.bands if bands is None else bands
        pump_wavelength_um = self.pump_wavelength_um if pump_wavelength_um is None else pump_wavelength_um
        field_grid = self.field_grid if field_grid is None else field_grid
        geometry = self.geometry if geometry is None else geometry
        mode_count = self.mode_count if mode_count is None else mode_count
        cores = self.cores if cores is None else cores
        return dict(widths_um=list(widths_um), bands=bands, pump_wavelength_um=pump_wavelength_um,
                    geometry=dict(geometry), modes=mode_count, cores=cores, field_grid=list(field_grid))

    def _recipe(self, config, source):
        widths = _validate_solver_config(config)
        grids = _solver_grids(config)
        solver = {key: config[key] for key in ("geometry", "modes", "cores", "field_grid", "pump_wavelength_um")}
        return dict(**source, **solver, version=EXTRACTION_VERSION, widths_um=widths,
                    wavelengths_um={band: grid.tolist() for band, grid in grids.items()})

    def recipe(self):
        """Describe the current settings without opening COMSOL."""
        return self._recipe(self._configuration(), self._fingerprint())

    def modes(self, *, solve=None, dry_run=False, **settings):
        if solve is None:
            solve = self.workspace is not None and self.workspace.allow_compute
        if solve and not dry_run and self.workspace is not None and not self.workspace.allow_compute:
            raise PermissionError("Workspace запрещает новый модовый расчёт COMSOL")
        config = self._configuration(**settings)
        source = self._fingerprint()
        identity = self._recipe(config, source)
        widths = identity["widths_um"]
        cores, mode_count, field_grid = (config[key] for key in ("cores", "modes", "field_grid"))
        run_id = f"w{widths[0]:g}-{widths[-1]:g}um_{len(widths)}widths__{digest_json(identity)[:16]}"
        run_dir = self.results_root / "comsol" / run_id
        manifest = dict(**identity, run_id=run_id, stage="comsol",
                        model=relative_path(run_dir, self.model_path), model_path_base="run_dir")
        tasks = []
        for width in widths:
            key = np.format_float_positional(float(width), trim="-")
            for band, wavelengths in identity["wavelengths_um"].items():
                wavelengths = np.asarray(wavelengths)
                settings = dict(
                    **source, version=EXTRACTION_VERSION, width_um=width, band=band,
                    geometry=config["geometry"], wavelengths_um=wavelengths.tolist(), modes=mode_count,
                    cores=cores, field_grid=config["field_grid"],
                )
                nx, ny = field_grid
                field_id = (f"w{width:g}_{band}_{wavelengths[0]:g}-{wavelengths[-1]:g}um_"
                            f"{len(wavelengths)}pts_{nx}x{ny}__{digest_json(settings)[:16]}")
                calculate = partial(solve_modal_fields, self.model_path, wavelengths, width_um=width,
                                    geometry_parameters=config["geometry"], modes=mode_count,
                                    cores=cores, field_grid=tuple(field_grid))
                tasks.append(ModalTask(
                    f"w_{key}", band, f"w={key} мкм | {band}", dict(width_um=width, band=band),
                    self.field_cache.root / field_id, settings, self.model_path.name,
                    calculate, status_key=key,
                ))
        return self.field_cache.run_modal(run_dir, manifest, tasks, source=source, fingerprint=self._fingerprint,
                                          run_store=self.run_store, solve=solve, dry_run=dry_run,
                                          status_summary="widths")
