"""Run polynomial SPDC comparisons and preserve their computed spectra."""

from dataclasses import dataclass
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from .artifacts import relative_path, results_root_for
from .case_cache import SpectrumCache
from .storage import remove_owned
from .polynomial import DispersionStudy, width_label
from .spdc import PulseConfig, SpdcSolver, calculate_spectrum, frequency_grid, omega_to_um, validate_wavelength_range


@dataclass(frozen=True)
class SweepResult:
    pulse: PulseConfig
    cases: dict
    summary: pd.DataFrame


def run_sweep(
    study: DispersionStudy,
    pulse: PulseConfig,
    output_dir: Path,
    *,
    length_m: float = 0.12,
    save_jsa: bool = False,
    reuse_cache: bool = True,
    progress: bool = True,
    cache_root: Path | None = None,
    workspace=None,
) -> SweepResult:
    grid = frequency_grid(study.pump_wavelength_um, pulse.dw_half, pulse.n_points)
    endpoints = grid[[0, -1]]
    for width, bands in study.raw.items():
        for band, modes, omega in (
            ("PUMP", study.pump_map[width].values(), 2 * endpoints),
            ("IS", {study.signal_mode, study.idler_mode}, endpoints),
        ):
            for mode in modes:
                validate_wavelength_range(bands[band][mode], omega_to_um(omega),
                                          f"{width_label(width)}, {band}[{mode}]")

    output_dir = Path(output_dir)
    cache = output_dir / "cache"
    output_dir.mkdir(parents=True, exist_ok=True)
    results_root = Path(cache_root) if cache_root is not None else results_root_for(output_dir)
    store = workspace.spectra if workspace is not None else SpectrumCache(results_root)
    solver = SpdcSolver(store, allow_compute=workspace is None or workspace.allow_compute,
                        calculator=calculate_spectrum)
    study.fit_errors.to_csv(output_dir / "fit_errors.csv", index=False, encoding="utf-8-sig")
    study.mode_matching.to_csv(output_dir / "mode_matching.csv", index=False, encoding="utf-8-sig")
    cases = {}
    rows = []
    expected = []
    for width, pump_modes in study.pump_map.items():
        cases[width] = {}
        for degree in study.degrees:
            cases[width][degree] = {}
            for label, block in pump_modes.items():
                local_path = None
                if store.results_root is None:
                    local_path = store.local_path(cache, study, width, degree, block, pulse, length_m, save_jsa)
                    expected.append(local_path)
                modes, fits = study.triplet(width, degree, block)
                spectrum = solver.solve(modes, fits, pulse, pump_wavelength_um=study.pump_wavelength_um,
                                        length_m=length_m, method=f"poly{degree}", width=width,
                                        local_path=local_path, save_jsa=save_jsa, reuse=reuse_cache)
                path, case_key, cached = spectrum.path, spectrum.case_key, spectrum.reused
                result = spectrum.values
                result["cache_path"] = path
                result["pump_mode"] = block
                cases[width][degree][label] = result
                rows.append(dict(
                    t_fs=pulse.t_fs, width_um=width, degree=degree, pump_label=label, pump_mode=block,
                    signal_mode=study.signal_mode, idler_mode=study.idler_mode, N_POINTS=pulse.n_points,
                    DW=pulse.dw_half, case_key=case_key, npz=relative_path(output_dir, path), **{k: float(result[k]) for k in (
                        "K", "Lambda_um", "Lambda_signed_um", "delta_k0_per_m", "border_fraction"
                    )},
                ))
                if progress:
                    note = " [кэш]" if cached else ""
                    print(f"{width_label(width)} | d={degree} | PUMP {label} | K={result['K']:.5f}{note}",
                          flush=True)
    if store.results_root is None:
        store.prune_local(cache, expected)
    # The sweep now represents one current pulse/window/grid configuration.
    for path in output_dir.glob('summary_t_*.csv'):remove_owned(path,output_dir)
    if (output_dir/'figures').exists():remove_owned(output_dir/'figures',output_dir)
    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / f"summary_{pulse.tag}.csv", index=False, encoding="utf-8-sig")
    if summary["border_fraction"].max() > 0.01:
        warnings.warn("Более 1% дискретной JSI находится на границе хотя бы одной сетки", stacklevel=2)
    return SweepResult(pulse, cases, summary)


def check_convergence(
    study: DispersionStudy,
    pulse: PulseConfig,
    *,
    width: float | None,
    degree: int,
    pump_label: str,
    point_counts: tuple[int, ...],
    length_m: float = 0.12,
) -> pd.DataFrame:
    """Compare K at fixed frequency half-window for a single polynomial case."""
    block = study.pump_map[width][pump_label]
    rows = []
    for points in point_counts:
        config = PulseConfig(pulse.t_fs, pulse.dw_half, points)
        result = _compute_case(study, width, degree, block, config, length_m, save_jsa=False)
        rows.append(dict(N_POINTS=points, DW=pulse.dw_half, K=result["K"],
                         border_fraction=result["border_fraction"]))
    return pd.DataFrame(rows)
