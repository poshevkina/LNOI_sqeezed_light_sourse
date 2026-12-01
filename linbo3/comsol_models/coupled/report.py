"""Read 2D field exports and publish mode-pair and mesh-verification reports."""

from pathlib import Path

import numpy as np
import pandas as pd

from ...artifacts import read_json, relative_path, write_csv, write_manifest
from ...mode_classification import read_cross_section
from ...storage import ReportStore
from .analysis import (
    IMAG_LIMIT, OVERLAP_LIMIT, PARITY_LIMIT, POLARIZATION_LIMIT, RIDGE_LIMIT,
    describe_candidates, load_mode_field, overlap, select_pair, subspace_overlap,
)
from .plots import plot_coupling, plot_modes, plot_signed_quartet, plot_index_branches, plot_tm_checks


def _references(runs, gap):
    refs = []
    for shift, run in runs.items():
        reference = run.run_dir / f"g_{gap:g}" / "MODES_field.json"
        if reference.is_file():
            refs.append((shift, reference))
    return refs


def _candidate_row(item, duplicate, output):
    return dict(gap_um=item.gap, shift=item.shift, outer_solnum=item.outer, solnum=item.solution,
                neff_real=item.neff.real, neff_imag=item.neff.imag, family=item.polarization,
                Ex_fraction=item.fractions[0], Ey_fraction=item.fractions[1], Ez_fraction=item.fractions[2],
                ridge_fraction=item.ridge_fraction, ridge_balance=item.ridge_balance,
                vector_parity=item.parity, dominant_component_phase_cos=item.component_phase,
                eligible=item.eligible, duplicate_of=duplicate,
                field_reference=relative_path(output, item.reference))


def _splitting(pair):
    return abs(pair[0].neff.real - pair[1].neff.real)


def _compare(checked, geometry, base_pairs, *, families, width):
    rows = []
    for name, gap, runs in checked:
        modes, _ = describe_candidates(_references(runs, gap), gap, geometry, width)
        for family in families:
            old = base_pairs.get((gap, family))
            new, status = select_pair(modes, family)
            comparable = old is not None and new is not None
            match = (subspace_overlap([mode.local for mode in old], [mode.local for mode in new])
                     if comparable else np.nan)
            ready = comparable and match >= OVERLAP_LIMIT and status == "paired"
            rows.append(dict(check=name, gap_um=gap, family=family,
                             status="matched" if ready else "unverified",
                             subspace_overlap=match, baseline_delta_neff=_splitting(old) if old else np.nan,
                             baseline_signed_delta_neff=(old[0].neff.real-old[1].neff.real) if old else np.nan,
                             checked_signed_delta_neff=(new[0].neff.real-new[1].neff.real) if new and status=="paired" else np.nan,
                             checked_delta_neff=_splitting(new) if new else np.nan,
                             change=abs(_splitting(new)-_splitting(old)) if ready else np.nan))
    return rows


def open_mode(report, *, gap_um, shift, outer_solnum, solnum):
    """Open one saved mode without starting COMSOL or loading other gaps."""
    report = Path(report)
    table = pd.read_csv(report / "candidates.csv")
    selected = table[(table.gap_um == gap_um) & (table["shift"] == shift)
                     & (table.outer_solnum == outer_solnum) & (table.solnum == solnum)]
    if len(selected) != 1:
        raise ValueError("Не найдено единственное поле для указанных зазора, сдвига и ID")
    return load_mode_field(report / selected.iloc[0].field_reference,
                           outer_solnum=outer_solnum, solnum=solnum)


def build_report(model, runs, pilot, checks, gaps, *, settings, legacy, name="coupled-modes"):
    width = settings["width_um"]
    wavelength = settings["wavelength_um"]
    shifts = settings["shifts"]
    families = ("quasi-TE", "quasi-TM")
    geometry = read_cross_section(model.model_path.parent, {"model": str(model.model_path)})
    reports = model.workspace.reports if model.workspace is not None else ReportStore(model.results_root)
    target = reports.path(name)
    rows, pairs, coverage, control = [], [], [], []
    previous, anchors = {}, {}
    quartet = {}
    with reports.publish(name) as output:
        for gap in gaps:
            available = dict(_references(runs, gap))
            if gap == .8:
                available = dict(_references(pilot, gap)) | available
            refs = [(shift, available[shift]) for shift in shifts if shift in available]
            coverage.append(dict(gap_um=gap, shifts_available=len(refs),
                                 missing_shifts=" ".join(str(shift) for shift in shifts if shift not in available)))
            unique, candidates = describe_candidates(refs, gap, geometry, width)
            rows.extend(_candidate_row(item, duplicate, output) for item, duplicate in candidates)
            has_missing_pair = False
            for family in families:
                pair, status = select_pair(unique, family)
                track = np.nan
                prior = previous.pop(family, None)
                ids = ("", "")
                delta = signed_delta = np.nan
                even_neff = odd_neff = np.nan
                if pair is not None:
                    delta = _splitting(pair)
                    if status == "paired":
                        signed_delta = pair[0].neff.real - pair[1].neff.real
                        even_neff, odd_neff = pair[0].neff.real, pair[1].neff.real
                        if gap == .8:
                            quartet[family] = pair
                    ids = tuple(item.key for item in pair)
                    if prior is not None:
                        track = subspace_overlap([mode.local for mode in prior], [mode.local for mode in pair])
                        if track < OVERLAP_LIMIT and status == "paired":
                            status = "branch_break"
                    previous[family] = pair
                    if gap in {point for _, point, _ in checks} and status == "paired":
                        anchors[gap, family] = pair
                    plot_modes(output / f"g_{gap:g}_{family}.png", pair, geometry, width)
                else:
                    has_missing_pair = True
                    if not refs:
                        status = "missing"
                pairs.append(dict(gap_um=gap, family=family, status=status, first_id=ids[0], second_id=ids[1],
                                  neighbor_overlap=track, delta_neff=delta, even_minus_odd_neff=signed_delta,
                                  even_neff_real=even_neff, odd_neff_real=odd_neff))
            if has_missing_pair:
                localized = [mode for mode in unique if abs(mode.neff.imag) <= IMAG_LIMIT
                             and mode.ridge_fraction >= RIDGE_LIMIT]
                if localized:
                    plot_modes(output / f"g_{gap:g}_candidates.png", localized, geometry, width, diagnostic=True)
            if gap == .8:
                old, _ = describe_candidates(_references(legacy, .8), .8, geometry, width)
                for item in old:
                    nearest = min(unique, key=lambda mode: abs(mode.neff - item.neff), default=None)
                    control.append(dict(old_id=item.key, old_neff_real=item.neff.real, old_neff_imag=item.neff.imag,
                                        new_id=nearest.key if nearest else "",
                                        delta_neff=abs(item.neff-nearest.neff) if nearest else np.nan))
        verification = _compare(checks, geometry, anchors, families=families, width=width)
        for row in pairs:
            mesh_checks = [item for item in verification if item["family"] == row["family"]
                           and item["check"] == "finer_mesh" and item["status"] == "matched"]
            point_checks = [item for item in mesh_checks if item["gap_um"] == row["gap_um"]]
            errors = [item["change"] for item in point_checks or mesh_checks]
            bound = max([1e-10, *errors]) if errors else np.nan
            row["mesh_delta_neff_change"] = bound
            row["mesh_check_at_gap"] = bool(point_checks)
            row["L_pi_um"] = np.nan
            row["P_cross_200um"] = np.nan
            row["P_cross_max_to_200um"] = np.nan
            if row["status"] == "paired":
                if not np.isfinite(bound):
                    row["status"] = "awaiting_mesh_check"
                elif row["delta_neff"] <= 2 * bound:
                    row["status"] = "unresolved_splitting"
                else:
                    row["L_pi_um"] = wavelength / (2 * row["delta_neff"])
                    angle = np.pi * row["delta_neff"] * 200 / wavelength
                    row["P_cross_200um"] = np.sin(angle)**2
                    row["P_cross_max_to_200um"] = 1. if row["L_pi_um"] <= 200 else row["P_cross_200um"]
        candidate_columns = ["gap_um", "shift", "outer_solnum", "solnum", "neff_real", "neff_imag",
                             "family", "Ex_fraction", "Ey_fraction", "Ez_fraction", "ridge_fraction",
                             "ridge_balance", "vector_parity", "dominant_component_phase_cos",
                             "eligible", "duplicate_of", "field_reference"]
        for name, data, columns in (("candidates", rows, candidate_columns), ("pairs", pairs, None),
                                    ("coverage", coverage, None), ("verification", verification, None),
                                    ("legacy_check", control, ["old_id","old_neff_real","old_neff_imag","new_id","delta_neff"])):
            write_csv(output / f"{name}.csv", pd.DataFrame(data, columns=columns))
        write_manifest(output / "config.json", dict(
            **settings, gaps_um=list(gaps), model=relative_path(output, model.model_path),
            polarization_limit=POLARIZATION_LIMIT, imag_limit=IMAG_LIMIT, ridge_limit=RIDGE_LIMIT,
            parity_limit=PARITY_LIMIT, overlap_limit=OVERLAP_LIMIT,
            input_runs={str(shift): relative_path(output, run.run_dir) for shift, run in runs.items()},
        ))
        if any(np.isfinite(row["delta_neff"]) for row in pairs):
            plot_coupling(output, pairs, wavelength)
            plot_index_branches(output, pairs, wavelength)
            plot_tm_checks(output, pairs, verification)
            plot_signed_quartet(output / "g_0.8_signed_components.png", quartet, geometry, width)
    print(f"REPORT_DIR={target}", flush=True)
    return sum(row["shifts_available"] != len(shifts) for row in coverage)
