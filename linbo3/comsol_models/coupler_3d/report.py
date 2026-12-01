"""Plots and publication for the straight coupler's Numeric BMA runs."""

from shutil import copytree, ignore_patterns

import pandas as pd

from ...artifacts import relative_path, write_csv, write_manifest
from .analysis import case_metrics, cross_power_prediction, power_profile
from .model import GAP, SOURCE, shifts_for_ports
from ..coupled.plots import plot_straight_case, plot_straight_volume


def report_row(target, model, pair, location, source, status):
    shifts = shifts_for_ports(pair)
    return dict(family=model.family, gap_um=model.gap_um, status=status,
                model=relative_path(target, location.prepared), npz=relative_path(target, location.fields),
                source_2d=relative_path(target, source),
                **{f"port_{i}_search_neff": value for i, value in enumerate(shifts, 1)})


def report_result(target, model, pair, result, row):
    arrays = result.arrays()
    row.update(case_metrics(arrays))
    row["input_localized_left"] = row["left_in"] >= .95
    split = pair.symmetric.neff - pair.antisymmetric.neff
    row["prediction_cross_200um"] = float(cross_power_prediction(200, split, model.wavelength_um))
    power = power_profile(arrays, split_neff=split, wavelength_um=model.wavelength_um)
    target.mkdir(parents=True, exist_ok=True)
    stem = f"g_{model.gap_um:g}_{model.family}"
    write_csv(target / f"{stem}_power.csv", pd.DataFrame(power))
    plot_straight_case(target, model, arrays, power, input_left=row["input_localized_left"])
    plot_straight_volume(target / f"{model.family}_diagnostics.png", model, arrays)


def publish_report(store, rows, solved, families, source):
    name = "coupler-3d"
    target = store.path(name)
    with store.publish(name) as output:
        if target.is_dir():
            copytree(target, output, dirs_exist_ok=True, ignore=ignore_patterns(".report.lock"))
        for model, pair, result, row in solved:
            report_result(output, model, pair, result, row)
        summary = output / "summary.csv"
        table = pd.DataFrame(rows).assign(workflow="numeric-bma")
        if summary.is_file():
            previous = pd.read_csv(summary)
            if "workflow" in previous:
                table = pd.concat([previous[~previous.family.isin(families)], table], ignore_index=True)
        write_csv(summary, table)
        write_manifest(output / "config.json", dict(workflow="numeric-bma", gap_um=GAP,
                       families=list(table.family), source_2d=relative_path(output, source),
                       source=relative_path(output, SOURCE)), related=(SOURCE, summary))
