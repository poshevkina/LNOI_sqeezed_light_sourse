"""Publish the tables and plots for an S-bend sweep."""

import numpy as np
import pandas as pd

from ...artifacts import read_json, relative_path, write_csv
from ...modal_projection import parity_power


MODE_COLUMNS = (
    "case_id", "id", "family", "vector_parity", "component_phase_cos", "neff_real", "neff_imag",
    "direction", "vector_symmetry", "dominant_component_symmetry", "amplitude_real", "amplitude_imag",
    "incident_power_fraction", "gui_incident_power_fraction", "odd_minus_even_phase_rad",
    "gui_odd_minus_even_phase_rad",
)
VERIFICATION_COLUMNS = (
    "check", "reference", "case_id", "max_power_difference_w", "max_aligned_amplitude_difference",
)


def report(store, name, jobs):
    with store.publish(name) as output:
        summary, modal, verification = [], [], []
        results = {}
        for job in jobs:
            result, desktop = job.result(), job.desktop_path()
            ready = result is not None
            case = job.parameters
            try:
                mph_link = relative_path(output, desktop) if desktop else ""
            except ValueError:
                mph_link = desktop.as_posix()
            row = dict(**case, status="solved" if ready else ("prepared" if desktop else "missing"),
                       case_id=job.folder.name, mph=mph_link,
                       npz=relative_path(output, job.output_path) if ready else "")
            try:
                row["error"] = read_json(job.folder / "error.json")["error"]
            except FileNotFoundError:
                row["error"] = ""
            summary.append(row)
            if ready or desktop == job.export_path:
                modes = result.modes if ready else read_json(job.export_path.with_suffix(".json"))["modes"]
                row.update(isolated_mode=modes["isolated"]["id"],
                           capture_fraction=modes["capture_fraction"],
                           intended_launch_fraction=modes["localization_fraction"])
            if not ready:
                continue
            metadata = modes
            with result.open_arrays() as data:
                amps, gui = data["amplitudes"], data["gui_amplitudes"]
                expected, measured = data["expected_input"], data["input_amplitudes"][0]
                phase_factor = np.exp(1j * np.angle(np.vdot(expected, measured)))
                error = np.linalg.norm(measured - expected * phase_factor)
                left = float(data["input_left_fraction"])
                launch_fraction = left if case["side"] == "left" else 1 - left
                gui_phase = np.angle(gui[0, 1::2] * gui[0, ::2].conj())
                phase = data["phase_rad"]
                x, y = data["x_um"], data["y_um"]
                area = (x[1] - x[0]) * (y[1] - y[0]) * 1e-12
                even_power, odd_power = parity_power(data["electric"][1], data["magnetic"][1], area)
                same_family = [mode["family"] == case["family"] for mode in metadata["outgoing"][::2]]
                relative_phase_error = np.angle(np.exp(1j * (gui_phase - phase)))[same_family][0]
                row.update(measured_launch_fraction=launch_fraction, input_amplitude_error=error,
                           input_flux_w=float(data["input_flux_w"]),
                           z_sample_um=float(data["z_um"][1]),
                           output_flux_w=float(data["total_flux_w"]), residual_flux_w=float(data["residual_flux_w"]),
                           output_even_flux_w=even_power, output_odd_flux_w=odd_power,
                           elapsed_s=float(data["elapsed_s"]), elements=int(data["elements"]),
                           gui_max_power_difference_w=float(np.max(abs(abs(amps)**2 - abs(gui)**2))),
                           gui_relative_phase_difference_rad=float(relative_phase_error))
            results[job.folder.name] = amps
            for index, mode in enumerate(metadata["outgoing"]):
                for direction, items, gui_items in zip(("forward", "backward"), amps, gui, strict=True):
                    amplitude, comsol = items[index], gui_items[index]
                    modal.append(dict(
                        case_id=job.folder.name, **mode, direction=direction,
                        vector_symmetry="symmetric" if mode["vector_parity"] > 0 else "antisymmetric",
                        dominant_component_symmetry="symmetric" if mode["component_phase_cos"] > 0 else "antisymmetric",
                        amplitude_real=amplitude.real, amplitude_imag=amplitude.imag,
                        incident_power_fraction=abs(amplitude)**2, gui_incident_power_fraction=abs(comsol)**2,
                        odd_minus_even_phase_rad=phase[index // 2] if direction == "forward" else np.nan,
                        gui_odd_minus_even_phase_rad=gui_phase[index // 2] if direction == "forward" else np.nan,
                    ))
        for row in summary:
            for suffix in ("mirror", "refined"):
                if not row["name"].endswith("-" + suffix) or row["case_id"] not in results:
                    continue
                baseline = next((item for item in summary if item["name"] == row["name"].removesuffix("-" + suffix)
                                 and item["family"] == row["family"] and item["side"] == "left"
                                 and item["mode_id"] == row["mode_id"] and item["case_id"] in results), None)
                if baseline is not None:
                    first, second = results[baseline["case_id"]][0], results[row["case_id"]][0]
                    parity = np.tile([1., -1.], len(second) // 2) if suffix == "mirror" else 1.
                    phase = np.angle(np.vdot(first * parity, second))
                    verification.append(dict(
                        check=suffix, reference=baseline["case_id"], case_id=row["case_id"],
                        max_power_difference_w=float(np.max(abs(abs(first)**2 - abs(second)**2))),
                        max_aligned_amplitude_difference=float(np.max(abs(second - first * parity * np.exp(1j * phase)))),
                    ))
        write_csv(output / "summary.csv", pd.DataFrame(summary))
        write_csv(output / "modes.csv", pd.DataFrame(modal, columns=MODE_COLUMNS))
        write_csv(output / "verification.csv", pd.DataFrame(verification, columns=VERIFICATION_COLUMNS))
        if any(job.parameters.get("spatial") for job in jobs):
            from .radius_plots import write_radius_report

            write_radius_report(output, jobs)
