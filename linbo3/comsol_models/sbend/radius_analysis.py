"""Derive spatial balances and radius-study observables from the solved fields."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ...artifacts import file_hash, read_json
from ...modal_projection import OutputModes
from .spatial import WALL_NAMES


REGIONS = ("input", "arc1", "arc2", "output")
MATCH_PARAMETERS = ("g_in", "g_out", "R1", "R2", "L_in", "L_out", "mesh_scale", "family", "side",
                    "mode_id", "input_pair_ids")


@dataclass(frozen=True)
class RadiusResult:
    case: dict
    data: dict
    outlet: OutputModes

    @classmethod
    def load(cls, job):
        result = job.result()
        if result is None:
            raise FileNotFoundError(f"Нет проверенного пространственного результата: {job.output_path}")
        data = result.arrays()
        return cls(result.settings, data, OutputModes.from_arrays(data, result.modes["outgoing"]))

    @property
    def name(self):
        return f"{self.case['name']} · {self.case['family']}"

    @property
    def z(self):
        return self.data["map_z_um"]

    @property
    def landmarks(self):
        return self.data["arc_limits_um"]

    @property
    def bend_coordinate(self):
        first, _, last = self.landmarks
        return (self.z - first) / (last - first)

    @property
    def at_output(self):
        return int(np.argmin(abs(self.z - self.outlet.z_um)))

    @property
    def reference(self):
        return int(np.argmin(abs(self.z - self.landmarks[0] / 3)))

    @property
    def outward(self):
        wall = self.data["wall_cumulative_w"]
        return wall - wall[:, self.reference, None]

    @property
    def closure(self):
        axial = self.data["window_power_w"]
        return axial[self.reference] - axial - self.outward.sum(axis=0)

    def ridge_powers(self):
        """Signed axial powers in moving windows for the left and right ridges."""
        x, y = (self.data[key] for key in ("map_x_um", "map_y_um"))
        dx, dy = x[1] - x[0], y[1] - y[0]
        def fraction(axis, step, low, high):
            return np.clip(np.minimum(axis + step / 2, high) - np.maximum(axis - step / 2, low),
                           0, step) / step

        centers = self.data["ridge_center_um"][:, None]
        left = fraction(x, dx, -centers - .65, -centers + .65)
        right = fraction(x, dx, centers - .65, centers + .65)
        overlap = fraction(x, dx, centers - .65, -centers + .65)
        x_window = np.stack((left - overlap / 2, right - overlap / 2), axis=1)
        y_window = fraction(y, dy, -.45, 1.2)
        area = dx * dy * 1e-12
        return np.einsum("zyx,zpx,y->pz", self.data["map_s_w_m2"][2], x_window, y_window,
                         dtype=float) * area

    def near_ridges(self):
        return self.ridge_powers().sum(axis=0)

    def metrics(self):
        data, case = self.data, self.case
        index = self.at_output
        forward, backward = abs(self.outlet.amplitudes)**2
        pair = self.outlet.coefficients(case["family"])
        wall = self.outward[:, index]
        main_family = [mode["family"] == case["family"] for mode in self.outlet.modes]
        return dict(
            geometry=case["name"], family=case["family"], side=case["side"], r1_um=case["R1"], r2_um=case["R2"],
            g_in_um=case["g_in"], g_out_um=case["g_out"], ln_hmax_um=case.get("ln_hmax_um", .22),
            elements=int(data["elements"]), dof=int(data["dof"]), z_sample_um=self.outlet.z_um,
            outlet_flux_w=float(data["total_flux_w"]), outlet_residual_w=float(data["residual_flux_w"]),
            guided_forward_w=forward.sum(), guided_backward_w=backward.sum(),
            same_family_forward_w=forward[main_family].sum(),
            cross_family_forward_w=forward[np.logical_not(main_family)].sum(),
            entrance_backward_in_basis_w=np.sum(abs(data["input_amplitudes"][1])**2),
            even_forward_w=abs(pair[0])**2, odd_forward_w=abs(pair[1])**2,
            phase_odd_minus_even_rad=np.angle(pair[1] * pair[0].conj()),
            window_reference_z_um=self.z[self.reference], window_reference_w=data["window_power_w"][self.reference],
            window_outlet_w=data["window_power_w"][index], window_wall_escape_w=wall.sum(),
            window_closure_w=self.closure[index], window_max_abs_closure_w=np.max(abs(self.closure[self.reference:])),
            pre_pml_z_um=self.z[-1], pre_pml_approach_w=data["window_power_w"][-1],
            pre_pml_side_escape_w=self.outward[:, -1].sum(), pre_pml_closure_w=self.closure[-1],
            near_ridge_outlet_w=self.near_ridges()[index],
            **{f"wall_{name}_w": value for name, value in zip(WALL_NAMES, wall, strict=True)},
        )

    def longitudinal(self):
        data = self.data
        whole = data["window_power_w"]
        left, right = self.ridge_powers()
        near = left + right
        return pd.DataFrame(dict(z_um=self.z, bend_coordinate=self.bend_coordinate,
                                 near_ridges_w=near, outside_moving_boxes_w=whole - near,
                                 near_left_ridge_w=left, near_right_ridge_w=right,
                                 window_power_w=whole, closure_w=self.closure,
                                 outward_cumulative_w=self.outward.sum(axis=0),
                                 **{f"wall_{name}_w_per_um": value for name, value in
                                    zip(WALL_NAMES, data["wall_w_per_um"], strict=True)}))

    def phasors(self):
        rows = []
        outlet = self.outlet
        referenced = outlet.referenced_to_incident().amplitudes
        for direction, raw, adjusted in zip(("forward", "backward"), outlet.amplitudes,
                                             referenced, strict=True):
            for index, (mode, amplitude, incident) in enumerate(zip(outlet.modes, raw, adjusted, strict=True)):
                rows.append(dict(geometry=self.case["name"], input_family=self.case["family"],
                                 side=self.case["side"], output_family=mode["family"], direction=direction,
                                 parity="even" if mode["vector_parity"] > 0 else "odd", mode_id=mode["id"],
                                 z_sample_um=outlet.z_um, beta_rad_m=outlet.beta_rad_m[index],
                                 amplitude_real=amplitude.real, amplitude_imag=amplitude.imag,
                                 incident_referenced_real=incident.real, incident_referenced_imag=incident.imag,
                                 removed_launch_phase_rad=outlet.incident_phase_rad,
                                 power_w=abs(amplitude)**2))
        return pd.DataFrame(rows)

    def segments(self):
        edges = np.r_[self.z[self.reference], self.landmarks, self.outlet.z_um]
        cumulative = self.outward
        wall = np.array([np.interp(edges, self.z, series) for series in cumulative])
        net = np.interp(edges, self.z, self.data["window_power_w"])
        near = np.interp(edges, self.z, self.near_ridges())
        return pd.DataFrame(dict(geometry=self.case["name"], family=self.case["family"], region=REGIONS,
                                 z_start_um=edges[:-1], z_end_um=edges[1:],
                                 axial_change_w=np.diff(net), near_ridge_change_w=np.diff(near),
                                 outward_w=np.diff(wall).sum(axis=0),
                                 **{f"wall_{name}_w": values for name, values in
                                    zip(WALL_NAMES, np.diff(wall), strict=True)}))


def local_mesh_comparison(jobs):
    """Compare only solved cases sharing the exact source, modal data and setup."""
    rows = []
    archive = {}
    for job in jobs:
        if not job.parameters.get("spatial") or not job.ready():
            continue
        if job.folder.parent not in archive:
            entries = []
            for path in job.folder.parent.glob("*/settings.json"):
                try:
                    entries.append((path.parent, read_json(path)))
                except (OSError, ValueError):
                    continue
            archive[job.folder.parent] = entries
        settings = read_json(job.completed_path)
        fine = job.parameters
        fine_hmax = fine.get("ln_hmax_um", .22 * fine["mesh_scale"])
        candidates = []
        for folder, other in archive[job.folder.parent]:
            try:
                recipe = other["recipe"]
                coarse = recipe["parameters"]
                mesh = coarse.get("ln_hmax_um", .22 * coarse["mesh_scale"])
                if (mesh > fine_hmax
                        and recipe["source_sha256"] == job.recipe["source_sha256"]
                        and other["section_sha256"] == settings["section_sha256"]
                        and all(coarse[key] == fine[key] for key in MATCH_PARAMETERS)):
                    path = folder / "sections.npz"
                    if file_hash(path) == other["sha256"]:
                        candidates.append((mesh, folder.name, path))
            except (KeyError, OSError, ValueError):
                continue
        if not candidates:
            continue
        coarse_hmax, label, path = min(candidates)
        with np.load(path, allow_pickle=False) as old, np.load(job.output_path, allow_pickle=False) as new:
            before, after = old["amplitudes"][0], new["amplitudes"][0]
            index = 0 if fine["family"] == "quasi-TE" else 1
            phase = np.angle(np.exp(1j * (new["phase_rad"][index] - old["phase_rad"][index])))
            rows.append(dict(geometry=fine["name"], family=fine["family"],
                             coarse_case_id=label, fine_case_id=job.folder.name,
                             coarse_ln_hmax_um=coarse_hmax, fine_ln_hmax_um=fine_hmax,
                             coarse_elements=int(old["elements"]), fine_elements=int(new["elements"]),
                             max_mode_power_change_w=float(np.max(abs(abs(after)**2 - abs(before)**2))),
                             guided_forward_change_w=float(np.sum(abs(after)**2 - abs(before)**2)),
                             relative_phase_change_rad=float(phase)))
    return pd.DataFrame(rows)
