"""Prepare and solve one full-wave S-bend per Python case."""

import argparse
import math
from pathlib import Path
import re
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from linbo3.artifacts import (
    digest_json, file_hash, file_lock, read_json, relative_path, save_arrays, write_csv, write_json,
)
from linbo3.comsol_models.sbend.fields import parity_power
from linbo3.comsol_models.sbend.model import execute, profiles
from linbo3.comsol_models.sbend.sections import FAMILIES, ROOT, SOURCE, Section, check_materials
from linbo3.comsol_models.sbend.spatial import SPATIAL_VERSION
from linbo3.study_output import publish_study


CONFIG = ROOT / "run_config_sbend.json"
DESKTOP_DIR = SOURCE.parent / "desktop"
DESKTOP_MODELS = {
    "r25-quasi-te-left-7410aaa232f4f0e0": "r25-quasi-te-left.mph",
    "r25-quasi-tm-left-295a2fad7c5941c0": "r25-quasi-tm-left.mph",
}
GEOMETRY = ("g_in", "g_out", "R1", "R2", "L_in", "L_out")
VERSION = 3
MODE_COLUMNS = (
    "case_id", "id", "family", "vector_parity", "component_phase_cos", "neff_real", "neff_imag",
    "direction", "vector_symmetry", "dominant_component_symmetry", "amplitude_real", "amplitude_imag",
    "incident_power_fraction", "gui_incident_power_fraction", "odd_minus_even_phase_rad",
    "gui_odd_minus_even_phase_rad",
)
VERIFICATION_COLUMNS = (
    "check", "reference", "case_id", "max_power_difference_w", "max_aligned_amplitude_difference",
)


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _mode_id(value):
    return type(value) is int and value > 0


def cases(config, verify=False):
    geometries, inputs = config["geometries"], config["inputs"]
    if not geometries or not inputs:
        raise ValueError("Нужен хотя бы один вариант геометрии и одна входная мода")
    names = set()
    for geometry in geometries:
        name = geometry["name"]
        if (not isinstance(name, str) or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name)
                or name in names or name.endswith(("-mirror", "-refined"))):
            raise ValueError(f"Недопустимое или повторное имя геометрии: {name}")
        names.add(name)
        if not all(_positive(geometry.get(key)) for key in GEOMETRY) or geometry["g_in"] <= geometry["g_out"]:
            raise ValueError(f"{name}: укажите положительные размеры в мкм и g_in > g_out")
        scale = geometry.get("mesh_scale", 1.)
        if not _positive(scale):
            raise ValueError(f"{name}: mesh_scale должна быть положительной")
        options = {}
        if "ln_hmax_um" in geometry:
            if not _positive(geometry["ln_hmax_um"]):
                raise ValueError(f"{name}: ln_hmax_um должен быть положительным")
            options["ln_hmax_um"] = float(geometry["ln_hmax_um"])
        if geometry.get("out_of_core"):
            options["out_of_core"] = True
        if config.get("spatial"):
            options["spatial"] = SPATIAL_VERSION
        for launch in inputs:
            mode, family = launch.get("mode_id"), launch["family"]
            side, pair_ids = launch.get("side", "left"), launch.get("input_pair_ids")
            if family not in FAMILIES or side not in ("left", "right"):
                raise ValueError("Укажите quasi-TE или quasi-TM и сторону left или right")
            if mode is not None and not _mode_id(mode):
                raise ValueError("mode_id должен быть положительным целым номером решения одиночной моды")
            if pair_ids is not None and (not isinstance(pair_ids, list) or len(pair_ids) != 2
                                         or not all(map(_mode_id, pair_ids)) or pair_ids[0] == pair_ids[1]):
                raise ValueError("input_pair_ids должен содержать два различных номера широкого сечения")
            yield dict(name=name, **{key: float(geometry[key]) for key in GEOMETRY}, mesh_scale=float(scale),
                       family=family, side=side, mode_id=mode, input_pair_ids=pair_ids, **options)
    if verify:
        baseline = next((case for case in cases(config) if case["family"] == "quasi-TE"
                         and case["side"] == "left"), None)
        if baseline is None:
            raise ValueError("--verify требует левого входа quasi-TE")
        yield dict(baseline, name=baseline["name"] + "-mirror", side="right")
        refined = dict(baseline, name=baseline["name"] + "-refined", mesh_scale=baseline["mesh_scale"] * .8)
        if "ln_hmax_um" in refined:
            refined["ln_hmax_um"] *= .8
        yield refined


class Case:
    def __init__(self, case_root, section_root, source, source_hash, config, parameters):
        self.source = source
        self.parameters = parameters
        self.cross_width = 8. + parameters["g_in"]
        count, shift = config.get("mode_count", 8), config.get("neff_shift", 2.15)
        if type(count) is not int or count < 4 or not _positive(shift):
            raise ValueError("Нужно искать не менее четырёх 2D мод с положительным сдвигом n_eff")
        self.sections = [
            Section(section_root, gap, self.cross_width, isolated, count, shift)
            for gap, isolated in ((parameters["g_in"], True), (parameters["g_in"], False),
                                  (parameters["g_out"], False))
        ]
        self.recipe = dict(version=VERSION, source_sha256=source_hash, parameters=parameters,
                           sections=[item.settings for item in self.sections])
        folder = "-".join((parameters["name"], parameters["family"].lower(), parameters["side"]))
        self.folder = case_root / f"{folder}-{digest_json(self.recipe)[:16]}"
        self.output_path = self.folder / "sections.npz"
        self.completed_path = self.folder / "settings.json"
        self.export_path = DESKTOP_DIR / "local" / f"{self.folder.name}.mph"

    def _match(self, manifest, data):
        try:
            stored = read_json(manifest)
            return (stored["recipe"] == self.recipe
                    and all(stored["section_sha256"])
                    and stored["section_sha256"] == [section.checksum() for section in self.sections]
                    and stored["sha256"] == file_hash(data))
        except (KeyError, OSError, ValueError):
            return False

    def ready(self):
        return self._match(self.completed_path, self.output_path)

    def desktop_path(self):
        published = DESKTOP_MODELS.get(self.folder.name)
        if published and (DESKTOP_DIR / published).is_file():
            return DESKTOP_DIR / published
        if self._match(self.export_path.with_suffix(".json"), self.export_path):
            return self.export_path

    def run(self, *, solve, cores):
        lock = self.folder / ".case.lock" if solve else self.export_path.with_suffix(".lock")
        with file_lock(lock):
            if solve and self.ready():
                return None
            if not solve and (exported := self.desktop_path()) is not None:
                return exported
            self.folder.mkdir(parents=True, exist_ok=True)
            try:
                data = [section.load(solve=True, cores=cores) for section in self.sections]
                fields = profiles(data, self.cross_width, self.parameters["family"], self.parameters["side"],
                                  self.parameters["mode_id"], self.parameters["input_pair_ids"])
                metadata = dict(recipe=self.recipe, modes=fields.modes,
                                section_sha256=[section.checksum() for section in self.sections])
                if solve:
                    recovery = self.export_path.parent / "recovery" / self.export_path.name
                    values = execute(self.source, self.parameters, fields, self.folder, cores=cores, recovery=recovery)
                    save_arrays(self.output_path, values)
                    write_json(self.completed_path, dict(metadata, sha256=file_hash(self.output_path)))
                else:
                    execute(self.source, self.parameters, fields, self.folder, cores=cores, export=self.export_path)
                    write_json(self.export_path.with_suffix(".json"), dict(metadata, sha256=file_hash(self.export_path)))
            except Exception as error:
                if solve:
                    write_json(self.folder / "error.json", {"error": str(error)})
                raise
            if solve:
                (self.folder / "error.json").unlink(missing_ok=True)
                return None
            return self.export_path


def report(target, jobs):
    with publish_study(target) as output:
        summary, modal, verification = [], [], []
        results = {}
        for job in jobs:
            ready, desktop = job.ready(), job.desktop_path()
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
                manifest = job.completed_path if ready else job.export_path.with_suffix(".json")
                modes = read_json(manifest)["modes"]
                row.update(isolated_mode=modes["isolated"]["id"],
                           capture_fraction=modes["capture_fraction"],
                           intended_launch_fraction=modes["localization_fraction"])
            if not ready:
                continue
            metadata = modes
            with np.load(job.output_path, allow_pickle=False) as data:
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
            from linbo3.comsol_models.sbend.radius_plots import write_radius_report

            write_radius_report(output, jobs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    parser.add_argument("--case", help="только указанное имя геометрии")
    parser.add_argument("--family", choices=FAMILIES, help="только указанная поляризация")
    parser.add_argument("--verify", action="store_true", help="добавить зеркальный запуск TE и сгущение сетки")
    action = parser.add_mutually_exclusive_group()
    for flag in ("dry-run", "prepare-mph", "solve", "audit-mesh"):
        action.add_argument("--" + flag, action="store_true")
    args = parser.parse_args(argv)
    config = read_json(args.config)
    cores = config.get("cores", 4)
    report_name = config.get("report", "sbend")
    if not isinstance(report_name, str) or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", report_name):
        parser.error("report должен быть именем отчёта без пути")
    if not _mode_id(cores):
        parser.error("cores должен быть положительным целым числом")
    parameters = list(cases(config, args.verify))
    if len({digest_json(item) for item in parameters}) != len(parameters):
        parser.error("Конфиг содержит одинаковые задачи")
    source = args.source.resolve(strict=True)
    check_materials(source)
    root = args.results_root.resolve()
    source_hash = file_hash(source)
    jobs = [Case(root / "comsol" / "sbend", root.parent / "field_maps", source, source_hash, config, item)
            for item in parameters]
    selected = [job for job in jobs if (not args.case or job.parameters["name"] == args.case)
                and (not args.family or job.parameters["family"] == args.family)]
    if not selected:
        parser.error("По заданным фильтрам нет задач")
    failed = False
    for job in selected:
        status = "solved" if job.ready() else ("prepared" if job.desktop_path() else "missing")
        print(f"{job.folder.name} | {status}", flush=True)
        if args.prepare_mph or args.solve:
            try:
                exported = job.run(solve=args.solve, cores=cores)
                if exported is not None:
                    print(exported, flush=True)
            except Exception as error:
                failed = True
                print(f"{job.folder.name} | {error}", file=sys.stderr, flush=True)
    if args.audit_mesh:
        from linbo3.comsol_models.sbend.mesh_audit import audit_cases
        from linbo3.comsol_models.sbend.radius_analysis import local_mesh_comparison

        audit_cases(selected, local_mesh_comparison(selected), cores=cores)
    if not args.dry_run:
        target = root / "studies" / report_name
        report(target, jobs)
        print(target, flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
