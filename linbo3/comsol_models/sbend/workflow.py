"""Compatibility with the S-bend study config and its published cases."""

import math
import re

from ..coupled.model import CoupledWaveguides2D, MODEL_PATH
from .model import SBendCoupler3D
from .modal_analysis import FAMILIES
from .sections import ROOT
from .spatial import SPATIAL_VERSION


CONFIG = ROOT / "run_config_sbend.json"
GEOMETRY = ("g_in", "g_out", "R1", "R2", "L_in", "L_out")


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
        for key in ("ln_hmax_um", "bulk_hmax_um"):
            if key in geometry:
                if not _positive(geometry[key]):
                    raise ValueError(f"{name}: {key} должен быть положительным")
                options[key] = float(geometry[key])
        if "direct_solver" in geometry:
            if geometry["direct_solver"] not in ("pardiso", "mumps"):
                raise ValueError(f"{name}: direct_solver должен быть pardiso или mumps")
            options["direct_solver"] = geometry["direct_solver"]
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
        for key in ("ln_hmax_um", "bulk_hmax_um"):
            if key in refined:
                refined[key] *= .8
        yield refined


class Case:
    """One member of the sweep and its published artifact locations."""

    def __init__(self, workspace, source, source_hash, config, parameters, *, cores,
                 model_path=MODEL_PATH):
        self.workspace = workspace
        self.source = source
        self.parameters = parameters
        self.bend = SBendCoupler3D.from_case(source, parameters, cores=cores, workspace=workspace)
        self.pair = CoupledWaveguides2D(model_path, workspace=workspace, cores=cores,
                                       mode_count=config.get("mode_count", 8),
                                       neff_shift=config.get("neff_shift", 2.15))
        options = dict(cross_width_um=self.bend.cross_width_um, mode_count=self.pair.mode_count,
                       neff_shift=self.pair.neff_shift)
        self.sections = (
            self.pair.section_request(gap_um=self.bend.input_gap_um, isolated=True, **options),
            self.pair.section_request(gap_um=self.bend.input_gap_um, **options),
            self.pair.section_request(gap_um=self.bend.output_gap_um, **options),
        )
        self.location = workspace.comsol_results.sbend(
            parameters, source_hash, [section.settings for section in self.sections],
        )
        self.recipe = self.location.recipe
        self.folder = self.location.folder
        self.output_path = self.location.output_path
        self.completed_path = self.location.completed_path
        self.export_path = self.location.export_path

    def section_checksums(self):
        return tuple(self.workspace.fields.checksum(section) for section in self.sections)

    def result(self):
        return self.workspace.comsol_results.load_sbend(self.location, self.section_checksums())

    def ready(self):
        return self.result() is not None

    def desktop_path(self):
        return self.workspace.comsol_results.prepared_sbend(self.location, self.section_checksums())
