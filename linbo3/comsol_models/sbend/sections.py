"""Solve matched 2D cross sections and preserve the project's modal NPZ fields."""

from dataclasses import dataclass
from pathlib import Path
import re
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np

from ...artifacts import digest_json, file_hash, file_lock, read_json, save_arrays, write_json
from ...comsol_session import open_model, solve_study
from ...mode_classification import read_cross_section
from ...modes import ModalSolutions
from ..coupled.analysis import Candidate, IMAG_LIMIT, RIDGE_LIMIT, _describe, ridge_polygons, select_pair
from ..coupled.model import MODEL_PATH, _solution_dataset
from ..paths import MATERIALS_DIR
from .fields import Basis, power


ROOT = Path(__file__).resolve().parents[3]
SOURCE = Path(__file__).resolve().with_name("lnoi_sbend_coupler.mph")
SILICA = MATERIALS_DIR / "n_SiO2.txt"
WIDTH_UM = .5
WAVELENGTH_UM = 1.55
HEIGHT_UM = 5.
FAMILIES = ("quasi-TE", "quasi-TM")
GRID = (240, 200)


def check_materials(source):
    unit_permeability = "9|1,'1'|1,'0'|1,'0'|1,'0'|1,'1'|1,'0'|1,'0'|1,'0'|1,'1'"

    def inspect(path):
        with ZipFile(path) as archive:
            root = ElementTree.fromstring(archive.read("dmodel.xml"))
        tables = {}
        for node in root.iter("FunctionFeature"):
            name = node.find("./propertyValue[@name='p:funcname']")
            table = node.find("./propertyValue[@name='p:table']")
            if name is not None and table is not None:
                tables[name.get("value")] = table.get("valueMatrix")
        tables = {key: value for key, value in tables.items()
                  if key in {"ne_LiNbO3", "no_LiNbO3", "n_SiO2"}}
        tensors = {}
        for material in root.iter("Material"):
            name = material.get("name").split(" (")[0]
            if name in ("LiNbO3", "SiO2", "Air"):
                value = material.find(".//param[@param='relpermittivity']").get("value")
                tensors[name] = value.replace("lambda0", "lbd")
                permeability = material.find(".//param[@param='relpermeability']")
                if path == source and (permeability is None or permeability.get("value") != unit_permeability):
                    raise ValueError(f"Для восстановления H ожидается единичная проницаемость {name}")
        return tables, tensors

    source_tables, source_tensors = inspect(source)
    modal_tables, modal_tensors = inspect(MODEL_PATH)
    silica = np.array(re.findall(r"2,'([^']+)','([^']+)'", source_tables.pop("n_SiO2")), float)
    if (source_tables != modal_tables or source_tensors != modal_tensors
            or not np.array_equal(silica, np.loadtxt(SILICA))):
        raise ValueError("Материалы 2D и 3D различаются")


def sample_axes(width_um, grid=GRID):
    return tuple(
        ((np.arange(n) + .5) / n - .5) * width * 1e-6
        for n, width in zip(grid, (width_um, HEIGHT_UM), strict=True)
    )


def complex_data(feature):
    data = np.array(feature.getData(), dtype=complex)
    if feature.isComplex():
        data.imag = np.asarray(feature.getImagData())
    return data


def coordinates(x, y):
    return np.stack(np.meshgrid(x, y)).reshape(2, -1)


def _calculate(gap, cross_width, isolated, count, shift, folder, cores):
    from jpype import JArray, JInt

    label = f"2D | g={gap:g} мкм | {'одно плечо' if isolated else 'пара'}"
    with open_model(MODEL_PATH, cores=cores, label=label) as (client, model):
        for name, value in (("g", gap), ("width", cross_width), ("w", WIDTH_UM),
                            ("lbd0", WAVELENGTH_UM)):
            model.parameter(name, f"{value:.16g}[um]")
        java = model.java
        component = java.component("comp1")
        geom = component.geom("geom1")
        if isolated:
            # Merge the coincident polygons in the existing LN-film union. The
            # partition into the film and the PML strips retains its topology.
            geom.feature("pol2").set("table", geom.feature("pol1").getStringMatrix("table"))
        geom.run()
        geometry = read_cross_section(MODEL_PATH.parent, {"model": str(MODEL_PATH)})
        ridges = ridge_polygons(geometry, WIDTH_UM, gap)
        vertices = np.asarray(geom.getVertexCoord()).T * 1e6
        ridge_present = [
            bool(np.all(np.linalg.norm(vertices[:, None] - ridge, axis=2).min(axis=0) < 1e-6))
            for ridge in ridges
        ]
        if ridge_present != [True, not isolated]:
            raise RuntimeError(f"{label}: не совпадают вершины сердечников {ridge_present}")
        materials = [[], [], []]  # Air, silica, LN.
        pml, physical = [], []
        for domain in range(1, int(geom.getNEntities()[2]) + 1):
            corners = vertices[np.asarray(geom.getAdj(2, 0, domain), int) - 1]
            ymin, ymax = corners[:, 1].min(), corners[:, 1].max()
            material_index = 1 if ymax < 1e-6 else (2 if ymin < .3 - 1e-6 else 0)
            materials[material_index].append(domain)
            outside = (abs(corners[:, 0]).max() > cross_width / 2 + 1e-6
                       or abs(corners[:, 1]).max() > HEIGHT_UM / 2 + 1e-6)
            (pml if outside else physical).append(domain)
        if not all(materials) or not physical or not pml:
            raise RuntimeError(f"{label}: не найдены области 2D сечения")
        for tag, domains in zip(("mat1", "mat2", "mat3", "mat4", "mat5"),
                                (*materials, materials[1], materials[2]), strict=True):
            component.material(tag).selection().set(domains)
        for tag, domains in zip(("wee2", "wee3"), (materials[2], materials[1]), strict=True):
            component.physics("emw").feature(tag).selection().set(domains)
        component.coordSystem("pml1").selection().set(pml)
        mesh = component.mesh("mesh1")
        for tag in ("ftri2", "ftri3", "dis1", "map1"):
            mesh.feature().remove(tag)
        bulk = mesh.feature("size")
        bulk.set("custom", "on")
        bulk.set("hmax", ".18[um]")
        triangles = mesh.feature().create("sbtri", "FreeTri")
        film = triangles.feature().create("sbfilm", "Size")
        film.selection().geom("geom1", 2)
        film.selection().set(materials[2])
        film.set("custom", "on")
        film.set("hmax", ".08[um]")
        mesh.run()

        silica = component.func("int1")
        silica.set("source", "file")
        silica.set("filename", str(SILICA))
        study = java.study("std2")
        step = study.feature("mode")
        for name, value in (("neigsactive", "on"), ("neigs", str(count)),
                            ("shiftactive", "on"), ("shift", str(shift))):
            step.set(name, value)
        solve_study(client, model, str(study.label()), log=folder / "comsol.log", label=label)
        solution, dataset = _solution_dataset(java)
        info = java.sol(solution).getSolutioninfo()
        outer = list(info.getOuterSolnum()) or [0]
        if len(outer) != 1:
            raise RuntimeError(f"{label}: найден перебор в исследовании сечения")
        ids = list(info.getSolnum(JInt(outer[0] or 1), True))
        xy = coordinates(*sample_axes(cross_width))
        field = java.result().numerical().create("sbsection", "Interp")
        field.set("data", dataset)
        field.set("expr", [f"emw.{kind}{axis}" for kind in "EH" for axis in "xyz"])
        field.set("solnum", JArray(JInt)(ids))
        field.setInterpolationCoordinates(xy.tolist())
        index = java.result().numerical().create("sbneff", "Global")
        index.set("data", dataset)
        index.set("expr", ["emw.neff"])
        index.set("solnum", JArray(JInt)(ids))
        neff = complex_data(index)[0, :, 0]
        values = complex_data(field).transpose(1, 0, 2)
        if values.shape != (len(ids), 6, xy.shape[1]) or len(ids) != count or not np.isfinite(values).all():
            raise RuntimeError(f"{label}: неполная или некорректная выгрузка 2D-полей")
        raw = ModalSolutions(np.full(len(ids), WAVELENGTH_UM), np.full(len(ids), outer[0]),
                             np.array(ids), neff, values[:, :3], xy)
        return dict(raw.arrays(), magnetic=values[:, 3:])


class Section:
    def __init__(self, root, gap, cross_width, isolated, count, shift):
        self.settings = dict(version=2, gap_um=gap, cross_width_um=cross_width, isolated=isolated,
                             count=count, shift=shift, grid=list(GRID), width_um=WIDTH_UM,
                             wavelength_um=WAVELENGTH_UM, template=file_hash(MODEL_PATH),
                             silica=file_hash(SILICA))
        self.folder = root / f"sbend-section-{digest_json(self.settings)[:20]}"
        self.path = self.folder / "modes.npz"
        self.manifest = self.folder / "settings.json"

    def checksum(self):
        try:
            metadata = read_json(self.manifest)
            checksum = file_hash(self.path)
            return checksum if metadata == dict(self.settings, sha256=checksum) else None
        except (OSError, ValueError):
            return None

    def load(self, *, solve, cores):
        if not self.checksum():
            if not solve:
                raise FileNotFoundError(self.path)
            with file_lock(self.folder / ".case.lock"):
                if not self.checksum():
                    settings = self.settings
                    arrays = _calculate(settings["gap_um"], settings["cross_width_um"], settings["isolated"],
                                        settings["count"], settings["shift"], self.folder, cores)
                    save_arrays(self.path, arrays)
                    write_json(self.manifest, dict(settings, sha256=file_hash(self.path)))
        with np.load(self.path, allow_pickle=False) as data:
            raw = ModalSolutions(**{name: data[name] for name in ModalSolutions.__annotations__})
            magnetic = data["magnetic"]
        x, y = sample_axes(self.settings["cross_width_um"])
        if not np.array_equal(raw.coordinates, coordinates(x, y)) or magnetic.shape != raw.field.shape:
            raise ValueError(f"Не совпадают координаты или размеры полей в {self.path}")
        geometry = read_cross_section(MODEL_PATH.parent, {"model": str(MODEL_PATH)})
        by_id = {}
        for index, solution in enumerate(raw.solnum):
            candidate = _describe(raw, index, self.settings["gap_um"], self.settings["shift"],
                                  self.manifest, geometry, WIDTH_UM)
            e = raw.field[index].reshape(3, len(y), len(x))
            h = magnetic[index].reshape(e.shape)
            axis = int(np.argmax(candidate.fractions[:2]))
            # Set a reproducible reference on the left ridge for both parities.
            ridge_x = -(self.settings["gap_um"] + WIDTH_UM) / 2
            mask = (abs(x * 1e6 - ridge_x)[None, :] <= WIDTH_UM / 2) & (
                (y[:, None] * 1e6 >= .3) & (y[:, None] * 1e6 <= .6)
            )
            anchor = np.unravel_index(np.argmax(np.where(mask, abs(e[axis]), -1)), e[axis].shape)
            phase = np.exp(-1j * np.angle(e[(axis, *anchor)]))
            by_id[int(solution)] = Mode(candidate, e * phase, h * phase)
        return by_id


@dataclass(frozen=True)
class Mode:
    candidate: Candidate
    electric: np.ndarray
    magnetic: np.ndarray

    def metadata(self):
        item = self.candidate
        return dict(id=item.key, family=item.polarization, vector_parity=item.parity,
                    component_phase_cos=item.component_phase, neff_real=float(item.neff.real),
                    neff_imag=float(item.neff.imag))


def basis(modes, area):
    return Basis.normalized(np.array([mode.electric for mode in modes]),
                            np.array([mode.magnetic for mode in modes]), area)


def guided(mode, area):
    item = mode.candidate
    return (np.isfinite(item.neff) and abs(item.neff.imag) <= IMAG_LIMIT
            and item.ridge_fraction >= RIDGE_LIMIT and power(mode.electric, mode.magnetic, area) > 0)


def isolated_mode(modes, family, mode_id, area):
    if mode_id is not None:
        choice = modes.get(mode_id)
        if choice is not None and guided(choice, area) and choice.candidate.polarization == family:
            return choice
        raise ValueError(f"Решение {mode_id} отсутствует или не подтверждено для {family}")
    choices = [mode for mode in modes.values() if guided(mode, area) and mode.candidate.polarization == family]
    if not choices:
        raise ValueError(f"Не найдена направляемая одиночная мода {family}")
    return max(choices, key=lambda mode: mode.candidate.neff.real)


def pair(modes, family, ids=None):
    candidates = [mode.candidate for mode in modes.values() if ids is None or mode.candidate.solution in ids]
    chosen, status = select_pair(candidates, family)
    if status != "paired":
        raise ValueError(f"{family}: не удалось подтвердить пару супермод ({status})")
    return [modes[item.solution] for item in chosen]
