"""Solve matched 2D cross sections and preserve the project's modal NPZ fields."""

from copy import copy
from dataclasses import dataclass
from pathlib import Path
import re
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np

from ...artifacts import digest_json, file_hash
from ...comsol_session import open_model, solve_study
from ...mode_classification import read_cross_section
from ...modes import ModalSolutions
from ..coupled.analysis import Candidate, _describe, ridge_polygons
from ..coupled.model import MODEL_PATH, _solution_dataset
from ..paths import MATERIALS_DIR, material_line_ending_hashes
from .modal_analysis import GRID, HEIGHT_UM, WAVELENGTH_UM, coordinates, sample_axes


ROOT = Path(__file__).resolve().parents[3]
SOURCE = Path(__file__).resolve().with_name("lnoi_sbend_coupler.mph")
SILICA = MATERIALS_DIR / "n_SiO2.txt"
WIDTH_UM = .5


def equivalent_silica_hashes():
    return material_line_ending_hashes(SILICA)


def check_materials(source, template=MODEL_PATH):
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
    modal_tables, modal_tensors = inspect(template)
    silica = np.array(re.findall(r"2,'([^']+)','([^']+)'", source_tables.pop("n_SiO2")), float)
    if (source_tables != modal_tables or source_tensors != modal_tensors
            or not np.array_equal(silica, np.loadtxt(SILICA))):
        raise ValueError("Материалы 2D и 3D различаются")


def complex_data(feature):
    data = np.array(feature.getData(), dtype=complex)
    if feature.isComplex():
        data.imag = np.asarray(feature.getImagData())
    return data


def _calculate(gap, cross_width, isolated, count, shift, folder, cores, model_path):
    from jpype import JArray, JInt

    label = f"2D | g={gap:g} мкм | {'одно плечо' if isolated else 'пара'}"
    with open_model(model_path, cores=cores, label=label) as (client, model):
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
        geometry = read_cross_section(model_path.parent, {"model": str(model_path)})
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
    def __init__(self, root, gap, cross_width, isolated, count, shift, *, model_path=MODEL_PATH):
        self.root = Path(root)
        self.model_path = Path(model_path)
        self.material_hashes = equivalent_silica_hashes()
        if (not np.isfinite([gap, cross_width, shift]).all() or min(gap, cross_width, shift) <= 0
                or type(count) is not int or count < 4):
            raise ValueError("Укажите положительные размеры и сдвиг и не менее четырёх мод")
        self.settings = dict(version=2, gap_um=gap, cross_width_um=cross_width, isolated=isolated,
                             count=count, shift=shift, grid=list(GRID), width_um=WIDTH_UM,
                             wavelength_um=WAVELENGTH_UM, template=file_hash(self.model_path),
                             silica=self.material_hashes[0])

    @property
    def folder(self):
        return self.root / f"sbend-section-{digest_json(self.settings)[:20]}"

    @property
    def path(self):
        return self.folder / "modes.npz"

    @property
    def manifest(self):
        return self.folder / "settings.json"

    def historical_variants(self):
        for checksum in self.material_hashes[1:]:
            section = copy(self)
            section.settings = dict(self.settings, silica=checksum)
            yield section

    def checksum(self):
        from ..cache import FieldCache

        return FieldCache.checksum(self)

    def calculate(self, cores):
        settings = self.settings
        if settings["silica"] != file_hash(SILICA):
            raise ValueError("Отпечаток SiO₂ изменился. Повторите запрос 2D-сечения.")
        result = _calculate(settings["gap_um"], settings["cross_width_um"], settings["isolated"],
                            settings["count"], settings["shift"], self.folder, cores, self.model_path)
        if settings["silica"] != file_hash(SILICA):
            raise ValueError("Таблица SiO₂ изменилась во время расчёта 2D-сечения.")
        return result

    def read_fields(self, checksum):
        with np.load(self.path, allow_pickle=False) as data:
            raw = ModalSolutions(**{name: data[name] for name in ModalSolutions.__annotations__})
            magnetic = data["magnetic"]
        x, y = sample_axes(self.settings["cross_width_um"])
        if (not np.array_equal(raw.coordinates, coordinates(x, y)) or magnetic.shape != raw.field.shape
                or not np.isfinite(magnetic).all() or not np.isfinite(raw.field).all()
                or len(set(raw.solnum)) != self.settings["count"]):
            raise ValueError(f"Не совпадают координаты или размеры полей в {self.path}")
        geometry = read_cross_section(self.model_path.parent, {"model": str(self.model_path)})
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
            electric, magnetic_mode = e * phase, h * phase
            electric.setflags(write=False)
            magnetic_mode.setflags(write=False)
            by_id[int(solution)] = Mode(candidate, electric, magnetic_mode)
        if file_hash(self.path) != checksum:
            raise ValueError(f"Изменились поля при чтении: {self.path}")
        return SectionFields(x, y, by_id, dict(self.settings), self.path, checksum, self.model_path)


@dataclass(frozen=True)
class SectionFields:
    """Phase-aligned complex E/H on a common grid with axes in metres."""

    x_m: np.ndarray
    y_m: np.ndarray
    modes: dict
    settings: dict
    path: Path
    sha256: str
    template_path: Path

    @property
    def mode_ids(self):
        return tuple(self.modes)

    @property
    def neff(self):
        return {mode_id: complex(mode.candidate.neff) for mode_id, mode in self.modes.items()}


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
