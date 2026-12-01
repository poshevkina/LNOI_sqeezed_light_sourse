"""One full-wave COMSOL solve per geometry and localized input profile."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import os
import re
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from ...artifacts import atomic_path, file_hash
from ...comsol_session import open_model, progress_event, solve_study
from ...mode_classification import read_cross_section
from ..coupled.analysis import ridge_polygons
from ..coupled.model import MODEL_PATH
from .checkpoint import checkpoint_path, checkpoint_time, save_checkpoint
from .modal_analysis import (FAMILIES, HEIGHT_UM, WAVELENGTH_UM, coordinates, profiles,
                             project_sections, transition_profiles)
from .sections import SOURCE, WIDTH_UM, check_materials, complex_data, equivalent_silica_hashes
from .spatial import sample_transport


def _interpolation(component, folder, tag, label, x, y, fields):
    names = [f"{tag}{index}{part}" for index in range(len(fields)) for part in "ri"]
    path = folder / f"{tag}.txt"
    columns = [*coordinates(x, y), *(part.ravel() for value in fields for part in (value.real, value.imag))]
    np.savetxt(path, np.column_stack(columns), fmt="%.14e")
    function = component.func().create(tag, "Interpolation")
    function.label(label)
    function.set("source", "file")
    function.set("filename", str(path))
    function.set("struct", "spreadsheet")
    function.set("nargs", "2")
    function.set("funcs", [[name, str(index)] for index, name in enumerate(names, 1)])
    function.set("argunit", ["m", "m"])
    function.set("fununit", ["V/m" if index < 6 else "A/m" for index in range(len(names))])
    function.set("extrap", "const")
    function.importData()
    return [f"({real}(x,y)+i*{imag}(x,y))" for real, imag in zip(names[::2], names[1::2], strict=True)]


def _check_geometry(java, component, case):
    geom = component.geom("geom1")
    geom.run()
    vertices = np.asarray(geom.getVertexCoord()).T * _geometry_unit(geom)
    length = float(java.param().evaluate("L_total"))
    half_width = java.param().evaluate("physical_width") / 2
    if not np.isclose(half_width * 2e6, 8 + max(case["g_in"], case["g_out"]), atol=1e-8, rtol=0):
        raise ValueError("Ширина физической области 3D отличается от сечений")
    source = list(component.selection("source_face").entities(2))
    geometry = read_cross_section(MODEL_PATH.parent, {"model": str(MODEL_PATH)})
    for z, gap, faces in ((0., case["g_in"], source),
                          (length, case["g_out"], list(component.selection("output_plane").entities(2)))):
        if not faces:
            raise RuntimeError(f"Не найдено сечение z={z:g} м")
        indices = sorted({index - 1 for face in faces for index in geom.getAdj(2, 0, face)})
        corners = vertices[indices]
        expected = np.concatenate(ridge_polygons(geometry, WIDTH_UM, gap)) * 1e-6
        if (not np.allclose(corners[:, 2], z, atol=1e-9, rtol=0)
                or np.max(np.linalg.norm(corners[:, None, :2] - expected[None], axis=2).min(axis=0)) > 1e-9):
            raise ValueError(f"Вершины сечения 3D и 2D не совпадают для g={gap:g} мкм")
        if z == 0 and not np.allclose(
            np.max(abs(corners[:, :2]), axis=0), [half_width, HEIGHT_UM / 2 * 1e-6], atol=1e-9, rtol=0
        ):
            raise ValueError("Порт выходит за пределы физической области или покрывает её частично")
    if not len(component.selection("pml_domains").entities(3)):
        raise ValueError("Не найдены домены PML")


def _geometry_unit(geom):
    unit = str(geom.lengthUnit()).replace("µ", "u").replace("μ", "u")
    return {"m": 1., "um": 1e-6}[unit]


def _set_ports(java, component, folder, fields):
    physics = component.physics("ewfd")
    amplitudes = fields.weights / np.linalg.norm(fields.weights)
    expressions = []
    for index, (electric, beta, amplitude) in enumerate(zip(
        fields.incoming.electric, fields.beta, amplitudes, strict=True
    ), 1):
        tag = f"sbin{index}"
        entry = fields.modes["incoming"][index - 1]
        name = f"{entry['family']} {'even' if entry['vector_parity'] > 0 else 'odd'}"
        mode = _interpolation(component, folder, tag, f"Input profile, vector {name}",
                              fields.x, fields.y, electric)
        expressions.append(mode)
        if index == 1:
            port = physics.feature("port1")
            port.active(True)
        else:
            port = physics.feature().create(f"port{index}", "Port", 2)
        port.label(f"Input, vector {name}")
        port.selection().named("source_face")
        port.set("PortName", str(index))
        port.set("PortType", "UserDefined")
        port.set("PortExcitation", "on" if abs(amplitude) > 1e-12 else "off")
        port.set("E0", [mode[0], mode[1], f"-{mode[2]}"])
        java.param().set(f"sbbeta{index}", f"{beta:.16g}[1/m]")
        java.param().set(f"sbpin{index}", f"{abs(amplitude)**2:.16g}[W]")
        java.param().set(f"sbphase{index}", f"{np.angle(amplitude):.16g}[rad]")
        port.set("beta", f"sbbeta{index}")
        port.set("Pin", f"sbpin{index}")
        port.set("Thetap", f"sbphase{index}")
    return expressions


def _complex_literal(value):
    return f"({value.real:.16g}+i*({value.imag:.16g}))"


def _magnetic_variables(variables):
    # All physical domains have relative permeability 1. With COMSOL's
    # exp(i*omega*t) convention Faraday's law gives H = i*curl(E)/(omega*mu0).
    for axis, first, second in (("x", "y", "z"), ("y", "z", "x"), ("z", "x", "y")):
        variables.set(f"sbh{axis}", f"i*(d(E{second},{first})-d(E{first},{second}))"
                                    "/(2*pi*c_const/lambda0*mu0_const)")


def _output_variables(variables, fields, references):
    plus, minus = [], []
    for index, names in enumerate(references):
        ex, ey, _, hx, hy, _ = (f"conj({entry})" for entry in names)
        xeyn = f"(Ex*{hy}-Ey*{hx})"
        ynxe = f"({ex}*sbhy-{ey}*sbhx)"
        plus.append(f"sbplus{index}")
        minus.append(f"sbminus{index}")
        variables.set(plus[-1], f"sbint(comp1.at3(x,y,z_sample,{xeyn}+{ynxe}))/(4[W])")
        variables.set(minus[-1], f"sbint(comp1.at3(x,y,z_sample,-{xeyn}+{ynxe}))/(4[W])")
    _, _, gram = fields.outgoing.directional
    for index, row in enumerate(np.linalg.inv(gram)):
        variables.set(f"sbamp{index}", "+".join(
            f"{_complex_literal(value)}*{term}" for value, term in zip(row, plus + minus, strict=True)
            if abs(value) > 1e-14
        ))


def _gui_results(java, component, folder, fields, input_modes, refined, *, coarse_blr=False,
                 coarse_ooc_mb=None, gmres_restart=None, coarse_solver=None,
                 direct_solver=None, detailed_log=False):
    result = java.result()
    study = java.study("std1")
    study.setGenPlots(False)
    study.createAutoSequences("all")
    solution, = [str(tag) for tag in java.sol().tags() if java.sol(tag).isAttached()]
    stationary = java.sol(solution).feature("s1")
    if detailed_log:
        advanced = next((stationary.feature(tag) for tag in stationary.feature().tags()
                         if stationary.feature(tag).getType() == "Advanced"), None)
        if advanced is None:
            advanced = stationary.feature().create("sblog", "Advanced")
        advanced.set("convinfo", "detailed")
    if direct_solver:
        direct = stationary.feature("dDef")
        direct.set("linsolver", direct_solver)
        direct.set("ooc", "on")
        direct.set("errorchk", "on")
        stationary.feature("fc1").set("linsolver", "dDef")
    if refined or coarse_blr or coarse_ooc_mb or gmres_restart or coarse_solver:
        iterative = stationary.feature("i1")
        if gmres_restart:
            iterative.set("itrestart", str(gmres_restart))
            iterative.set("eigk", str(min(15, gmres_restart // 2)))
        coarse = iterative.feature("mg1").feature("cs").feature("dDef")
        if coarse_solver:
            coarse.set("linsolver", coarse_solver)
        if coarse_blr:
            coarse.set("mumpsblr", "on")
            coarse.set("mumpsblrtol", 1e-8)
    if refined or coarse_ooc_mb:
        coarse.set("ooc", "on")
        memory_mb = coarse_ooc_mb or os.environ.get("LNOI_COMSOL_OOC_MEMORY_MB")
        if memory_mb:
            memory_mb = float(memory_mb)
            if not np.isfinite(memory_mb) or memory_mb <= 0:
                raise ValueError("LNOI_COMSOL_OOC_MEMORY_MB must be positive")
            coarse.set("incore", "manual")
            coarse.set("oocmemory", memory_mb)
    dataset = result.dataset().create("sbsolution", "Solution")
    dataset.set("solution", solution)
    integration = component.cpl().create("sbint", "Integration")
    integration.selection().named("source_face")
    integration.set("intorder", "6")
    n = len(fields.outgoing.electric)
    references = [
        _interpolation(component, folder, f"sbout{index}", f"Output reference {index + 1}",
                       fields.x, fields.y, np.concatenate((e, h)))
        for index, (e, h) in enumerate(zip(fields.outgoing.electric, fields.outgoing.magnetic, strict=True))
    ]
    variables = component.variable().create("sbmodal")
    variables.label("S-bend complex modal amplitudes")
    _magnetic_variables(variables)
    _output_variables(variables, fields, references)
    amp = [f"comp1.sbamp{index}" for index in range(2 * n)]
    labels = [f"{entry['family']}, {'even' if entry['vector_parity'] > 0 else 'odd'}"
              for entry in fields.modes["outgoing"]]
    expressions, descriptions = [], []
    for index, amplitude in enumerate(amp):
        label = f"{labels[index % n]} {'forward' if index < n else 'backward'}"
        expressions.extend((f"real({amplitude})", f"imag({amplitude})", f"abs({amplitude})^2*1[W]"))
        descriptions.extend((f"{label}, real amplitude", f"{label}, imaginary amplitude", f"{label}, power"))
    for index in range(0, n, 2):
        expressions.append(f"arg({amp[index+1]}*conj({amp[index]}))")
        descriptions.append(f"{labels[index].split(',')[0]}, odd minus even phase (rad)")
    evaluation = result.numerical().create("sbmodalresults", "EvalGlobal")
    evaluation.label("Output supermode amplitudes, powers and relative phase")
    evaluation.set("data", "sbsolution")
    evaluation.set("expr", expressions)
    evaluation.set("descr", descriptions)
    table = result.table().create("sbmodaltable", "Table")
    table.label("Output modal decomposition")
    evaluation.set("table", "sbmodaltable")

    launch = "+".join(
        "abs(" + "+".join(f"{_complex_literal(weight)}*{mode[i]}"
                          for weight, mode in zip(fields.weights, input_modes, strict=True)) + ")^2"
        for i in range(3)
    )
    for tag, title, z, expr in (
        ("sblaunch", "Prescribed input profile |E|²", "0", launch),
        ("sbinput", "Solved field near the input |E|²", "min(L_in/4,0.1[um])",
         "abs(Ex)^2+abs(Ey)^2+abs(Ez)^2"),
        ("sboutput", "Solved field at the output |E|²", "z_sample", "abs(Ex)^2+abs(Ey)^2+abs(Ez)^2"),
    ):
        cut = result.dataset().create(tag, "CutPlane")
        cut.set("data", "sbsolution")
        cut.set("quickplane", "xy")
        cut.set("quickz", z)
        plot = result.create(f"{tag}plot", "PlotGroup2D")
        plot.label(title)
        plot.set("data", tag)
        plot.feature().create("surf", "Surface").set("expr", expr)


def _sample(java, fields):
    params = java.param()
    z = np.array([min(params.evaluate("L_in") / 4, .1e-6), params.evaluate("z_sample")])
    xy = coordinates(fields.x, fields.y)
    interp = java.result().numerical().create("sbsample", "Interp")
    interp.set("data", "sbsolution")
    interp.set("expr", [f"comp1.E{axis}" for axis in "xyz"] + [f"comp1.sbh{axis}" for axis in "xyz"])
    samples = np.vstack((np.tile(xy, len(z)), np.repeat(z, xy.shape[1])))
    geometry_scale = _geometry_unit(java.component("comp1").geom("geom1"))
    interp.setInterpolationCoordinates((samples / geometry_scale).tolist())
    data = complex_data(interp)[:, 0].reshape(6, len(z), len(fields.y), len(fields.x)).transpose(1, 0, 2, 3)
    if not np.isfinite(data).all():
        raise RuntimeError("В полях EWFD есть пропуски")
    gui = java.result().numerical().create("sbguicheck", "Global")
    gui.set("data", "sbsolution")
    projection = project_sections(data[:, :3], data[:, 3:], z, fields)
    gui.set("expr", [f"comp1.sbamp{index}" for index in range(projection["amplitudes"].size)])
    gui_amp = complex_data(gui)[:, 0, 0].reshape(projection["amplitudes"].shape)
    return dict(x_um=fields.x * 1e6, y_um=fields.y * 1e6, z_um=z * 1e6,
                electric=data[:, :3], magnetic=data[:, 3:], gui_amplitudes=gui_amp, **projection)


def configure_geometry(model, case):
    java = model.java
    component = java.component("comp1")
    if case.get("transition") == "output":
        case = dict(case, g_in=case["g_out"], g_out=case["g_in"], R1=case["R2"], R2=case["R1"],
                    L_in=case["L_out"], L_out=case["L_in"])
        model.parameter("physical_width", "8[um]+max(g_in,g_out)")
        model.parameter("bend_angle", "2*asin(sqrt(abs(g_out-g_in)/(4*(R1+R2))))")
        geometry = component.geom("geom1")
        for tag, center in (("arc1", "x_in-R1"), ("arc2", "x_out+R2")):
            arc = geometry.feature(tag)
            arc.set("pos", [center, "0"])
            arc.set("angle1", "-bend_angle")
            arc.set("angle2", "0")
    for key in ("g_in", "g_out", "R1", "R2", "L_in", "L_out"):
        model.parameter(key, f"{case[key]:.16g}[um]")
    if case["mesh_scale"] != 1:
        model.parameter("h_mesh_bulk", f"{.42 * case['mesh_scale']:.16g}[um]")
        model.parameter("h_mesh_ln", f"{.22 * case['mesh_scale']:.16g}[um]")
    if "ln_hmax_um" in case:
        model.parameter("h_mesh_ln", f"{case['ln_hmax_um']:.16g}[um]")
    if "bulk_hmax_um" in case:
        model.parameter("h_mesh_bulk", f"{case['bulk_hmax_um']:.16g}[um]")
    _check_geometry(java, component, case)


class SBendCoupler3D:
    """The S-bend EWFD model with a localized, complex input profile."""

    def __init__(self, model_path=SOURCE, *, name="reference", input_gap_um=3., output_gap_um=1.,
                 radius_1_um=25., radius_2_um=25., input_length_um=3., output_length_um=3.,
                 family="quasi-TE", side="left", mode_id=None, input_pair_ids=None, mesh_scale=1.,
                 ln_hmax_um=None, bulk_hmax_um=None, out_of_core=False, spatial=None,
                 transition=None, launch_parity=None, coarse_blr=False, coarse_ooc_mb=None,
                 gmres_restart=None, coarse_solver=None, direct_solver=None, cores=4, workspace=None):
        self.workspace = workspace
        self.model_path = Path(model_path).resolve()
        self.name = name
        self.input_gap_um = input_gap_um
        self.output_gap_um = output_gap_um
        self.radius_1_um = radius_1_um
        self.radius_2_um = radius_2_um
        self.input_length_um = input_length_um
        self.output_length_um = output_length_um
        self.family = family
        self.side = side
        self.mode_id = mode_id
        self.input_pair_ids = input_pair_ids
        self.mesh_scale = mesh_scale
        self.ln_hmax_um = ln_hmax_um
        self.bulk_hmax_um = bulk_hmax_um
        self.transition = transition
        self.launch_parity = launch_parity
        self.coarse_blr = coarse_blr
        self.coarse_ooc_mb = coarse_ooc_mb
        self.gmres_restart = gmres_restart
        self.coarse_solver = coarse_solver
        self.direct_solver = direct_solver
        self.out_of_core = out_of_core
        self.spatial = spatial
        self.cores = cores

    def open(self, *, label=""):
        return open_model(self.model_path, cores=self.cores, label=label)

    @classmethod
    def from_case(cls, source, case, *, cores=4, workspace=None):
        return cls(source, cores=cores, workspace=workspace, name=case["name"],
                   input_gap_um=case["g_in"], output_gap_um=case["g_out"],
                   radius_1_um=case["R1"], radius_2_um=case["R2"],
                   input_length_um=case["L_in"], output_length_um=case["L_out"],
                   family=case["family"], side=case["side"], mode_id=case["mode_id"],
                   input_pair_ids=case["input_pair_ids"], mesh_scale=case["mesh_scale"],
                   ln_hmax_um=case.get("ln_hmax_um"), bulk_hmax_um=case.get("bulk_hmax_um"),
                   transition=case.get("transition"), launch_parity=case.get("launch_parity"),
                   coarse_blr=case.get("coarse_blr", False),
                   coarse_ooc_mb=case.get("coarse_ooc_mb"), gmres_restart=case.get("gmres_restart"),
                   coarse_solver=case.get("coarse_solver"),
                   direct_solver=case.get("direct_solver"),
                   out_of_core=case.get("out_of_core", False),
                   spatial=case.get("spatial"))

    def settings(self):
        if not isinstance(self.name, str) or re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", self.name) is None:
            raise ValueError("Укажите имя S-изгиба строчными буквами, цифрами и дефисами")
        parameters = dict(name=self.name, g_in=float(self.input_gap_um), g_out=float(self.output_gap_um),
                          R1=float(self.radius_1_um), R2=float(self.radius_2_um),
                          L_in=float(self.input_length_um), L_out=float(self.output_length_um),
                          family=self.family, side=self.side, mode_id=self.mode_id,
                          input_pair_ids=deepcopy(self.input_pair_ids), mesh_scale=float(self.mesh_scale))
        if self.ln_hmax_um is not None:
            parameters["ln_hmax_um"] = float(self.ln_hmax_um)
        if self.bulk_hmax_um is not None:
            parameters["bulk_hmax_um"] = float(self.bulk_hmax_um)
        if self.transition is not None:
            if self.transition not in ("input", "output") or (
                self.launch_parity not in ((1, -1, None) if self.transition == "output" else (None,))
            ):
                raise ValueError("Укажите направление перехода и чётность при возбуждении узкой пары")
            parameters.update(transition=self.transition, launch_parity=self.launch_parity)
        if self.out_of_core:
            parameters["out_of_core"] = True
        if self.coarse_blr:
            parameters["coarse_blr"] = True
        if self.coarse_ooc_mb is not None:
            if not np.isfinite(self.coarse_ooc_mb) or self.coarse_ooc_mb <= 0:
                raise ValueError("Лимит памяти грубого решателя должен быть положительным")
            parameters["coarse_ooc_mb"] = float(self.coarse_ooc_mb)
        if self.gmres_restart is not None:
            if type(self.gmres_restart) is not int or self.gmres_restart < 4:
                raise ValueError("Длина цикла GMRES должна быть целым числом от 4")
            parameters["gmres_restart"] = self.gmres_restart
        if self.coarse_solver is not None:
            if self.coarse_solver not in ("mumps", "pardiso"):
                raise ValueError("Грубый решатель должен быть mumps или pardiso")
            parameters["coarse_solver"] = self.coarse_solver
        if self.direct_solver is not None:
            if self.direct_solver not in ("mumps", "pardiso"):
                raise ValueError("Прямой решатель должен быть mumps или pardiso")
            parameters["direct_solver"] = self.direct_solver
        if self.spatial is not None:
            parameters["spatial"] = self.spatial
        sizes = [parameters[key] for key in ("g_in", "g_out", "R1", "R2", "L_in", "L_out", "mesh_scale")]
        sizes.extend(parameters[key] for key in ("ln_hmax_um", "bulk_hmax_um") if key in parameters)
        if not np.isfinite(sizes).all() or min(sizes) <= 0 or self.input_gap_um <= self.output_gap_um:
            raise ValueError("Укажите положительные размеры и входной зазор больше выходного")
        if self.family not in FAMILIES or self.side not in ("left", "right"):
            raise ValueError("Укажите quasi-TE или quasi-TM и сторону left или right")
        return parameters

    def configure(self, model):
        configure_geometry(model, self.settings())

    @property
    def cross_width_um(self):
        return 8. + self.input_gap_um

    def _check_sections(self, sections):
        if any(section is None for section in sections):
            raise ValueError("Передайте изолированное плечо, широкое и узкое сечения")
        expected = ((self.input_gap_um, True), (self.input_gap_um, False), (self.output_gap_um, False))
        reference = {key: value for key, value in sections[0].settings.items()
                     if key not in ("gap_um", "isolated", "silica")}
        allowed_silica = equivalent_silica_hashes()
        for section, (gap, isolated) in zip(sections, expected, strict=True):
            silica = section.settings.get("silica")
            if silica not in allowed_silica or section.settings != dict(reference, gap_um=gap, isolated=isolated,
                                                                       silica=silica):
                raise ValueError("Сечения не соответствуют геометрии или рассчитаны с разными настройками")
        if reference["cross_width_um"] != self.cross_width_um:
            raise ValueError("Для трёх сечений нужна общая ширина сетки S-изгиба")

    def build_profiles(self, sections=None, cross_width_um=None, *, isolated=None, wide=None, narrow=None):
        if sections is not None:
            return profiles(sections, cross_width_um, self.family, self.side, self.mode_id, self.input_pair_ids)
        sections = (isolated, wide, narrow)
        self._check_sections(sections)
        modes = [section.modes for section in sections]
        if self.transition is None:
            fields = profiles(modes, self.cross_width_um, self.family, self.side, self.mode_id, self.input_pair_ids)
        else:
            fields = transition_profiles(modes, self.cross_width_um, self.family, self.side,
                                         self.transition, self.launch_parity)
        for array in (fields.x, fields.y, fields.weights, fields.beta, fields.incoming.electric,
                      fields.incoming.magnetic, fields.outgoing.electric, fields.outgoing.magnetic):
            array.setflags(write=False)
        return replace(fields, sections=sections, excitation=self._excitation())

    def _excitation(self):
        return (self.family, self.side, self.mode_id, tuple(self.input_pair_ids or ()),
                self.transition, self.launch_parity)

    def _cached_case(self, fields):
        if self.workspace is None or len(fields.sections) != 3:
            raise ValueError("Укажите Workspace и соберите Profiles из трёх SectionFields")
        snapshot = self.from_case(self.model_path, self.settings(), cores=self.cores, workspace=self.workspace)
        snapshot._check_sections(fields.sections)
        if fields.excitation != snapshot._excitation():
            raise ValueError("Профиль собран с другим выбором поляризации, стороны или мод")
        cache = self.workspace.comsol_results
        location = cache.sbend(snapshot.settings(), file_hash(snapshot.model_path),
                               [section.settings for section in fields.sections])
        checksums = tuple(section.sha256 for section in fields.sections)
        return snapshot, cache, location, checksums

    def prepare_mph(self, fields, folder=None, destination=None):
        if folder is not None:
            if destination is None:
                raise ValueError("Укажите путь для подготовленной MPH")
            self._execute(fields, folder, export=destination)
            return destination
        snapshot, cache, location, checksums = self._cached_case(fields)
        return cache.prepare_sbend(location, checksums, fields.modes,
                                   lambda folder, path: snapshot._execute(fields, folder, export=path))

    def solve(self, fields, folder=None, *, recovery=None):
        if folder is not None:
            if self.workspace is not None and not self.workspace.allow_compute:
                raise PermissionError("Workspace запрещает новый расчёт Frequency Domain")
            return self._execute(fields, folder, recovery=recovery)
        snapshot, cache, location, checksums = self._cached_case(fields)
        return cache.solve_sbend(location, checksums, fields.modes,
                                lambda folder, path: snapshot._execute(fields, folder, recovery=path),
                                allow_compute=self.workspace.allow_compute)

    def _execute(self, fields, folder, *, export=None, recovery=None):
        case = self.settings()
        if fields.sections:
            check_materials(self.model_path, fields.sections[0].template_path)
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        label = f"3D EWFD | {case['name']} | {case['family']} | {case['side']}"
        checkpoint = (checkpoint_path(recovery, fields.sections)
                      if recovery is not None and export is None else None)
        prior_solve_s = checkpoint_time(checkpoint)
        resume = prior_solve_s is not None
        if resume:
            print(f"Повторяю выгрузку из решённой модели: {checkpoint}", flush=True)
            progress_event("checkpoint-ready", path=str(checkpoint), recovered=True)
        with (
            TemporaryDirectory(dir=folder) as temp,
            (open_model(checkpoint, cores=self.cores, label=label) if resume else self.open(label=label)) as (client, model),
        ):
            java = model.java
            component = java.component("comp1")
            solve_s = prior_solve_s
            if not resume:
                study = java.study("std1")
                if list(java.study().tags()) != ["std1"] or list(study.feature().tags()) != ["freq"]:
                    raise ValueError("В модели ожидается только один Frequency Domain")
                configure_geometry(model, case)
                input_modes = _set_ports(java, component, Path(temp), fields)
                _gui_results(java, component, Path(temp), fields, input_modes,
                             case["mesh_scale"] < 1 or case.get("out_of_core", False),
                             coarse_blr=self.coarse_blr, coarse_ooc_mb=self.coarse_ooc_mb,
                             gmres_restart=self.gmres_restart, coarse_solver=self.coarse_solver,
                             direct_solver=self.direct_solver,
                             detailed_log=self.transition is not None or bool(self.direct_solver))
                study.label("Single geometry and localized input mode")
                if export is not None:
                    with atomic_path(export) as temporary:
                        model.save(temporary)
                    return

                start = monotonic()
                solve_study(client, model, str(study.label()), log=folder / "comsol.log", label=label)
                solve_s = monotonic() - start
                print(f"EWFD_SOLVE_FINISHED {solve_s:.1f} s", flush=True)
                progress_event("solve-finished", elapsed=solve_s)
                if checkpoint is not None:
                    try:
                        progress_event("checkpoint-saving")
                        save_checkpoint(checkpoint, model, solve_s)
                        progress_event("checkpoint-ready", path=str(checkpoint), recovered=False)
                    except (OSError, RuntimeError) as error:
                        print(f"Не сохранён контрольный MPH ({error}). Продолжаю выгрузку полей.", flush=True)

            start_export = monotonic()
            progress_event("export-started")
            try:
                values = _sample(java, fields)
                if case.get("spatial"):
                    values.update(sample_transport(java, _geometry_unit(component.geom("geom1")),
                                                   keep_magnetic=self.transition is not None))
                    values.update(output_basis_e=fields.outgoing.electric,
                                  output_basis_h=fields.outgoing.magnetic,
                                  output_beta_rad_m=np.asarray([
                                      2 * np.pi * mode["neff_real"] / (WAVELENGTH_UM * 1e-6)
                                      for mode in fields.modes["outgoing"]
                                  ]))
                if self.transition is not None:
                    params = java.param()
                    references = (0., params.evaluate("z_bend_end")) if self.transition == "input" else (
                        params.evaluate("L_in"), params.evaluate("L_total")
                    )
                    values.update(reference_z_um=np.array(references) * 1e6,
                                  mesh_min_quality=float(component.mesh("mesh1").getMinQuality("tet")))
            except Exception as error:
                if recovery is not None and (checkpoint is None or not checkpoint.with_suffix(".json").is_file()):
                    try:
                        with atomic_path(recovery) as temporary:
                            model.save(temporary)
                    except Exception as save_error:
                        error.add_note(f"Не удалось сохранить контрольный MPH: {save_error}")
                raise
            elements = component.mesh("mesh1").getNumElem()
            export_s = monotonic() - start_export
            return dict(values, elements=int(elements), elapsed_s=solve_s + export_s,
                        solve_s=solve_s, export_s=export_s,
                        dof=int(java.sol("sol1").getSize()[0]))
