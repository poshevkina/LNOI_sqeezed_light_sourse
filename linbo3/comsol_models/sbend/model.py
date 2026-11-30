"""One full-wave COMSOL solve per geometry and localized input profile."""

from dataclasses import dataclass
from pathlib import Path
import os
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from ...artifacts import atomic_path
from ...comsol_session import open_model, solve_study
from ...mode_classification import read_cross_section
from ..coupled.analysis import ridge_polygons
from ..coupled.model import MODEL_PATH
from .fields import Basis, power, reflect_x
from .sections import (
    FAMILIES, HEIGHT_UM, WAVELENGTH_UM, WIDTH_UM, basis, complex_data, coordinates,
    isolated_mode, pair, sample_axes,
)
from .spatial import sample_transport


@dataclass(frozen=True)
class Profiles:
    x: np.ndarray
    y: np.ndarray
    incoming: Basis
    outgoing: Basis
    weights: np.ndarray
    beta: np.ndarray
    modes: dict


def profiles(sections, cross_width, family, side, mode_id, pair_ids):
    x, y = sample_axes(cross_width)
    area = (x[1] - x[0]) * (y[1] - y[0])
    isolated, wide, narrow = sections
    target = isolated_mode(isolated, family, mode_id, area)
    inputs = pair(wide, family, pair_ids)
    outputs = [mode for polarization in FAMILIES for mode in pair(narrow, polarization)]
    incoming, outgoing = basis(inputs, area), basis(outputs, area)
    target_e, target_h = target.electric, target.magnetic
    if side == "right":
        target_e, target_h = reflect_x(target_e, target_h)
    weights, captured, localized = incoming.launch(target_e, target_h, side)
    if captured < .90 or localized < .90:
        raise ValueError(f"Портовый базис плохо воспроизводит заданное плечо: {captured=:.3f}, {localized=:.3f}")
    beta = 2 * np.pi / (WAVELENGTH_UM * 1e-6) * np.array([item.candidate.neff.real for item in inputs])
    return Profiles(x, y, incoming, outgoing, weights, beta, dict(
        isolated=target.metadata(), incoming=[mode.metadata() for mode in inputs],
        outgoing=[mode.metadata() for mode in outputs], capture_fraction=captured,
        localization_fraction=localized,
    ))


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
    if not np.isclose(half_width * 2e6, 8 + case["g_in"], atol=1e-8, rtol=0):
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
        name = ("even", "odd")[index - 1]
        mode = _interpolation(component, folder, tag, f"Input profile, vector {name}",
                              fields.x, fields.y, electric)
        expressions.append(mode)
        if index == 1:
            port = physics.feature("port1")
            port.active(True)
        else:
            port = physics.feature().create("port2", "Port", 2)
        port.label(f"Wide input, vector {name}")
        port.selection().named("source_face")
        port.set("PortName", str(index))
        port.set("PortType", "UserDefined")
        port.set("PortExcitation", "on")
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


def _gui_results(java, component, folder, fields, input_modes, refined):
    result = java.result()
    study = java.study("std1")
    study.setGenPlots(False)
    study.createAutoSequences("all")
    solution, = [str(tag) for tag in java.sol().tags() if java.sol(tag).isAttached()]
    if refined:
        stationary = java.sol(solution).feature("s1")
        coarse = stationary.feature("i1").feature("mg1").feature("cs").feature("dDef")
        coarse.set("ooc", "on")
        memory_mb = os.environ.get("LNOI_COMSOL_OOC_MEMORY_MB")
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
    input_amp, input_flux, input_residual = fields.incoming.project(*np.split(data[0], 2))
    output_amp, output_flux, output_residual = fields.outgoing.project(*np.split(data[1], 2))
    incoming_e = np.einsum("m,mcyx->cyx", input_amp[0], fields.incoming.electric)
    incoming_h = np.einsum("m,mcyx->cyx", input_amp[0], fields.incoming.magnetic)
    left = fields.x < 0
    input_left = power(incoming_e[..., left], incoming_h[..., left], fields.incoming.area)
    input_forward = power(incoming_e, incoming_h, fields.incoming.area)

    gui = java.result().numerical().create("sbguicheck", "Global")
    gui.set("data", "sbsolution")
    gui.set("expr", [f"comp1.sbamp{index}" for index in range(output_amp.size)])
    gui_amp = complex_data(gui)[:, 0, 0].reshape(output_amp.shape)
    return dict(x_um=fields.x * 1e6, y_um=fields.y * 1e6, z_um=z * 1e6,
                electric=data[:, :3], magnetic=data[:, 3:], input_amplitudes=input_amp,
                expected_input=fields.weights * np.exp(-1j * fields.beta * z[0]),
                input_flux_w=input_flux, input_residual_w=input_residual,
                input_left_fraction=input_left / input_forward,
                amplitudes=output_amp, gui_amplitudes=gui_amp, modal_power_w=abs(output_amp)**2,
                total_flux_w=output_flux, residual_flux_w=output_residual,
                phase_rad=np.angle(output_amp[0, 1::2] * output_amp[0, ::2].conj()))


def configure_geometry(model, case):
    java = model.java
    for key in ("g_in", "g_out", "R1", "R2", "L_in", "L_out"):
        model.parameter(key, f"{case[key]:.16g}[um]")
    if case["mesh_scale"] != 1:
        model.parameter("h_mesh_bulk", f"{.42 * case['mesh_scale']:.16g}[um]")
        model.parameter("h_mesh_ln", f"{.22 * case['mesh_scale']:.16g}[um]")
    if "ln_hmax_um" in case:
        model.parameter("h_mesh_ln", f"{case['ln_hmax_um']:.16g}[um]")
    _check_geometry(java, java.component("comp1"), case)


def execute(source, case, fields, folder, *, cores, export=None, recovery=None):
    label = f"3D EWFD | {case['name']} | {case['family']} | {case['side']}"
    with (
        TemporaryDirectory(dir=folder) as temp,
        open_model(source, cores=cores, label=label) as (client, model),
    ):
        java = model.java
        component = java.component("comp1")
        study = java.study("std1")
        if list(java.study().tags()) != ["std1"] or list(study.feature().tags()) != ["freq"]:
            raise ValueError("В модели ожидается только один Frequency Domain")
        configure_geometry(model, case)
        input_modes = _set_ports(java, component, Path(temp), fields)
        _gui_results(java, component, Path(temp), fields, input_modes,
                     case["mesh_scale"] < 1 or case.get("out_of_core", False))
        study.label("Single geometry and localized input mode")
        if export is not None:
            with atomic_path(export) as temporary:
                model.save(temporary)
            return

        start = monotonic()
        solve_study(client, model, str(study.label()), log=folder / "comsol.log", label=label)
        try:
            values = _sample(java, fields)
            if case.get("spatial"):
                values.update(sample_transport(java, _geometry_unit(component.geom("geom1"))))
                values.update(output_basis_e=fields.outgoing.electric,
                              output_basis_h=fields.outgoing.magnetic,
                              output_beta_rad_m=np.asarray([
                                  2 * np.pi * mode["neff_real"] / (WAVELENGTH_UM * 1e-6)
                                  for mode in fields.modes["outgoing"]
                              ]))
        except Exception as error:
            if recovery is not None:
                try:
                    with atomic_path(recovery) as temporary:
                        model.save(temporary)
                except Exception as save_error:
                    error.add_note(f"Не удалось сохранить контрольный MPH: {save_error}")
            raise
        elements = component.mesh("mesh1").getNumElem()
        return dict(values, elements=int(elements), elapsed_s=monotonic() - start,
                    dof=int(java.sol("sol1").getSize()[0]))
