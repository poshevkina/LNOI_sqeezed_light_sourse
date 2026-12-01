"""COMSOL configuration and sectional flux extraction for the straight coupler."""

from uuid import uuid4

import numpy as np

from ..paths import MATERIALS_DIR
from .analysis import OutputPlane


PORTS = ("port1", "port2", "port3", "port4")
SILICA = MATERIALS_DIR / "n_SiO2.txt"
LENGTH_UM = 200.
SLICE_UM = np.array([0.1, 50., 100., 150., 199.9])
AXIAL_UM = np.unique(np.r_[SLICE_UM, np.arange(0., LENGTH_UM+1, 2.)])
FIELD_SHAPE = (152, 125)  # Reference quadrature for reported power.
MAP_SHAPE = (256, 200)
SAMPLE_BATCH_POINTS = 150_000


def _select_solution(interpolation, solution_number, outer_solution_number):
    from jpype import JArray, JInt

    interpolation.set("solnum", JArray(JInt)([solution_number]))
    if outer_solution_number is not None:
        interpolation.set("outersolnum", JInt(outer_solution_number))


def read_output_plane(java, x_m, y_m, *, dataset, solution_number, outer_solution_number,
                      distance_um, electric_expr, magnetic_expr, flux_expr, wavelength_um,
                      geometry_um, silica_index):
    """Evaluate the selected solved 3D dataset without changing studies or geometry."""
    if not np.isfinite(distance_um) or not 0 < distance_um < LENGTH_UM:
        raise ValueError(f"Choose a plane strictly inside the coupler (0 < distance < {LENGTH_UM:g} um)")
    if (type(solution_number) is not int or solution_number < 1
            or outer_solution_number is not None
            and (type(outer_solution_number) is not int or outer_solution_number < 1)):
        raise ValueError("COMSOL solution indices must be positive integers")
    results = java.result()
    if dataset not in results.dataset().tags():
        raise ValueError(f"COMSOL dataset not found: {dataset}")
    chosen = results.dataset(dataset)
    if str(chosen.getType()) != "Solution":
        raise ValueError("Select a populated 3D Solution dataset in the solved MPH")
    solution = java.sol(str(chosen.getString("solution")))
    if solution.isEmpty() or not solution.isAttached() or str(solution.study()) != "std4":
        raise ValueError("Select the stored solution of the straight coupler's Frequency Domain study (std4)")
    component = java.component("comp2")
    geometry = component.geom("geom2")
    if str(geometry.lengthUnit()) != "m":
        raise ValueError("The straight-coupler exporter requires the original geometry unit m")
    inlet, outlet = _planes(geometry, component.physics("ewbe"))
    direction = 1 if outlet > inlet else -1
    z_m = inlet + direction * distance_um * 1e-6
    xy = np.stack(np.meshgrid(x_m, y_m)).reshape(2, -1)
    coordinates = np.vstack((xy, np.full(xy.shape[1], z_m)))
    tag = "lnoiout" + uuid4().hex[:12]
    features = results.numerical()
    interpolation = features.create(tag, "Interp")
    try:
        interpolation.set("data", dataset)
        interpolation.set("expr", [*electric_expr, *magnetic_expr, flux_expr, "freq", "n_SiO2(lbd)", *geometry_um])
        interpolation.set("unit", ["V/m"] * 3 + ["A/m"] * 3 + ["W/m^2", "Hz", "1"] + ["um"] * len(geometry_um))
        interpolation.set("ext", 0.)
        interpolation.set("matherr", "on")
        _select_solution(interpolation, solution_number, outer_solution_number)
        interpolation.setInterpolationCoordinates(coordinates.tolist())
        samples = np.array(interpolation.getData(), dtype=complex)
        if samples.shape != (9 + len(geometry_um), 1, xy.shape[1]):
            raise ValueError("Expected exactly one Frequency Domain solution on the specified 3D plane")
        if interpolation.isComplex():
            samples.imag = np.asarray(interpolation.getImagData())
    finally:
        features.remove(tag)
    samples = samples[:, 0]
    if not np.allclose(samples[7], 299792458. / (wavelength_um * 1e-6), rtol=1e-8, atol=0.):
        raise ValueError("The selected Frequency Domain solution uses a different wavelength")
    if not np.allclose(samples[8], silica_index, rtol=0., atol=1e-6):
        raise ValueError("The selected solution uses a different SiO2 index from the output basis")
    for name, actual in zip(geometry_um, samples[9:], strict=True):
        if not np.allclose(actual, geometry_um[name], rtol=0., atol=1e-9):
            raise ValueError(f"The selected solution uses a different {name}")
    electric, magnetic, flux = np.split(samples[:7].reshape(7, len(y_m), len(x_m)), (3, 6))
    if np.any(flux.imag):
        raise ValueError("The reference power flux must be real")
    plane = OutputPlane(x_m, y_m, z_m, direction, electric, magnetic, flux[0].real)
    plane.validate()
    return plane


def _planes(geometry, physics):
    vertices = np.asarray(geometry.getVertexCoord())
    planes = []
    for tag in PORTS:
        entities = physics.feature(tag).selection().entities(2)
        indices = [int(v)-1 for entity in entities for v in geometry.getAdj(2, 0, entity)]
        levels = vertices[2, indices]
        if not levels.size or np.ptp(levels) > 1e-10:
            raise ValueError(f"{tag}: порт не расположен в одной плоскости z")
        planes.append(float(levels[0]))
    if not np.allclose(planes[:2], planes[0], atol=1e-10, rtol=0) or not np.allclose(
            planes[2:], planes[2], atol=1e-10, rtol=0):
        raise ValueError("Обе супермоды должны лежать на одной плоскости каждого торца")
    if not np.isclose(abs(planes[2]-planes[0]), LENGTH_UM * 1e-6, atol=1e-10, rtol=0):
        raise ValueError(f"Неверные координаты входа и выхода: {planes}")
    return planes[0], planes[2]



def _data(java, solution, expression):
    result = java.result()
    dataset = result.dataset().create("linbo3data", "Solution")
    dataset.set("solution", solution)
    interp = result.numerical().create("linbo3slice", "Interp")
    interp.set("data", "linbo3data")
    interp.set("expr", expression)
    return interp


def _sample_grid(bounds, shape):
    x, y = [lo + (np.arange(n) + .5) * (hi-lo) / n
            for (lo, hi), n in zip(bounds[:2], shape, strict=True)]
    return x, y, np.stack(np.meshgrid(x, y)).reshape(2, -1)


def _extract(java, solution, bounds, inlet, direction):
    intensity = "+".join(f"abs(ewbe.E{axis})^2" for axis in "xyz")
    interp = _data(java, solution, [intensity, "ewbe.Poavz"])
    x, y, map_xy = _sample_grid(bounds, MAP_SHAPE)
    flux_x, flux_y, flux_xy = _sample_grid(bounds, FIELD_SHAPE)
    xy = np.concatenate((map_xy, flux_xy), axis=1)
    map_points = map_xy.shape[1]
    area = (flux_x[1]-flux_x[0]) * (flux_y[1]-flux_y[0])
    volume = np.empty((len(AXIAL_UM), len(y), len(x)), dtype=np.float32)
    poynting = np.empty_like(volume)
    power = np.empty((len(AXIAL_UM), 2))
    planes_per_batch = max(1, SAMPLE_BATCH_POINTS // xy.shape[1])
    for start in range(0, len(AXIAL_UM), planes_per_batch):
        batch = slice(start, start + planes_per_batch)
        z = inlet + direction * AXIAL_UM[batch] * 1e-6
        coords = np.vstack([np.tile(xy, len(z)), np.repeat(z, xy.shape[1])])
        interp.setInterpolationCoordinates(coords.tolist())
        data = np.asarray(interp.getData())[:, 0].reshape(2, len(z), xy.shape[1])
        if not np.isfinite(data).all():
            raise RuntimeError("В выборке 3D-поля есть точки вне расчётной области или пропуски")
        volume[batch] = data[0, :, :map_points].reshape(len(z), len(y), len(x))
        poynting[batch] = direction * data[1, :, :map_points].reshape(len(z), len(y), len(x))
        forward = direction * data[1, :, map_points:].reshape(len(z), len(flux_y), len(flux_x))
        power[batch, 0] = forward[:, :, flux_x < 0].sum(axis=(1, 2)) * area
        power[batch, 1] = forward[:, :, flux_x > 0].sum(axis=(1, 2)) * area

    return dict(x_um=x*1e6, y_um=y*1e6, z_um=AXIAL_UM, slice_um=SLICE_UM,
                power_w=power, electric_squared=volume[np.isin(AXIAL_UM, SLICE_UM)],
                electric_squared_volume=volume, longitudinal_flux_w_m2=poynting,
                inlet_z_um=np.array(inlet*1e6), direction=np.array(direction))
