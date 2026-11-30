"""COMSOL configuration and sectional flux extraction for the straight coupler."""

from pathlib import Path

import numpy as np

from ..paths import MATERIALS_DIR
from .ports import PORTS


SILICA = MATERIALS_DIR / "n_SiO2.txt"
LENGTH_UM = 200.
SLICE_UM = np.array([0.1, 50., 100., 150., 199.9])
AXIAL_UM = np.unique(np.r_[SLICE_UM, np.arange(0., LENGTH_UM+1, 2.)])
FIELD_SHAPE = (152, 125)  # Reference quadrature for reported power.
MAP_SHAPE = (256, 200)
SAMPLE_BATCH_POINTS = 150_000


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


