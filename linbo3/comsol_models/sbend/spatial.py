"""Sample power transport in a fixed physical window inside the PML."""

import numpy as np
from scipy.integrate import cumulative_trapezoid

from .sections import complex_data, coordinates


MAP_GRID = (144, 100)
STATIONS = 91
INSET_UM = .03
SPATIAL_VERSION = 1
WALL_NAMES = ("left", "right", "bottom", "top")


def centerlines(z_um, parameters):
    """Ridge centers at constant z, from the two exact circular arcs."""
    g_in, g_out, r1, r2, lead, _ = parameters
    direction = np.sign(g_in - g_out)
    angle = 2 * np.arcsin(np.sqrt(abs(g_in - g_out) / (4 * (r1 + r2))))
    join = lead + r1 * np.sin(angle)
    end = lead + (r1 + r2) * np.sin(angle)
    def offset(distance, radius):
        sine = np.clip(distance / radius, 0., np.sin(angle))
        return radius * sine**2 / (1. + np.sqrt(1. - sine**2))
    gap = np.where(z_um <= join, g_in - direction * 2 * offset(z_um - lead, r1),
                   g_out + direction * 2 * offset(end - z_um, r2))
    return (gap + .5) / 2, np.array([lead, join, end])


def poynting(electric, magnetic):
    """Signed cycle-averaged flux density in the order x, y, z."""
    return .5 * np.cross(electric, magnetic.conj(), axisa=0, axisb=0, axisc=0).real


def transport(z_um, flux, dx_um, dy_um, wall_flux):
    """Longitudinal power, cumulative outward wall flux and closure error."""
    area = dx_um * dy_um * 1e-12
    power = flux.sum(axis=(1, 2), dtype=float) * area
    outward = cumulative_trapezoid(wall_flux, z_um, axis=-1, initial=0)
    return power, outward, power[0] - power - outward.sum(axis=0)


def sample_transport(java, geometry_scale, *, keep_magnetic=False):
    params = java.param()
    cross_width = params.evaluate("physical_width") * 1e6
    cross_height = 2 * params.evaluate("physical_half_height") * 1e6
    final = params.evaluate("L_total") * 1e6
    output = params.evaluate("z_sample") * 1e6
    values = np.array([params.evaluate(name) * 1e6 for name in
                       ("g_in", "g_out", "R1", "R2", "L_in", "L_out")])
    _, landmarks = centerlines(np.array([0.]), values)
    entrance = min(values[4] / 4, .1)
    exit_plane = final - min(values[5] / 4, .1)
    z = np.unique(np.r_[np.linspace(entrance, exit_plane, STATIONS), landmarks, output])
    # The physical side walls are inset from the start of the coordinate stretch.
    limits = np.array([cross_width, cross_height]) / 2 - INSET_UM
    dx, dy = 2 * limits / MAP_GRID
    x, y = [(np.arange(n) + .5) * step - limit
            for step, limit, n in zip((dx, dy), limits, MAP_GRID, strict=True)]
    xy = coordinates(x, y)
    wall_xy = (
        np.array([np.full_like(y, -limits[0]), y]),
        np.array([np.full_like(y, limits[0]), y]),
        np.array([x, np.full_like(x, -limits[1])]),
        np.array([x, np.full_like(x, limits[1])]),
    )
    xy_all = np.concatenate((xy, *wall_xy), axis=1)
    ends = np.cumsum([xy.shape[1], *(item.shape[1] for item in wall_xy)])
    interp = java.result().numerical().create("sbspatial", "Interp")
    interp.set("data", "sbsolution")
    interp.set("expr", [f"comp1.E{axis}" for axis in "xyz"] + [f"comp1.sbh{axis}" for axis in "xyz"])
    shape = (len(z), len(y), len(x))
    intensity = np.empty(shape, dtype=np.float32)
    magnetic_intensity = np.empty(shape, dtype=np.float32) if keep_magnetic else None
    flux = np.empty((3, *shape), dtype=np.float32)
    walls = np.empty((4, len(z)), dtype=float)
    for first in range(0, len(z), 5):
        batch = slice(first, first + 5)
        count = len(z[batch])
        points = np.vstack((np.tile(xy_all, count), np.repeat(z[batch], xy_all.shape[1])))
        interp.setInterpolationCoordinates((points * (1e-6 / geometry_scale)).tolist())
        data = complex_data(interp)[:, 0].reshape(6, count, xy_all.shape[1])
        if not np.isfinite(data).all():
            raise RuntimeError("Пропуски в полях контрольного окна EWFD")
        electric, magnetic = np.split(data, 2)
        sx, sy, sz = poynting(electric, magnetic)
        intensity[batch] = np.sum(abs(electric[..., :ends[0]])**2, axis=0).reshape(count, *shape[1:])
        if magnetic_intensity is not None:
            magnetic_intensity[batch] = np.sum(abs(magnetic[..., :ends[0]])**2, axis=0).reshape(count, *shape[1:])
        flux[:, batch] = np.array([sx[:, :ends[0]], sy[:, :ends[0]], sz[:, :ends[0]]]).reshape(
            3, count, *shape[1:]
        )
        for index, (component, sign, length) in enumerate(zip((sx, sx, sy, sy), (-1, 1, -1, 1),
                                                               (dy, dy, dx, dx), strict=True)):
            walls[index, batch] = sign * component[:, ends[index]:ends[index + 1]].sum(axis=1) * length * 1e-12
    power, wall_integral, closure = transport(z, flux[2], dx, dy, walls)
    centers, _ = centerlines(z, values)
    result = dict(
        map_x_um=x, map_y_um=y, map_z_um=z, ridge_center_um=centers, arc_limits_um=landmarks,
        map_e2=intensity, map_s_w_m2=flux, window_power_w=power, wall_w_per_um=walls,
        wall_cumulative_w=wall_integral, window_closure_w=closure,
    )
    if magnetic_intensity is not None:
        result["map_h2"] = magnetic_intensity
    return result
