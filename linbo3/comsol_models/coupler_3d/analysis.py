"""Numerical observables from straight-coupler power samples."""

from dataclasses import dataclass

import numpy as np

from ...modal_projection import cross_z, modal_amplitudes, reflect_z
from ..coupled.analysis import matched_output_basis


@dataclass(frozen=True)
class OutputPlane:
    """Total complex phasors in the model's Cartesian frame."""

    x_m: np.ndarray
    y_m: np.ndarray
    z_m: float
    direction: int
    electric: np.ndarray
    magnetic: np.ndarray
    poynting_z_w_m2: np.ndarray

    def validate(self):
        for axis in (self.x_m, self.y_m):
            if axis.ndim != 1 or axis.size < 2 or not np.all(np.diff(axis) > 0):
                raise ValueError("Output-plane axes must be increasing 1D grids")
        shape = (3, len(self.y_m), len(self.x_m))
        if (self.electric.shape != shape or self.magnetic.shape != shape
                or self.poynting_z_w_m2.shape != shape[1:] or self.direction not in (-1, 1)):
            raise ValueError("Invalid field shape or axial direction for the output plane")
        if not all(np.isfinite(value).all() for value in (
            self.x_m, self.y_m, self.z_m, self.electric, self.magnetic, self.poynting_z_w_m2,
        )):
            raise ValueError("Output plane contains non-finite coordinates or field samples")
        reconstructed = .5 * cross_z(self.electric, self.magnetic.conj()).real
        if not np.any(self.electric) and not np.any(self.magnetic):
            raise ValueError("No nonzero solved E/H on the selected output plane")
        scale = float(np.max(np.abs(reconstructed)))
        reference = float(np.max(np.abs(self.poynting_z_w_m2)))
        if not np.allclose(reconstructed, self.poynting_z_w_m2,
                           rtol=1e-5, atol=max(scale, reference) * 1e-7):
            raise ValueError("E/H power flux differs from the COMSOL reference on the same grid")


def project_plane(plane, section):
    """Return named modal amplitudes, total flux and residual, forward toward the outlet."""
    plane.validate()
    basis, modes = matched_output_basis(plane.x_m, plane.y_m, section)
    electric, magnetic = plane.electric, plane.magnetic
    if plane.direction == -1:
        electric, magnetic = reflect_z(electric, magnetic)
    amplitudes, flux, residual = basis.project(electric, magnetic)
    return modal_amplitudes(amplitudes, modes), flux, residual


def cross_power_prediction(z_um, split_neff, wavelength_um):
    return np.sin(np.pi * split_neff * np.asarray(z_um) / wavelength_um) ** 2


def power_profile(data, *, split_neff, wavelength_um):
    left, right = data["power_w"].T
    z = data["z_um"]
    return dict(z_um=z, left_w=left, right_w=right, cross_fraction=right / (left + right),
                prediction_2d=cross_power_prediction(z, split_neff, wavelength_um))


def case_metrics(data):
    powers = data["power_w"]
    total = powers.sum(axis=1)
    if not np.isfinite(total).all() or np.min(total) <= 0:
        raise ValueError("Продольный поток должен быть положителен от входа к выходу")
    incoming = int(np.argmin(abs(data["z_um"]-.1)))
    return dict(left_in=float(powers[incoming, 0]/total[incoming]),
                cross_out=float(powers[-1, 1]/total[-1]), power_in_w=float(total[incoming]),
                power_out_w=float(total[-1]), power_drift=float(np.max(abs(total/total[incoming]-1))),
                layers=None, elements=int(data["elements"]), dof=int(data["dof"]),
                elapsed_s=float(data["elapsed_s"]))
