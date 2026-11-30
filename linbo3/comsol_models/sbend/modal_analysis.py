"""Mode selection, coherent excitation and complex E/H projection for a coupler."""

from dataclasses import dataclass

import numpy as np

from ..coupled.analysis import IMAG_LIMIT, RIDGE_LIMIT, basis, output_basis, paired_modes
from ...modal_projection import Basis, FAMILIES, power, reflect_x


WAVELENGTH_UM = 1.55
HEIGHT_UM = 5.
GRID = (240, 200)


def sample_axes(width_um, grid=GRID):
    return tuple(
        ((np.arange(n) + .5) / n - .5) * width * 1e-6
        for n, width in zip(grid, (width_um, HEIGHT_UM), strict=True)
    )


def coordinates(x, y):
    return np.stack(np.meshgrid(x, y)).reshape(2, -1)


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


@dataclass(frozen=True)
class Profiles:
    x: np.ndarray
    y: np.ndarray
    incoming: Basis
    outgoing: Basis
    weights: np.ndarray
    beta: np.ndarray
    modes: dict
    sections: tuple = ()
    excitation: tuple = ()


def profiles(sections, cross_width, family, side, mode_id, pair_ids):
    x, y = sample_axes(cross_width)
    area = (x[1] - x[0]) * (y[1] - y[0])
    isolated, wide, narrow = sections
    target = isolated_mode(isolated, family, mode_id, area)
    inputs = paired_modes(wide, family, pair_ids)
    incoming = basis(inputs, area)
    outgoing, output_modes = output_basis(narrow, area)
    target_e, target_h = target.electric, target.magnetic
    if side == "right":
        target_e, target_h = reflect_x(target_e, target_h)
    weights, captured, localized = incoming.launch(target_e, target_h, side)
    if captured < .90 or localized < .90:
        raise ValueError(f"Портовый базис плохо воспроизводит заданное плечо: {captured=:.3f}, {localized=:.3f}")
    beta = 2 * np.pi / (WAVELENGTH_UM * 1e-6) * np.array([item.candidate.neff.real for item in inputs])
    return Profiles(x, y, incoming, outgoing, weights, beta, dict(
        isolated=target.metadata(), incoming=[mode.metadata() for mode in inputs],
        outgoing=output_modes, capture_fraction=captured,
        localization_fraction=localized,
    ))



def project_sections(electric, magnetic, z_m, fields):
    """Project matched input/output E/H on their respective directional bases."""
    input_amp, input_flux, input_residual = fields.incoming.project(electric[0], magnetic[0])
    output_amp, output_flux, output_residual = fields.outgoing.project(electric[1], magnetic[1])
    incoming_e = np.einsum("m,mcyx->cyx", input_amp[0], fields.incoming.electric)
    incoming_h = np.einsum("m,mcyx->cyx", input_amp[0], fields.incoming.magnetic)
    left = fields.x < 0
    input_left = power(incoming_e[..., left], incoming_h[..., left], fields.incoming.area)
    input_forward = power(incoming_e, incoming_h, fields.incoming.area)
    return dict(input_amplitudes=input_amp,
                expected_input=fields.weights * np.exp(-1j * fields.beta * z_m[0]),
                input_flux_w=input_flux, input_residual_w=input_residual,
                input_left_fraction=input_left / input_forward,
                amplitudes=output_amp, modal_power_w=abs(output_amp)**2,
                total_flux_w=output_flux, residual_flux_w=output_residual,
                phase_rad=np.angle(output_amp[0, 1::2] * output_amp[0, ::2].conj()))
