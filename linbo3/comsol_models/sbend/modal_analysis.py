"""Mode selection, coherent excitation and complex E/H projection for a coupler."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh

from ..coupled.analysis import (IMAG_LIMIT, PARITY_LIMIT, RIDGE_LIMIT, basis, output_basis,
                                paired_modes, select_pair)
from ...modal_projection import Basis, FAMILIES, matrix, power, reflect_x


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


def modal_beta(modes):
    indices = np.array([complex(mode["neff_real"], mode["neff_imag"]) for mode in modes])
    return 2 * np.pi * indices / (WAVELENGTH_UM * 1e-6)


def wide_port_basis(modes, x, area):
    """Resolve parity inside a confirmed nearly degenerate wide pair, if needed."""
    electric, magnetic, info = [], [], []
    for family in FAMILIES:
        candidates, status = select_pair([mode.candidate for mode in modes.values()], family)
        if status not in ("paired", "degenerate_subspace"):
            raise ValueError(f"Широкий порт, {family}: {status}")
        selected = [modes[item.solution] for item in candidates]
        pair = basis(selected, area)
        if status == "paired":
            electric.extend(pair.electric)
            magnetic.extend(pair.magnetic)
            info.extend(mode.metadata() for mode in selected)
            continue
        e, h = pair.electric, pair.magnetic
        reflection = matrix(*reflect_x(e, h), e, h, area)
        parity, coefficients = eigh((reflection + reflection.conj().T) / 2, pair.gram)
        if parity[0] > -PARITY_LIMIT or parity[1] < PARITY_LIMIT:
            raise ValueError(f"Не удалось выделить чётность в вырожденном подпространстве {family}")
        neff = [item.neff for item in candidates]
        ids = [item.key for item in candidates]
        for value, weights in zip(parity[::-1], coefficients.T[::-1], strict=True):
            mixed_e = np.einsum("m,mcyx->cyx", weights, e)
            mixed_h = np.einsum("m,mcyx->cyx", weights, h)
            dominant = mixed_e[FAMILIES.index(family)][..., x < 0].ravel()
            phase = np.exp(-1j*np.angle(dominant[np.argmax(abs(dominant))]))
            mixed_neff = np.average(neff, weights=abs(weights)**2)
            electric.append(mixed_e * phase)
            magnetic.append(mixed_h * phase)
            info.append(dict(id="+".join(ids), family=family, vector_parity=float(value),
                             component_phase_cos=float(np.sign(value) * (-1 if family == "quasi-TE" else 1)),
                             neff_real=float(mixed_neff.real), neff_imag=float(mixed_neff.imag),
                             parity_from="degenerate_subspace", neff_pair_span=float(abs(neff[0]-neff[1]))))
    return Basis.normalized(np.array(electric), np.array(magnetic), area), info


def transition_profiles(sections, cross_width, family, side, direction, parity):
    """Use the same four eigenmodes at each port for every matrix column."""
    x, y = sample_axes(cross_width)
    area = (x[1] - x[0]) * (y[1] - y[0])
    isolated, wide, narrow = sections
    wide_basis, wide_modes = wide_port_basis(wide, x, area)
    narrow_basis, narrow_modes = output_basis(narrow, area)
    if direction == "input":
        target = isolated_mode(isolated, family, None, area)
        electric, magnetic = (target.electric, target.magnetic) if side == "left" else reflect_x(
            target.electric, target.magnetic
        )
        # The localized excitation must not contain the other polarization.
        indices = [index for index, mode in enumerate(wide_modes) if mode["family"] == family]
        family_basis = Basis(wide_basis.electric[indices], wide_basis.magnetic[indices], area)
        weights = np.zeros(4, dtype=complex)
        weights[indices], capture, localization = family_basis.launch(electric, magnetic, side)
        if min(capture, localization) < .90:
            raise ValueError(f"Не удалось локализовать возбуждение {family} {side}: {capture=:.3f}, {localization=:.3f}")
        info = dict(isolated=target.metadata(), capture_fraction=capture, localization_fraction=localization)
        incoming, outgoing, modes_in, modes_out = wide_basis, narrow_basis, wide_modes, narrow_modes
    else:
        weights = np.array([mode["family"] == family and (parity is None or np.sign(mode["vector_parity"]) == parity)
                            for mode in narrow_modes], dtype=complex)
        if np.count_nonzero(weights) != (2 if parity is None else 1):
            raise ValueError(f"Не найдены запрошенные супермоды {family}, чётность {parity}")
        weights /= np.sqrt(np.vdot(weights, narrow_basis.gram @ weights).real)
        info = dict(launch_family=family, launch_parity=parity)
        incoming, outgoing, modes_in, modes_out = narrow_basis, wide_basis, narrow_modes, wide_modes
    return Profiles(x, y, incoming, outgoing, weights, modal_beta(modes_in).real,
                    dict(info, incoming=modes_in, outgoing=modes_out))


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
