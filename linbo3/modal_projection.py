"""Power overlaps for phasors with exp(i*omega*t - i*beta*z)."""

from dataclasses import dataclass, replace

import numpy as np


FAMILIES = ("quasi-TE", "quasi-TM")


def cross_z(electric, magnetic):
    return electric[..., 0, :, :] * magnetic[..., 1, :, :] - (
        electric[..., 1, :, :] * magnetic[..., 0, :, :]
    )


def power(electric, magnetic, area):
    return .5 * area * cross_z(electric, magnetic.conj()).real.sum(axis=(-2, -1))


def reflect_x(electric, magnetic):
    axial = np.array([1, -1, -1])[:, None, None]
    return -axial * electric[..., ::-1], axial * magnetic[..., ::-1]


def reflect_z(electric, magnetic):
    polar = np.array([1, 1, -1])[:, None, None]
    return polar * electric, -polar * magnetic


def parity_power(electric, magnetic, area):
    reflected_e, reflected_h = reflect_x(electric, magnetic)
    return tuple(float(power((electric + parity * reflected_e) / 2,
                             (magnetic + parity * reflected_h) / 2, area))
                 for parity in (1, -1))


def overlap(electric, magnetic, test_e, test_h, area):
    """Hermitian power product, linear in the first field pair."""
    terms = cross_z(electric, test_h.conj()) + cross_z(test_e.conj(), magnetic)
    return .25 * area * terms.sum(axis=(-2, -1))


def matrix(electric, magnetic, test_e, test_h, area):
    return overlap(electric[None], magnetic[None], test_e[:, None], test_h[:, None], area)


@dataclass(frozen=True)
class Basis:
    electric: np.ndarray
    magnetic: np.ndarray
    area: float

    @classmethod
    def normalized(cls, electric, magnetic, area):
        watts = power(electric, magnetic, area)
        if not np.isfinite(watts).all() or np.any(watts <= 0):
            raise ValueError("Ожидались конечные моды с положительной мощностью вдоль +z")
        scale = np.sqrt(watts)[:, None, None, None]
        return cls(electric / scale, magnetic / scale, area)

    @property
    def gram(self):
        return matrix(self.electric, self.magnetic, self.electric, self.magnetic, self.area)

    def launch(self, electric, magnetic, side):
        target = overlap(electric, magnetic, self.electric, self.magnetic, self.area)
        weights = np.linalg.solve(self.gram, target)
        captured = float(np.vdot(weights, self.gram @ weights).real)
        reference = float(power(electric, magnetic, self.area))
        if not (reference > 0 and captured > 0):
            raise ValueError("Не удалось согласовать профиль одиночного плеча с входными модами")
        weights /= np.sqrt(captured)
        launch_e = np.einsum("m,mcyx->cyx", weights, self.electric)
        launch_h = np.einsum("m,mcyx->cyx", weights, self.magnetic)
        middle = launch_e.shape[-1] // 2
        columns = slice(0, middle) if side == "left" else slice(middle, None)
        return weights, captured / reference, float(power(
            launch_e[..., columns], launch_h[..., columns], self.area
        ))

    @property
    def directional_fields(self):
        # z reflection reverses propagation. E is polar and H is axial.
        reverse_e, reverse_h = reflect_z(self.electric, self.magnetic)
        return np.concatenate((self.electric, reverse_e)), np.concatenate((self.magnetic, reverse_h))

    @property
    def directional(self):
        electric, magnetic = self.directional_fields
        return electric, magnetic, matrix(electric, magnetic, electric, magnetic, self.area)

    def project(self, electric, magnetic):
        all_e, all_h, gram = self.directional
        if np.linalg.cond(gram) > 100:
            raise ValueError("Выходной модовый базис плохо обусловлен")
        amps = np.linalg.solve(gram, overlap(electric, magnetic, all_e, all_h, self.area))
        reconstructed = np.einsum("m,mcyx->cyx", amps, all_e)
        reconstructed_h = np.einsum("m,mcyx->cyx", amps, all_h)
        total = float(power(electric, magnetic, self.area))
        return amps.reshape(2, -1), total, total - float(
            power(reconstructed, reconstructed_h, self.area)
        )


def modal_amplitudes(amplitudes, modes):
    """Name the four output components using polarization and vector parity."""
    modes = tuple(modes)
    if any(not np.isfinite(mode["vector_parity"]) or mode["vector_parity"] == 0 for mode in modes):
        raise ValueError("Each output mode needs a defined vector parity")
    labels = [(mode["family"], "symmetric" if mode["vector_parity"] > 0 else "antisymmetric")
              for mode in modes]
    required = {(family, symmetry) for family in FAMILIES for symmetry in ("symmetric", "antisymmetric")}
    amplitudes = np.asarray(amplitudes)
    if len(labels) != 4 or set(labels) != required or amplitudes.shape != (2, 4):
        raise ValueError("Expected one symmetric and one antisymmetric output mode per polarization")
    return {direction: dict(zip(labels, values, strict=True))
            for direction, values in zip(("forward", "backward"), amplitudes, strict=True)}


def project_output(electric, magnetic, basis, modes):
    """Decompose complex output E/H sampled on the same grid as the four basis modes."""
    if np.shape(electric) != basis.electric.shape[1:] or np.shape(magnetic) != basis.magnetic.shape[1:]:
        raise ValueError("Output E/H and basis must use the same transverse grid")
    amplitudes, _, _ = basis.project(electric, magnetic)
    return modal_amplitudes(amplitudes, modes)


@dataclass(frozen=True)
class OutputModes:
    x_um: np.ndarray
    y_um: np.ndarray
    z_um: float
    amplitudes: np.ndarray
    beta_rad_m: np.ndarray
    incident_phase_rad: float
    basis: Basis
    modes: tuple

    @classmethod
    def from_arrays(cls, arrays, modes):
        x, y = (arrays[key] for key in ("x_um", "y_um"))
        area = float((x[1] - x[0]) * (y[1] - y[0])) * 1e-12
        basis = Basis(arrays["output_basis_e"], arrays["output_basis_h"], area)
        phase = np.angle(np.vdot(arrays["expected_input"], arrays["input_amplitudes"][0]))
        return cls(x, y, float(arrays["z_um"][-1]), arrays["amplitudes"],
                   arrays["output_beta_rad_m"], float(phase), basis, tuple(modes))

    def coefficients(self, family, *, direction="forward"):
        """Return the two complex coefficients in vector-even, vector-odd order."""
        if direction not in ("forward", "backward"):
            raise ValueError("direction должен быть forward или backward")
        indices = sorted((i for i, mode in enumerate(self.modes) if mode["family"] == family),
                         key=lambda i: -self.modes[i]["vector_parity"])
        if len(indices) != 2:
            raise ValueError(f"Не найдена пара супермод {family}")
        return self.amplitudes[int(direction == "backward"), indices]

    def reconstruct(self, *, direction=None, parity=None):
        """Return coherent E, H on the stored grid, optionally selecting one subspace."""
        if direction not in (None, "forward", "backward") or parity not in (None, "even", "odd"):
            raise ValueError("Укажи направление forward/backward и чётность even/odd")
        electric, magnetic = self.basis.directional_fields
        mask = np.ones(self.amplitudes.shape, dtype=bool)
        if direction == "forward":
            mask[1] = False
        elif direction == "backward":
            mask[0] = False
        if parity is not None:
            mask[:, [((mode["vector_parity"] > 0) != (parity == "even")) for mode in self.modes]] = False
        weights = np.where(mask, self.amplitudes, 0).ravel()
        return tuple(np.einsum("m,mcyx->cyx", weights, field) for field in (electric, magnetic))

    def at_offset(self, dz_um):
        """Move the reference within the same uniform lead using exp(-i*beta*z)."""
        signs = np.array([1., -1.])[:, None]
        phase = np.exp(-1j * signs * self.beta_rad_m * (dz_um * 1e-6))
        return replace(self, z_um=self.z_um + dz_um, amplitudes=self.amplitudes * phase)

    def referenced_to_incident(self):
        """Remove the measured overall launch phase, preserving all relative phases."""
        rotation = np.exp(-1j * self.incident_phase_rad)
        return replace(self, incident_phase_rad=0., amplitudes=self.amplitudes * rotation)
