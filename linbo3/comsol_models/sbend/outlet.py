"""Complex modal output at the reference plane in the narrow straight lead."""

from dataclasses import dataclass, replace
from hashlib import file_digest
from pathlib import Path

import numpy as np

from ...artifacts import read_json
from .fields import Basis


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


def load_output(path):
    """Read a spatial S-bend case by directory or NPZ path, without COMSOL."""
    path = Path(path)
    if path.suffix != ".npz":
        path /= "sections.npz"
    metadata = read_json(path.with_name("settings.json"))
    with path.open("rb") as stream:
        if metadata["sha256"] != file_digest(stream, "sha256").hexdigest():
            raise ValueError(f"Контрольная сумма результата отличается от манифеста: {path}")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as arrays:
            if "output_basis_e" not in arrays:
                raise ValueError("В архиве отсутствует выходной базис. Нужен прогон с опцией spatial.")
            return OutputModes.from_arrays(arrays, metadata["modes"]["outgoing"])
