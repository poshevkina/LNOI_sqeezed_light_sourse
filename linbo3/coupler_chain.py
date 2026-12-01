"""Coherent assembly of two measured transitions and a uniform four-mode lead."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks

from .modal_projection import matrix


ARM_LABELS = ("TE left", "TE right", "TM left", "TM right")
MODE_LABELS = ("TE even", "TE odd", "TM even", "TM odd")


def translate(amplitudes, beta, distance_um):
    """Shift +z / -z amplitudes within one uniform guide, exp(+i omega t)."""
    return amplitudes * np.exp(-1j * np.array([[1], [-1]]) * beta * (distance_um * 1e-6))


def fitted_matrix(drives, response):
    if not np.isfinite(drives).all() or np.linalg.cond(drives) > 20:
        raise ValueError("Измеренные возбуждения не покрывают модовый базис")
    return np.linalg.solve(drives.T, response.T).T


def reciprocity_metric(basis):
    """Lorentz bilinear pairing of +z modes with their -z counterparts."""
    e, h = basis.electric, basis.magnetic
    return matrix(e, h, e.conj(), h.conj(), basis.area)


def half_grams(basis, x):
    grams = []
    for mask in (x < 0, x >= 0):
        e, h = basis.electric[..., mask], basis.magnetic[..., mask]
        grams.append(matrix(e, h, e, h, basis.area))
    return np.asarray(grams)


def wide_arm_basis(launch, gram):
    """Localize the parity pairs, then orthonormalize in the flux metric."""
    balanced = np.divide(launch, abs(launch), out=np.zeros_like(launch), where=abs(launch) > 0) / np.sqrt(2)
    values, vectors = np.linalg.eigh(balanced.conj().T @ gram @ balanced)
    if np.min(values) < 0.5:
        raise ValueError("Широкие моды не образуют устойчивый базис отдельных плеч")
    return balanced @ ((vectors / np.sqrt(values)) @ vectors.conj().T)


@dataclass(frozen=True)
class Chain:
    beta: np.ndarray
    launch: np.ndarray
    input_transmission: np.ndarray
    output_transmission: np.ndarray
    narrow_reflection: np.ndarray
    wide_reflection: np.ndarray
    readout: np.ndarray | None = None

    @property
    def output_arms(self):
        return self.launch if self.readout is None else self.readout

    @property
    def l_pi_um(self):
        splitting = abs((self.beta[0] - self.beta[1]).real)
        if splitting <= 0 or not np.isfinite(splitting):
            raise ValueError("Не подтверждено конечное расщепление quasi-TE")
        return np.pi / splitting * 1e6

    def propagation(self, length_um):
        return np.diag(np.exp(-1j * self.beta * length_um * 1e-6))

    def with_equal_inner_leads(self, lead_um):
        """Move both narrow reference planes into the uniform pair by lead_um."""
        if not np.isfinite(lead_um) or lead_um < 0:
            raise ValueError("Длина узкого подвода должна быть конечной и неотрицательной")
        d = self.propagation(lead_um)
        return replace(self, input_transmission=d @ self.input_transmission,
                       output_transmission=self.output_transmission @ d,
                       narrow_reflection=d @ self.narrow_reflection @ d)

    def launched_modes(self, length_um, *, round_trips=False):
        """Amplitudes at the start of the straight section for each drive."""
        incident = self.input_transmission @ self.launch
        if round_trips:
            # The output is the longitudinal mirror of the input. In the
            # shared narrow mode basis both narrow-side reflections coincide.
            r = self.narrow_reflection
            d = self.propagation(length_um)
            operator = np.eye(4) - r @ d @ r @ d
            if np.linalg.cond(operator) > 1e6:
                raise ValueError("Повторные отражения плохо обусловлены на этой длине")
            incident = np.linalg.solve(operator, incident)
        return incident

    def through(self, length_um, *, round_trips=False):
        d = self.propagation(length_um)
        incident = self.launched_modes(length_um, round_trips=round_trips)
        return np.linalg.solve(self.output_arms, self.output_transmission @ d @ incident)

    def first_cross_maximum(self):
        lengths = np.linspace(0, 2 * self.l_pi_um, 1001)

        def cross(length):
            return abs(self.through(length)[1, 0])**2

        powers = np.array([cross(length) for length in lengths])
        peaks, _ = find_peaks(powers, prominence=1e-5)
        if not len(peaks):
            raise ValueError("В диапазоне 0 < L < 2 Lπ нет разрешимого максимума TE-передачи")
        i = peaks[0]
        fit = minimize_scalar(lambda length: -cross(length), method="bounded", bounds=(lengths[i-1], lengths[i+1]))
        if not fit.success:
            raise ValueError("Не удалось уточнить первый максимум TE-передачи")
        return float(fit.x)
