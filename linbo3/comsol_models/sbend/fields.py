"""Power overlaps for phasors with exp(i*omega*t - i*beta*z)."""

from dataclasses import dataclass

import numpy as np


def cross_z(electric, magnetic):
    return electric[..., 0, :, :] * magnetic[..., 1, :, :] - (
        electric[..., 1, :, :] * magnetic[..., 0, :, :]
    )


def power(electric, magnetic, area):
    return .5 * area * cross_z(electric, magnetic.conj()).real.sum(axis=(-2, -1))


def reflect_x(electric, magnetic):
    axial = np.array([1, -1, -1])[:, None, None]
    return -axial * electric[..., ::-1], axial * magnetic[..., ::-1]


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
        reverse_e = self.electric * np.array([1, 1, -1])[None, :, None, None]
        reverse_h = self.magnetic * np.array([-1, -1, 1])[None, :, None, None]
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
