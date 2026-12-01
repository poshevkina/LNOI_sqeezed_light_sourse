"""Optional regression checks for the archived UserDefined study."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.linalg import eigh

from linbo3.artifacts import file_hash, save_arrays, write_json
from legacy.coupler_3d.cache import CouplerCase
from legacy.coupler_3d.inputs import flux_basis


class HistoricalUserDefinedTests(unittest.TestCase):
    def test_input_is_a_coherent_combination(self):
        x = np.linspace(-2e-6, 2e-6, 160)
        y = np.linspace(-1e-6, 1e-6, 81)
        xx, yy = np.meshgrid(x, y)
        left = np.exp(-((xx + .65e-6)/.15e-6)**2 - (yy/.2e-6)**2)
        right = left[:, ::-1]
        electric = np.zeros((2, 3, len(y), len(x)), dtype=complex)
        electric[0, 0] = left+right
        electric[1, 0] = (left-right) * np.exp(.4j)
        _, flux = flux_basis(electric, np.array([7e6, 7e6]), x, y, 1.55)
        np.testing.assert_allclose(flux.sum(axis=0), np.eye(2), atol=1e-12)
        values, weights = eigh(flux[1], flux.sum(axis=0))
        self.assertLess(values[0], 1e-8)
        self.assertGreater(values[1], 1-1e-8)
        self.assertAlmostEqual(np.angle(weights[0, 0]/weights[1, 0]), .4)

    def test_legacy_cache_is_reused_until_explicit_refresh(self):
        with TemporaryDirectory() as directory:
            case = CouplerCase.__new__(CouplerCase)
            case.folder = Path(directory)
            case.template = case.folder / "model.mph"
            case.excitation, case.layers, case.weights = None, 7, None
            case.field = case.folder / "sections.npz"
            case.manifest = case.folder / "settings.json"
            case.settings = {"version": 1}
            save_arrays(case.field, {"power_w": np.array([0.9])})
            write_json(case.manifest, {"version": 1, "sha256": file_hash(case.field)})
            fields = {"power_w": np.array([0.9]), "electric_squared_volume": np.ones((3, 2, 2)),
                      "longitudinal_flux_w_m2": np.ones((3, 2, 2)), "x_um": np.arange(2),
                      "y_um": np.arange(2)}
            with patch("legacy.coupler_3d.cache.MAP_SHAPE", (2, 2)), patch(
                "legacy.coupler_3d.cache.solve_case", return_value=fields,
            ) as solve:
                case.run(solve=True)
                solve.assert_not_called()
                self.assertIsNone(case.read_volume())
                case.run(solve=True, refresh_fields=True)
                solve.assert_called_once()
                case.run(solve=True, refresh_fields=True)
                solve.assert_called_once()
            self.assertEqual(case.read_volume()["electric_squared_volume"].shape, (3, 2, 2))
            self.assertEqual(set(case.read()), {"power_w", "x_um", "y_um"})
