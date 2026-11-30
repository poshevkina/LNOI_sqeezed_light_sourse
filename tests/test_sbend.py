import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from linbo3.artifacts import digest_json, read_json
from linbo3.comsol_models.sbend.fields import Basis, parity_power
from studies.sbend_coupler import CONFIG, Case, cases


class SbendTests(unittest.TestCase):
    def setUp(self):
        electric = np.zeros((2, 3, 2, 4), complex)
        electric[:, 0] = np.array([[1, 1, 1, 1], [1, 1, -1, -1]])[:, None, :]
        magnetic = np.zeros_like(electric)
        magnetic[:, 1] = electric[:, 0]
        self.basis = Basis.normalized(electric, magnetic, .25)

    def test_directional_reconstruction_preserves_complex_coefficients(self):
        electric, magnetic, _ = self.basis.directional
        for coefficients in ([1, 0, 0, 0], [0, 1j, 0, 0], [.5j, -.5, -.2j, .2]):
            expected = np.array(coefficients).reshape(2, -1)
            measured, net, residual = self.basis.project(
                np.einsum("i,icyx->cyx", coefficients, electric),
                np.einsum("i,icyx->cyx", coefficients, magnetic),
            )
            np.testing.assert_allclose(measured, expected, atol=1e-14)
            self.assertAlmostEqual(net, np.sum(abs(expected[0])**2 - abs(expected[1])**2))
            self.assertAlmostEqual(residual, 0.)

    def test_localized_projection_distinguishes_input_arms(self):
        for side, sign, slab in (("left", 1., slice(0, 2)), ("right", -1., slice(2, None))):
            electric = np.zeros_like(self.basis.electric[0])
            magnetic = np.zeros_like(electric)
            electric[0, :, slab] = 1
            magnetic[1, :, slab] = 1
            amplitudes, captured, localized = self.basis.launch(electric, magnetic, side)
            np.testing.assert_allclose(amplitudes, [1 / np.sqrt(2), sign / np.sqrt(2)])
            self.assertAlmostEqual(captured, 1.)
            self.assertAlmostEqual(localized, 1.)

    def test_default_cases_and_independent_verification(self):
        config = read_json(CONFIG)
        baseline = list(cases(config))
        self.assertEqual([(case["family"], case["side"]) for case in baseline],
                         [("quasi-TE", "left"), ("quasi-TM", "left")])
        with_verification = list(cases(config, verify=True))
        self.assertEqual(with_verification[:2], baseline)
        self.assertEqual(with_verification[2]["side"], "right")
        self.assertEqual(with_verification[3]["mesh_scale"], .8)
        identities = {digest_json(case) for case in with_verification}
        self.assertEqual(len(identities), 4)
        config["geometries"][0]["R1"] += 5
        self.assertNotIn(digest_json(next(cases(config))), identities)
        config["geometries"][0]["R1"] -= 5
        config["inputs"][0]["mode_id"] = 6
        self.assertNotIn(digest_json(next(cases(config))), identities)

    def test_parity_partitions_full_power(self):
        amplitudes = np.array([.6j, .8])
        electric = np.einsum("i,icyx->cyx", amplitudes, self.basis.electric)
        magnetic = np.einsum("i,icyx->cyx", amplitudes, self.basis.magnetic)
        np.testing.assert_allclose(parity_power(electric, magnetic, self.basis.area), [.64, .36])


    def test_solve_uses_source_and_reuses_numeric_cache_without_a_desktop_file(self):
        config = read_json(CONFIG)
        section = SimpleNamespace(settings={}, checksum=lambda: "profile-hash", load=lambda **kwargs: None)
        fields = SimpleNamespace(modes={})
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.mph"
            with (
                patch("studies.sbend_coupler.Section", return_value=section),
                patch("studies.sbend_coupler.profiles", return_value=fields),
                patch("studies.sbend_coupler.execute", return_value={"amplitudes": np.array([1j])}) as execute,
            ):
                case = Case(root / "results", root / "fields", source, "source-hash", config, next(cases(config)))
                case.run(solve=True, cores=2)
                case.run(solve=True, cores=2)
                execute.assert_called_once()
                self.assertEqual(execute.call_args.args[0], source)
                self.assertNotIn("export", execute.call_args.kwargs)
                self.assertTrue(case.ready())
                self.assertEqual(case.export_path.parent, root / "results" / "exports")
                self.assertIsNone(case.desktop_path())
                self.assertFalse(any(root.rglob("*.mph")))


if __name__ == "__main__":
    unittest.main()
