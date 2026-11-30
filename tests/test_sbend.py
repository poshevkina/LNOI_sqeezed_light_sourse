import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from linbo3.artifacts import digest_json, file_hash, read_json
from linbo3.comsol_models import SectionFields
from linbo3.modal_projection import Basis, parity_power
from linbo3.comsol_models.sbend.modal_analysis import Profiles, project_sections
from linbo3.modal_projection import FAMILIES, modal_amplitudes
from linbo3.workspace import Workspace
from linbo3.comsol_models.sbend.workflow import CONFIG, Case, cases
from studies.sbend_coupler import input_sections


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

    def test_project_labels_all_four_modes_in_each_direction(self):
        electric = np.zeros((4, 3, 2, 4), complex)
        electric[:2, 0] = self.basis.electric[:, 0]
        electric[2:, 1] = self.basis.electric[:, 0]
        magnetic = np.zeros_like(electric)
        magnetic[:, 1] = electric[:, 0]
        magnetic[:, 0] = -electric[:, 1]
        basis = Basis.normalized(electric, magnetic, .25)
        metadata = [dict(family=family, vector_parity=parity) for family in FAMILIES for parity in (1, -1)]
        fields = Profiles(np.arange(4), np.arange(2), basis, basis, np.array([1, 0, 0, 0]),
                          np.ones(4), dict(outgoing=metadata))
        amplitudes = np.array([[.6, .8j, 1j, .3], [.1j, .05, .1, .2j]])
        e, h, _ = basis.directional
        e = np.einsum("m,mcyx->cyx", amplitudes.ravel(), e)
        h = np.einsum("m,mcyx->cyx", amplitudes.ravel(), h)
        result = project_sections(np.stack((e, e)), np.stack((h, h)), np.array([0, 1]), fields)
        np.testing.assert_allclose(result["amplitudes"], amplitudes, atol=1e-14)
        named = modal_amplitudes(result["amplitudes"], metadata)
        self.assertAlmostEqual(named["forward"]["quasi-TE", "antisymmetric"], .8j)
        self.assertAlmostEqual(named["backward"]["quasi-TM", "symmetric"], .1)
        self.assertEqual(len(named["forward"]), 4)


    def test_solve_uses_source_and_reuses_numeric_cache_without_a_desktop_file(self):
        config = read_json(CONFIG)
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.mph"
            source.write_bytes(b"mock template")
            workspace = Workspace(root, allow_compute=True)
            case = Case(workspace, source, file_hash(source), config, next(cases(config)),
                        cores=2, model_path=source)
            fields = [
                SectionFields(np.array([]), np.array([]), {}, section.settings, section.path, "profile-hash", source)
                for section in case.sections
            ]
            profile = Profiles(np.array([]), np.array([]), self.basis, self.basis,
                               np.array([]), np.array([]), {})
            with (
                patch.object(workspace.fields, "load_section", side_effect=fields) as load,
                patch.object(workspace.fields, "checksum", return_value="profile-hash"),
                patch("linbo3.comsol_models.sbend.model.profiles", return_value=profile) as build,
                patch("linbo3.comsol_models.sbend.model.SBendCoupler3D._execute", autospec=True,
                      return_value={"amplitudes": np.array([1j])}) as execute,
            ):
                supplied = input_sections(case.pair, case.bend)
                self.assertTrue(all(not call.kwargs["allow_compute"] for call in load.call_args_list))
                self.assertEqual(tuple(item.settings["isolated"] for item in supplied), (True, False, False))
                self.assertEqual([call.args[0].settings for call in load.call_args_list],
                                 [item.settings for item in fields])
                profiles = case.bend.build_profiles(isolated=supplied[0], wide=supplied[1], narrow=supplied[2])
                self.assertEqual(build.call_args.args[0], [item.modes for item in supplied])
                workspace.allow_compute = False
                with self.assertRaisesRegex(FileNotFoundError, "Frequency Domain"):
                    case.bend.solve(profiles)
                execute.assert_not_called()
                workspace.allow_compute = True
                with ThreadPoolExecutor(max_workers=2) as pool:
                    first, second = list(pool.map(case.bend.solve, (profiles, profiles)))
                execute.assert_called_once()
                self.assertEqual(execute.call_args.args[0].model_path, source)
                self.assertNotIn("export", execute.call_args.kwargs)
                self.assertTrue(case.ready())
                self.assertEqual(first.path, second.path)
                self.assertEqual(first.path, case.output_path)
                np.testing.assert_array_equal(first.arrays()["amplitudes"], [1j])
                self.assertIsNone(case.desktop_path())
                self.assertFalse(any((root / "results").rglob("*.mph")))
                case.bend.radius_1_um = 40
                self.assertEqual(first.settings["R1"], 25)
                changed = case.bend.solve(profiles)
                self.assertNotEqual(changed.path, first.path)
                self.assertEqual(changed.section_sha256, first.section_sha256)
                workspace.allow_compute = False
                changed.path.write_bytes(b"corrupt")
                with self.assertRaisesRegex(FileNotFoundError, "Frequency Domain"):
                    case.bend.solve(profiles)
                self.assertEqual(execute.call_count, 2)


if __name__ == "__main__":
    unittest.main()
