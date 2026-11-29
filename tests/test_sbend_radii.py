import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from linbo3.artifacts import file_hash, read_json, save_arrays, write_json
from linbo3.comsol_models.sbend.fields import Basis
from linbo3.comsol_models.sbend.mesh_audit import _item, tetrahedron_metrics
from linbo3.comsol_models.sbend.outlet import OutputModes
from linbo3.comsol_models.sbend.spatial import centerlines, poynting, transport
from studies.sbend_coupler import ROOT, cases


class RadiusStudyTests(unittest.TestCase):
    def test_legacy_mesh_audit_checks_metadata_without_mph(self):
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            recipe = {"source_sha256": "original", "parameters": {"R1": 25}}
            audit = folder / "mesh_audit.npz"
            save_arrays(audit, {"edge_um": [0.17]})
            write_json(folder / "prepared.json", {"recipe": recipe, "sha256": "old-mph"})
            write_json(folder / "mesh_audit.json",
                       {"version": 1, "mph_sha256": "old-mph", "data_sha256": file_hash(audit)})
            np.testing.assert_array_equal(_item(folder, recipe)["edge_um"], [0.17])
            self.assertIsNone(_item(folder, dict(recipe, source_sha256="different")))
            save_arrays(audit, {"edge_um": [0.18]})
            self.assertIsNone(_item(folder, recipe))

    def test_series_changes_radius_with_fixed_cross_sections_and_leads(self):
        config = read_json(ROOT / "run_config_sbend_radii.json")
        jobs = list(cases(config))
        self.assertEqual(len(jobs), 6)
        self.assertEqual({(c["R1"], c["R2"]) for c in jobs}, {(15, 15), (25, 25), (40, 40)})
        self.assertEqual({(c["g_in"], c["g_out"], c["L_in"], c["L_out"]) for c in jobs},
                         {(3, 1, 3, 3)})
        self.assertEqual({(c["ln_hmax_um"], c["mesh_scale"]) for c in jobs}, {(.19, 1.)})

    def test_centerlines_join_with_matching_tangent_for_unequal_radii(self):
        params = [3., 1., 15., 40., 3., 3.]
        _, (start, join, end) = centerlines(np.array([0.]), params)
        step = 1e-5
        values, _ = centerlines(np.array([0., start, join - step, join, join + step, end, end + 2]), params)
        np.testing.assert_allclose(values[[0, 1, 5, 6]], [1.75, 1.75, .75, .75])
        self.assertAlmostEqual((values[3] - values[2]) / step, (values[4] - values[3]) / step, places=5)

    def test_power_balance_integrates_signed_outward_flux(self):
        z = np.array([2., 2.5, 4., 6.])
        walls = np.repeat([[.04], [.01], [-.025], [0]], len(z), axis=1)
        expected_power = 1 - .025 * (z - z[0])
        grid = np.broadcast_to(expected_power[:, None, None] * 1e12 / 4, (len(z), 2, 2))
        power, outward, residual = transport(z, grid, 1., 1., walls)
        np.testing.assert_allclose(power, expected_power)
        np.testing.assert_allclose(outward[2], -.025 * (z - z[0]))
        np.testing.assert_allclose(residual, 0, atol=1e-14)
        np.testing.assert_allclose(poynting(np.array([1 + 2j, 0, 0]), np.array([0, .5 + 1j, 0])),
                                   [0, 0, 1.25])

    def test_output_api_preserves_phase_and_propagation_direction(self):
        e = np.zeros((2, 3, 2, 2), dtype=complex)
        e[:, 0] = np.array([[1, 1], [1, -1]])[:, None, :]
        h = np.zeros_like(e)
        h[:, 1] = e[:, 0]
        basis = Basis.normalized(e, h, .5)
        phase = .8
        amps = np.array([[.4j, .8], [.1, -.2j]]) * np.exp(1j * phase)
        outlet = OutputModes(np.array([-1., 1.]), np.array([-1., 1.]), 10., amps, np.array([2e6, 3e6]), phase,
                             basis, ({"family": "quasi-TE", "vector_parity": -1},
                                     {"family": "quasi-TE", "vector_parity": 1}))
        np.testing.assert_allclose(outlet.coefficients("quasi-TE"), amps[0, ::-1])
        np.testing.assert_allclose(outlet.referenced_to_incident().amplitudes,
                                   amps * np.exp(-1j * phase))
        moved = outlet.at_offset(.5)
        self.assertEqual(moved.z_um, 10.5)
        np.testing.assert_allclose(moved.amplitudes[0], amps[0] * np.exp(-1j * np.array([1, 1.5])))
        np.testing.assert_allclose(moved.amplitudes[1], amps[1] * np.exp(1j * np.array([1, 1.5])))
        e_even, h_even = outlet.reconstruct(direction="forward", parity="even")
        np.testing.assert_allclose(e_even, amps[0, 1] * basis.electric[1])
        np.testing.assert_allclose(h_even, amps[0, 1] * basis.magnetic[1])

    def test_regular_tetrahedron_has_unit_quality(self):
        corners = np.array([[[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]], dtype=float)
        edges, quality = tetrahedron_metrics(corners)
        np.testing.assert_allclose(edges, [np.sqrt(8.)])
        np.testing.assert_allclose(quality, [1.])
