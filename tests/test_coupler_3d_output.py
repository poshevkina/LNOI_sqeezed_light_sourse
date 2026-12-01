import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from linbo3.cli import coupler_3d as output_cli
from linbo3.comsol_models.coupler_3d import solver
from linbo3.comsol_models.coupler_3d.analysis import OutputPlane, project_plane
from linbo3.comsol_models.result_cache import ComsolResultCache
from linbo3.modal_projection import Basis, FAMILIES, cross_z, reflect_z


class StraightOutputTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([-1.5, -.5, .5, 1.5]) * 1e-6
        self.y = np.array([-.5, .5]) * 1e-6
        electric = np.zeros((4, 3, 2, 4), complex)
        electric[0, 0] = electric[2, 1] = 1
        electric[1, 0] = electric[3, 1] = [1, 1, -1, -1]
        magnetic = np.zeros_like(electric)
        magnetic[:, 1] = electric[:, 0]
        magnetic[:, 0] = -electric[:, 1]
        self.basis = Basis.normalized(electric, magnetic, 1e-12)
        self.modes = [
            {"family": family, "vector_parity": parity}
            for family in FAMILIES for parity in (1, -1)
        ]

    def plane(self, amplitudes, direction=1):
        be, bh = self.basis.directional_fields
        electric, magnetic = (np.einsum("i,icyx->cyx", amplitudes.ravel(), field) for field in (be, bh))
        if direction == -1:
            electric, magnetic = reflect_z(electric, magnetic)
        flux = .5 * cross_z(electric, magnetic.conj()).real
        return OutputPlane(self.x, self.y, 1e-4, direction, electric, magnetic, flux)

    def test_complex_coefficients_and_power_in_both_lab_directions(self):
        amplitudes = np.array([[.8, -.5j, .2, .3j], [.1j, 0, 0, .1]])
        with patch("linbo3.comsol_models.coupler_3d.analysis.matched_output_basis",
                   return_value=(self.basis, self.modes)):
            for direction in (1, -1):
                with self.subTest(direction=direction):
                    named, power, residual = project_plane(self.plane(amplitudes, direction), None)
                    measured = np.array([list(named[side].values()) for side in ("forward", "backward")])
                    np.testing.assert_allclose(measured, amplitudes, atol=1e-12)
                    self.assertAlmostEqual(power, np.sum(abs(amplitudes[0])**2 - abs(amplitudes[1])**2))
                    self.assertAlmostEqual(residual, 0., places=12)

    def test_plane_round_trip_uses_manifest_checksum(self):
        plane = self.plane(np.ones((2, 4)))
        recipe = dict(version=1, section_sha256="verified-section")
        with TemporaryDirectory() as work:
            path = Path(work) / "output.npz"
            ComsolResultCache.save_plane(path, plane, recipe)
            actual, metadata = ComsolResultCache.load_plane(path)
            np.testing.assert_array_equal(actual.electric, plane.electric)
            self.assertEqual(metadata, recipe)
            with self.assertRaises(FileExistsError):
                ComsolResultCache.save_plane(path, plane, recipe)
            path.write_bytes(b"bad file")
            with self.assertRaisesRegex(ValueError, "checksum"):
                ComsolResultCache.load_plane(path)

    def test_failed_sidecar_publication_allows_retry(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "output.npz"
            plane = self.plane(np.ones((2, 4)))
            with patch("linbo3.comsol_models.result_cache.write_manifest", side_effect=OSError):
                with self.assertRaises(OSError):
                    ComsolResultCache.save_plane(path, plane, {"version": 1})
            self.assertFalse(path.exists())
            ComsolResultCache.save_plane(path, plane, {"version": 1})

    def test_cli_exports_then_projects_using_the_recorded_basis_settings(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            path, mph, template = (root / name for name in ("output.npz", "solved.mph", "template.mph"))
            mph.write_bytes(b"solved model fixture")
            template.write_bytes(b"template fixture")
            plane = self.plane(np.ones((2, 4)))
            section = SimpleNamespace(sha256="fields", settings={"count": 10, "shift": 2.05})
            common = ["--results-root", work, "--template", str(template)]
            with (
                patch.object(output_cli, "CoupledWaveguides2D"),
                patch.object(output_cli, "output_section", return_value=section) as read_basis,
                patch.object(output_cli, "StraightCoupler3D") as coupler,
                patch.object(output_cli, "project_plane", return_value=(
                    {"forward": {("quasi-TE", "symmetric"): 1j}}, 0., 0.,
                )),
                redirect_stdout(StringIO()),
            ):
                coupler.return_value.export_output_plane.return_value = plane
                output_cli.output_main(["export", *common, "--mph", str(mph), "--dataset", "dset5",
                                 "--solution-number", "1", "--distance-um", "199",
                                 "--electric", "Ex", "Ey", "Ez", "--magnetic", "Hx", "Hy", "Hz",
                                 "--mode-count", "10", "--neff-shift", "2.05", "--output", str(path)])
                output_cli.output_main(["project", *common, str(path)])
                for request in read_basis.call_args_list:
                    self.assertEqual(request.kwargs, dict(solve=False, mode_count=10, neff_shift=2.05))
                coupler.assert_called_once_with(model_path=mph)
                coupler.return_value.solve.assert_not_called()

    def test_sampling_uses_selected_dataset_preserves_phase_and_checks_flux(self):
        plane = self.plane(np.array([[.5j, .6, 1j, 1], [0, .1, 0, -.1j]]))
        geometry_um = dict(width=6.8, height=5., g=.8, w=.5)
        checks = [299792458. / 1.55e-6, 1.45, *geometry_um.values()]
        samples = np.concatenate((plane.electric, plane.magnetic, plane.poynting_z_w_m2[None],
                                  np.broadcast_to(np.array(checks)[:, None, None], (len(checks), 2, 4))))
        samples = samples.reshape(7 + len(checks), 1, -1)
        java = Mock()
        java.result.return_value.dataset.return_value.tags.return_value = ["dset5"]
        java.result.return_value.dataset.return_value.getType.return_value = "Solution"
        java.result.return_value.dataset.return_value.getString.return_value = "sol5"
        java.sol.return_value.isEmpty.return_value = False
        java.sol.return_value.isAttached.return_value = True
        java.sol.return_value.study.return_value = "std4"
        geometry = java.component.return_value.geom.return_value
        geometry.lengthUnit.return_value = "m"
        features = java.result.return_value.numerical.return_value
        interpolation = features.create.return_value
        interpolation.isComplex.return_value = True
        interpolation.getData.return_value = samples.real
        interpolation.getImagData.return_value = samples.imag
        params = dict(dataset="dset5", solution_number=2, outer_solution_number=1, distance_um=199.,
                      electric_expr=["Ex", "Ey", "Ez"], magnetic_expr=["Hx", "Hy", "Hz"],
                      flux_expr="Poavz", wavelength_um=1.55, geometry_um=geometry_um, silica_index=1.45)
        with (patch.object(solver, "_planes", return_value=(200e-6, 0.)),
              patch.object(solver, "_select_solution") as select):
            actual = solver.read_output_plane(java, self.x, self.y, **params)
            select.assert_called_once_with(interpolation, 2, 1)
            interpolation.set.assert_any_call("data", "dset5")
            self.assertEqual(actual.direction, -1)
            self.assertAlmostEqual(actual.z_m, 1e-6)
            np.testing.assert_array_equal(actual.magnetic, plane.magnetic)
            features.remove.assert_called_once_with(features.create.call_args.args[0])
            geometry.run.assert_not_called()
            java.study.assert_not_called()
            corrupted = samples.real.copy()
            corrupted[6, 0, 0] += 1e15
            interpolation.getData.return_value = corrupted
            with self.assertRaisesRegex(ValueError, "power flux"):
                solver.read_output_plane(java, self.x, self.y, **params)
            self.assertEqual(features.remove.call_count, 2)
            corrupted = samples.real.copy()
            corrupted[11] = 1.0
            interpolation.getData.return_value = corrupted
            with self.assertRaisesRegex(ValueError, "different g"):
                solver.read_output_plane(java, self.x, self.y, **params)


if __name__ == "__main__":
    unittest.main()
