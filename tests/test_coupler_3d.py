"""Check normalizations and the sign of power in the 3D workflow."""

import unittest
from unittest.mock import Mock, patch

import numpy as np

from linbo3.comsol_models.coupler_3d.solver import _extract
from linbo3.comsol_models.coupler_3d.analysis import case_metrics


class CouplerPowerTests(unittest.TestCase):
    def test_metrics_use_net_input_and_output(self):
        info = dict(z_um=np.array([0., .1, 200.]), power_w=np.array([[1.,0.],[.97,.03],[.2,.78]]),
                    dof=100, elements=20, elapsed_s=10.)
        metrics = case_metrics(info)
        self.assertAlmostEqual(metrics["left_in"], .97)
        self.assertAlmostEqual(metrics["cross_out"], .78/.98)
        self.assertAlmostEqual(metrics["power_drift"], .02)
        self.assertEqual(metrics["dof"], 100)


    def test_sampled_volume_keeps_axis_order_and_signed_power(self):
        interp = Mock()
        def sample():
            x, y, z = np.asarray(interp.setInterpolationCoordinates.call_args.args[0])
            return np.stack((1 + z, -np.where(x < 0, 2., 3.)))[:, None, :]
        interp.getData.side_effect = sample
        with patch("linbo3.comsol_models.coupler_3d.solver._data", return_value=interp), patch.multiple(
            "linbo3.comsol_models.coupler_3d.solver",
            FIELD_SHAPE=(4, 3), MAP_SHAPE=(6, 5), SAMPLE_BATCH_POINTS=42,
            AXIAL_UM=np.array([0., 2., 4.]), SLICE_UM=np.array([2.]),
        ):
            data = _extract(None, "sol1", [(-2., 2.), (-1.5, 1.5)], inlet=1., direction=-1)
        self.assertEqual(data["electric_squared_volume"].shape, (3, 5, 6))
        self.assertEqual(data["electric_squared_volume"].dtype, np.dtype("float32"))
        np.testing.assert_allclose(data["electric_squared"], data["electric_squared_volume"][1:2])
        np.testing.assert_allclose(data["electric_squared_volume"][:, 0, 0], [2., 1.999998, 1.999996])
        np.testing.assert_allclose(data["longitudinal_flux_w_m2"][0, 0], [2., 2., 2., 3., 3., 3.])
        np.testing.assert_allclose(data["power_w"], [[12., 18.]] * 3)
