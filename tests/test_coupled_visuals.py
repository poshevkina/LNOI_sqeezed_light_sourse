"""The displayed signed magnitude must not depend on the eigensolver phase."""
import unittest
import numpy as np
from linbo3.comsol_models.coupled.analysis import Profile
from linbo3.comsol_models.coupled.plots import signed_component

class SignedFieldTests(unittest.TestCase):
    def test_complex_magnitude_and_common_phase_invariance(self):
        field = np.zeros((3,2,3), dtype=complex)
        field[0] = [[1, .1+.2j, -.5+.2j], [.4, .1, -.3]]
        profile = Profile(np.array([-1.,0.,1.]), np.array([0.,1.]), field)
        actual = signed_component(profile, 0)
        self.assertAlmostEqual(actual[0,2], -np.hypot(.5,.2))
        rotated = Profile(profile.x_um, profile.y_um, field*np.exp(1j*1.7))
        np.testing.assert_allclose(signed_component(rotated,0), actual, atol=1e-12)

    def test_length_plot_breaks_at_sign_change(self):
        from linbo3.comsol_models.coupled.plots import break_at_sign_change
        x,y = break_at_sign_change([1.6,1.8,2.0],[6.,12.,7.],[1.,-1.,-2.])
        self.assertEqual(len(x),4)
        self.assertTrue(np.isnan(y[1]))
        np.testing.assert_allclose(y[[0,2,3]],[6.,12.,7.])

    def test_scalar_parity_is_measured_from_the_component(self):
        from linbo3.comsol_models.coupled.analysis import component_parity
        field = np.zeros((3,2,3),dtype=complex)
        field[0] = [[1,2,1],[.3,.4,.3]]
        field[1] = [[1,0,-1],[.3,0,-.3]]
        profile=Profile(np.array([-1.,0.,1.]),np.array([0.,1.]),field)
        self.assertAlmostEqual(component_parity(profile,0),1.)
        self.assertAlmostEqual(component_parity(profile,1),-1.)
        rotated=Profile(profile.x_um,profile.y_um,field*np.exp(.8j))
        self.assertAlmostEqual(component_parity(rotated,0),1.)
