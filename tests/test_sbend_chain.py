import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from linbo3.comsol_models.sbend.spatial import centerlines
from linbo3.comsol_models.sbend.model import _set_ports
from linbo3.comsol_models.sbend.checkpoint import checkpoint_path, checkpoint_time, save_checkpoint
from linbo3.comsol_models.sbend.design_report import fraction_bounds
from linbo3.comsol_models.sbend.top_view import _central_fields
from linbo3.coupler_chain import Chain, fitted_matrix, translate, wide_arm_basis
from studies.sbend_chain import Column, assemble, measure_output
from linbo3.modal_projection import Basis


class ChainTests(unittest.TestCase):
    def setUp(self):
        launch = np.kron(np.eye(2), np.array([[1., 1.], [1., -1.]]) / np.sqrt(2))
        self.chain = Chain(np.array([8e6, 8e6-5e4, 7e6, 7e6-2e4]), launch,
                           np.eye(4), np.eye(4, dtype=complex),
                           np.zeros((4, 4), dtype=complex), np.zeros((4, 4)))

    def test_equal_te_tm_ratios_do_not_guarantee_coherent_balance(self):
        coupled = np.array([[1., 1.], [1., -1.], [0., 0.], [0., 0.]]) / np.sqrt(2)
        independent = np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.]]) / np.sqrt(2)
        np.testing.assert_allclose(fraction_bounds(np.stack((coupled, independent))),
                                   [[0., 1.], [.5, .5]], atol=1e-14)

    def test_lossless_pair_reaches_cross_arm_at_l_pi(self):
        chain = self.chain
        self.assertAlmostEqual(chain.first_cross_maximum(), chain.l_pi_um, places=5)
        np.testing.assert_allclose(abs(chain.through(chain.l_pi_um)[:, 0])**2, [0, 1, 0, 0], atol=1e-14)
        np.testing.assert_allclose(chain.through(42, round_trips=True), chain.through(42))

    def test_transition_phase_moves_optimum(self):
        chain = self.chain
        chain.output_transmission[1, 1] = 1j
        self.assertAlmostEqual(chain.first_cross_maximum(), chain.l_pi_um / 2, places=5)

    def test_unequal_launch_weights_do_not_bias_output_arm_power(self):
        launch = np.diag(np.sqrt([.8, 1.2, .9, 1.1])) @ self.chain.launch
        readout = wide_arm_basis(launch, np.eye(4))
        np.testing.assert_allclose(readout, self.chain.launch, atol=1e-14)
        np.testing.assert_allclose(readout.conj().T @ readout, np.eye(4), atol=1e-14)

    def test_exp_iwt_reference_shift_and_round_trips(self):
        beta = self.chain.beta.astype(complex) - 500j
        amps = np.ones((2, 4), dtype=complex)
        moved = translate(amps, beta, 20)
        np.testing.assert_allclose(abs(moved[0]), np.exp(-.01))
        np.testing.assert_allclose(abs(moved[1]), np.exp(.01))
        np.testing.assert_allclose(translate(moved, beta, -20), amps)
        self.chain.narrow_reflection[:] = .1 * np.eye(4)
        np.testing.assert_allclose(self.chain.through(0, round_trips=True), np.eye(4)/(1-.1**2))

    def test_short_inner_leads_are_counted_once(self):
        chain = self.chain
        chain.narrow_reflection[:] = .05 * np.eye(4) + .015j
        shifted = chain.with_equal_inner_leads(3)
        for reflections in (False, True):
            np.testing.assert_allclose(
                shifted.through(28, round_trips=reflections),
                chain.through(34, round_trips=reflections), atol=1e-13)

    def test_top_view_backward_wave_arrives_at_input_with_round_trip_phase(self):
        chain = self.chain
        chain.narrow_reflection[:] = .1 * np.eye(4)
        length = 27.0
        drive = np.array([1., 0, 0, 0])
        forward = np.zeros((4, 6, 1, 1), dtype=np.complex64)
        reverse = np.zeros_like(forward)
        forward[:, :4, 0, 0] = np.eye(4)
        reverse[:, 4, 0, 0] = 1
        _, end, back = _central_fields(chain, drive, length, np.array([0., length]), (forward, reverse))
        first = chain.launched_modes(length, round_trips=True) @ drive
        np.testing.assert_allclose(end, chain.propagation(length) @ first)
        np.testing.assert_allclose(back, chain.propagation(2*length) @ first * .1)

    def test_fit_uses_measured_drive_phase_and_amplitude(self):
        drives = np.diag([.8j, -.9j, .95, -.96]).astype(complex)
        drives[0, 3] = .02j
        expected = np.arange(16).reshape(4, 4) + .1j
        np.testing.assert_allclose(fitted_matrix(drives, expected @ drives), expected)
        column = Column(drives[:, 0], drives[:, 1], drives[:, 3], drives[:, 2])
        pi, po = np.array([1, -1, 1, -1]), np.array([-1, 1, -1, 1])
        np.testing.assert_array_equal(column.mirrored(pi, po).transmitted, po * drives[:, 3])
        np.testing.assert_array_equal(column.parity_component(pi, po, 1).return_wave, (po == 1) * drives[:, 2])

    def test_output_is_longitudinal_mirror(self):
        z = np.linspace(0, 52, 33)
        forward = (4., .9, 150., 150., 3., 3.)
        reverse = (.9, 4., 150., 150., 3., 3.)
        _, align = centerlines(z, forward)
        length = align[-1] + forward[-1]
        np.testing.assert_allclose(centerlines(z, forward)[0], centerlines(length-z, reverse)[0], atol=1e-12)

    def test_solved_checkpoint_uses_section_fingerprint_and_checks_mph(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "pilot.mph"
            checkpoint = checkpoint_path(path, (SimpleNamespace(sha256="2d-a"),))
            self.assertNotEqual(checkpoint, checkpoint_path(path, (SimpleNamespace(sha256="2d-b"),)))
            self.assertIsNone(checkpoint_time(checkpoint))
            model = SimpleNamespace(save=lambda file: file.write_bytes(b"complete mph"))
            save_checkpoint(checkpoint, model, 5230.5)
            self.assertEqual(checkpoint_time(checkpoint), 5230.5)
            checkpoint.write_bytes(b"changed mph")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                checkpoint_time(checkpoint)

    def test_two_mixed_reverse_drives_recover_scattering_with_return_waves(self):
        rng = np.random.default_rng(42)
        parity = np.array([1, -1, 1, -1])
        p = np.tile(parity, 2)
        s = .08 * (rng.normal(size=(8, 8)) + 1j*rng.normal(size=(8, 8)))
        s = (s + s.T) / 2 * (p[:, None] == p)
        launch = self.chain.launch
        incident_wide = launch[:, (0, 2)]
        returns_narrow = .03j * incident_wide
        y = s @ np.vstack((incident_wide, returns_narrow))
        first = [Column(a, b[:4], b[4:], r) for a, b, r in zip(incident_wide.T, y.T, returns_narrow.T)]
        y = s @ np.vstack((returns_narrow, incident_wide))
        reverse = [Column(a, b[4:], b[:4], r) for a, b, r in zip(incident_wide.T, y.T, returns_narrow.T)]
        e = np.zeros((4, 3, 1, 4))
        h = np.zeros_like(e)
        e[:, 0, 0, :] = h[:, 1, 0, :] = np.eye(4) * np.sqrt(2)
        basis = Basis(e, h, 1.)
        modes = [dict(vector_parity=v, neff_real=2+i*.001, neff_imag=0.) for i, v in enumerate(parity)]
        chain, reciprocal = assemble(*first, reverse, basis, basis, launch, modes, modes)
        np.testing.assert_allclose(chain.input_transmission, s[4:, :4], atol=1e-14)
        np.testing.assert_allclose(chain.output_transmission, s[:4, 4:], atol=1e-14)
        np.testing.assert_allclose(chain.narrow_reflection, s[4:, 4:], atol=1e-14)
        np.testing.assert_allclose(reciprocal, 0., atol=1e-14)
        fields = SimpleNamespace(modes={"incoming": modes, "outgoing": modes}, incoming=basis)
        output = measure_output(reverse, fields, launch)
        np.testing.assert_allclose(output["modal_response"], s[:4, 4:] + .03j * s[:4, :4], atol=1e-14)
        np.testing.assert_allclose(output["wide_return_power"], .03**2, atol=1e-14)

    def test_four_ports_have_unique_tags_and_only_selected_mode_excites(self):
        fields = SimpleNamespace(weights=np.array([0, 0, 1, 0]), beta=np.arange(4), x=[], y=[],
                                 incoming=SimpleNamespace(electric=np.zeros((4, 3, 2, 2))),
                                 modes={"incoming": [dict(family=family, vector_parity=parity)
                                                     for family in ("quasi-TE", "quasi-TM") for parity in (1, -1)]})
        component = Mock()
        feature = component.physics.return_value.feature
        initial = Mock()
        created = [Mock() for _ in range(3)]
        feature.side_effect = lambda tag=None: feature if tag is None else initial
        feature.create.side_effect = created
        with patch("linbo3.comsol_models.sbend.model._interpolation", return_value=("Ex", "Ey", "Ez")):
            _set_ports(Mock(), component, Path("."), fields)
        self.assertEqual([entry.args[0] for entry in feature.create.call_args_list], ["port2", "port3", "port4"])
        for port, enabled in zip((initial, *created), ("off", "off", "on", "off"), strict=True):
            port.set.assert_any_call("PortExcitation", enabled)
