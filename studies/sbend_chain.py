"""One R150 transition at a time, then coherent assembly from verified fields."""

from dataclasses import dataclass

import numpy as np

from linbo3.comsol_models.sbend.modal_analysis import modal_beta
from linbo3.coupler_chain import Chain, fitted_matrix, reciprocity_metric, translate, wide_arm_basis
from studies.sbend_coupler import excitation


@dataclass(frozen=True)
class Column:
    incident: np.ndarray
    reflected: np.ndarray
    transmitted: np.ndarray
    return_wave: np.ndarray

    def mirrored(self, p_in, p_out):
        return Column(p_in * self.incident, p_in * self.reflected, p_out * self.transmitted,
                      p_out * self.return_wave)

    def parity_component(self, p_in, p_out, parity):
        return self.mirrored(p_in == parity, p_out == parity)


def reference_column(result):
    """Use measured incident phasors and remove the extra lengths of the leads."""
    with result.open_arrays() as arrays:
        offsets = arrays["reference_z_um"] - arrays["z_um"]
        incident, reflected = translate(arrays["input_amplitudes"], modal_beta(result.modes["incoming"]), offsets[0])
        transmitted, return_wave = translate(arrays["amplitudes"], modal_beta(result.modes["outgoing"]), offsets[1])
    return Column(incident, reflected, transmitted, return_wave)


def mode_parities(modes):
    return np.sign([mode["vector_parity"] for mode in modes])


def separated_output_columns(columns, narrow_modes, wide_modes):
    p_narrow, p_wide = mode_parities(narrow_modes), mode_parities(wide_modes)
    return [column.parity_component(p_narrow, p_wide, parity)
            for column in columns for parity in (1, -1)]


def measure_output(outgoing, fields, launch):
    columns = separated_output_columns(outgoing, fields.modes["outgoing"], fields.modes["incoming"])
    incident = np.column_stack([column.incident for column in columns])
    transmitted = np.column_stack([column.transmitted for column in columns])
    reflected = np.column_stack([column.reflected for column in columns])
    returned = np.column_stack([column.return_wave for column in columns])
    modal_response = fitted_matrix(incident, transmitted)
    return_response = fitted_matrix(incident, returned)
    wide_gram = fields.incoming.gram
    transmission_power = np.einsum("ij,il,lj->j", modal_response.conj(), wide_gram, modal_response).real
    # A z reflection reverses the sign of the flux product, so the forward
    # Gram gives the positive magnitude of the backward guided power.
    back_power = np.einsum("ij,il,lj->j", return_response.conj(),
                           wide_gram, return_response).real
    readout = wide_arm_basis(launch, wide_gram)
    return dict(incident=incident, transmitted=transmitted, reflected=reflected, return_wave=returned,
                modal_response=modal_response, arm_response=np.linalg.solve(readout, modal_response),
                arm_readout_basis=readout,
                wide_return_response=return_response, wide_return_power=back_power,
                wide_transmitted_power=transmission_power)


def scattering_columns(input_te, input_tm, output_columns, narrow_modes, wide_modes):
    p_wide, p_narrow = mode_parities(wide_modes), mode_parities(narrow_modes)
    inputs = (input_te, input_te.mirrored(p_wide, p_narrow), input_tm, input_tm.mirrored(p_wide, p_narrow))
    outlets = separated_output_columns(output_columns, narrow_modes, wide_modes)
    incident = [np.r_[c.incident, c.return_wave] for c in inputs] + [np.r_[c.return_wave, c.incident] for c in outlets]
    outgoing = [np.r_[c.reflected, c.transmitted] for c in inputs] + [np.r_[c.transmitted, c.reflected] for c in outlets]
    return np.column_stack(incident), np.column_stack(outgoing)


def assemble(input_te, input_tm, output_columns, wide, narrow, launch, narrow_modes, wide_modes):
    incident, outgoing = scattering_columns(input_te, input_tm, output_columns, narrow_modes, wide_modes)
    scattering = fitted_matrix(incident, outgoing)

    chain = Chain(modal_beta(narrow_modes), launch, scattering[4:, :4], scattering[:4, 4:],
                  scattering[4:, 4:], scattering[:4, :4], readout=wide_arm_basis(launch, wide.gram))
    reciprocity = (reciprocity_metric(narrow) @ chain.input_transmission
                   - (reciprocity_metric(wide) @ chain.output_transmission).T)
    return chain, reciprocity


def run_transition(pair, bend):
    _, fields = excitation(pair, bend)
    return bend.solve(fields)


if __name__ == "__main__":
    from linbo3.cli.sbend_chain import main

    raise SystemExit(main())
