"""Research operations for the straight 3D coupler."""

from linbo3.comsol_models.coupled.analysis import paired_modes
from linbo3.comsol_models.coupler_3d.model import CROSS_WIDTH_UM, GAP
from linbo3.modal_projection import FAMILIES


def output_section(coupled, *, solve=False, mode_count=8, neff_shift=2.15):
    section = coupled.section_fields(gap_um=GAP, cross_width_um=CROSS_WIDTH_UM, mode_count=mode_count,
                                    neff_shift=neff_shift, solve=solve)
    for family in FAMILIES:
        paired_modes(section.modes, family)
    return section


if __name__ == "__main__":
    from linbo3.cli.coupler_3d import main

    main()
