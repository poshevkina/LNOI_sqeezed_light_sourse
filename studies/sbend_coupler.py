"""S-bend study: obtain three 2D sections and excite the 3D model."""

from linbo3.modal_projection import project_output


def input_sections(pair, bend, *, solve=False):
    """Three physical sections on one transverse grid."""
    options = dict(cross_width_um=bend.cross_width_um, mode_count=pair.mode_count,
                   neff_shift=pair.neff_shift, solve=solve)
    isolated = pair.section_fields(gap_um=bend.input_gap_um, isolated=True, **options)
    wide = pair.section_fields(gap_um=bend.input_gap_um, **options)
    narrow = pair.section_fields(gap_um=bend.output_gap_um, **options)
    return isolated, wide, narrow


def excitation(pair, bend, *, solve_sections=False):
    isolated, wide, narrow = input_sections(pair, bend, solve=solve_sections)
    profiles = bend.build_profiles(isolated=isolated, wide=wide, narrow=narrow)
    return (isolated, wide, narrow), profiles


def decompose_output(result, profiles):
    electric, magnetic = result.output_fields()
    return project_output(electric, magnetic, profiles.outgoing, profiles.modes["outgoing"])


if __name__ == "__main__":
    from linbo3.cli.sbend import sweep_main

    raise SystemExit(sweep_main())
