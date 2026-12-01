"""Editable geometry and excitation for one S-bend."""


# Edit this case to change geometry, polarization or selected COMSOL solution IDs.
REFERENCE = {
    "cores": 4,
    "mode_count": 8,
    "neff_shift": 2.15,
    "geometries": [
        dict(name="reference", g_in=3.0, g_out=1.0, R1=25.0, R2=25.0, L_in=3.0, L_out=3.0),
    ],
    "inputs": [dict(family="quasi-TE", side="left", mode_id=None, input_pair_ids=None)],
}


if __name__ == "__main__":
    from linbo3.cli.sbend import walkthrough_main

    raise SystemExit(walkthrough_main())
