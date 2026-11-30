"""Compare guided supermodes of a fixed-width pair over a series of gaps."""

from copy import copy


WIDTH_UM = 0.5
GAPS_UM = tuple(g / 10 for g in range(6, 41, 2))
WAVELENGTH_UM = 1.55
MODE_COUNT = 8
SHIFTS = (2.15, 2.05)
FIELD_GRID = (241, 201)
DENSE_GRID = (482, 402)
MESH_SCALE = .7
FAMILIES = ("quasi-TE", "quasi-TM")
REPORT_SETTINGS = dict(width_um=WIDTH_UM, wavelength_um=WAVELENGTH_UM, shifts=list(SHIFTS),
                       mode_count=MODE_COUNT, field_grid=list(FIELD_GRID), refined_mesh_scale=MESH_SCALE)


def run_modal_search(model, gaps, *, solve, dry_run, grid=FIELD_GRID, scale=1., shifts=SHIFTS, count=MODE_COUNT):
    model = copy(model)
    model.width_um = WIDTH_UM
    model.gaps_um = tuple(gaps)
    model.wavelength_um = WAVELENGTH_UM
    model.mode_count = count
    model.field_grid = grid
    model.mesh_scale = scale
    runs = {}
    for shift in shifts:
        model.neff_shift = shift
        try:
            runs[shift] = model.modes(solve=solve, dry_run=dry_run, allow_partial=True)
        except (OSError, ValueError, RuntimeError) as error:
            if not solve:
                raise
            print(error, flush=True)
            runs[shift] = model.modes(solve=False, allow_partial=True)
    return runs


def pilot_search(model, *, solve, dry_run):
    gap = .8
    base = run_modal_search(model, [gap], solve=solve, dry_run=dry_run)
    dense = run_modal_search(model, [gap], solve=solve, dry_run=dry_run, grid=DENSE_GRID)
    refined = run_modal_search(model, [gap], solve=solve, dry_run=dry_run, scale=MESH_SCALE)
    return base, [("dense_sampling", gap, dense), ("finer_mesh", gap, refined)]


if __name__ == "__main__":
    from linbo3.cli.coupled_modes import main

    main()
