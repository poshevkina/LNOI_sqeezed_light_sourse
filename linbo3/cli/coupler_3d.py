"""Commands for the straight coupler, the 2D basis and the E/H export."""

import argparse
import os
from pathlib import Path
import tempfile

import matplotlib.pyplot as plt

from linbo3.artifacts import file_hash, relative_path
from linbo3.comsol_models import CoupledWaveguides2D, StraightCoupler3D
from linbo3.comsol_models.coupled.model import MODEL_PATH as MODEL_2D, SOURCE_PATH as SOURCE_2D
from linbo3.comsol_models.coupler_3d.analysis import project_plane
from linbo3.comsol_models.coupler_3d.model import FAMILIES, GAP, shifts_for_ports
from linbo3.comsol_models.coupler_3d.report import publish_report, report_row
from linbo3.workspace import Workspace
from studies.coupler_3d import output_section


ROOT = Path(__file__).resolve().parents[2]


def find_2d(results, models):
    reports = [results / "studies" / name for name in ("coupled-modes", "coupled-modes-pilot")]
    for report in reports:
        try:
            return report, {model.family: model.load_pair(report) for model in models}
        except (OSError, ValueError, KeyError):
            continue
    raise FileNotFoundError("No verified 2D modes at g=0.8. Run --solve-2d first.")


def solve_2d(results):
    from linbo3.comsol_models.coupled.report import build_report
    from studies.coupled_modes import REPORT_SETTINGS, pilot_search, run_modal_search

    if not MODEL_2D.is_file():
        CoupledWaveguides2D.prepare_template(SOURCE_2D, MODEL_2D)
    model = CoupledWaveguides2D(MODEL_2D, workspace=Workspace(ROOT, results_root=results, allow_compute=True))
    base, checks = pilot_search(model, solve=True, dry_run=False)
    legacy = run_modal_search(model, [GAP], solve=False, dry_run=False, grid=(21, 21), shifts=(2.,), count=2)
    build_report(model, base, base, checks, [GAP], settings=REPORT_SETTINGS,
                 legacy=legacy, name="coupled-modes-pilot")
    return results / "studies" / "coupled-modes-pilot"


def run(results, *, families=FAMILIES, solve=False, prepare_only=False, dry_run=False, keep_solution=False):
    workspace = Workspace(ROOT, results_root=results, allow_compute=solve and not dry_run)
    models = [StraightCoupler3D(family=family, workspace=workspace) for family in families]
    cache = workspace.comsol_results
    source, pairs = find_2d(workspace.results_root, models)
    target = workspace.reports.path("coupler-3d")
    rows, solved = [], []
    for model in models:
        pair = pairs[model.family]
        location = model.artifacts(pair)
        result = cache.load_straight(location)
        status = "solved" if result else ("prepared" if cache.prepared_straight(location) else "missing")
        shifts = shifts_for_ports(pair)
        print(f"{model.family}: g={model.gap_um:g}; port search n_eff={shifts}; {status}", flush=True)
        row = report_row(target, model, pair, location, source, status)
        needs_solution = keep_solution and cache.saved_straight_solution(location) is None
        if not dry_run and (result is None or needs_solution):
            try:
                if solve:
                    result = model.solve(pair, keep_solution=keep_solution)
                    row["status"] = "solved"
                elif prepare_only:
                    model.prepare_mph(pair)
                    row["status"] = "prepared"
            except (OSError, ValueError, RuntimeError) as error:
                row.update(status="error", diagnostic=str(error))
        if result is not None and row["status"] == "solved" and not dry_run:
            solved.append((model, pair, result, row))
        if keep_solution and row["status"] == "solved":
            print(cache.saved_straight_solution(location), flush=True)
        rows.append(row)
    if not dry_run:
        publish_report(workspace.reports, rows, solved, families, source)
    return rows


def main(argv=None):
    plt.switch_backend('Agg')
    parser=argparse.ArgumentParser(description="Solve the straight coupler with four Numeric BMA ports.")
    parser.add_argument('--results-root',type=Path,default=ROOT/'results')
    parser.add_argument('--family',choices=FAMILIES)
    parser.add_argument('--scratch-dir',type=Path,help='COMSOL temporary directory; choose a disk with enough free space')
    parser.add_argument('--gap',type=float,choices=[GAP],default=GAP)
    parser.add_argument("--keep-solution", action="store_true", help="keep solved.mph for a later E/H export")
    actions=parser.add_mutually_exclusive_group()
    actions.add_argument('--solve',action='store_true')
    actions.add_argument('--solve-2d',action='store_true', help='run and publish the 2D port-mode study only')
    actions.add_argument('--prepare-mph',action='store_true')
    actions.add_argument('--dry-run',action='store_true')
    args=parser.parse_args(argv)
    if args.keep_solution and not args.solve:
        parser.error("--keep-solution requires --solve")
    if args.scratch_dir:
        scratch=args.scratch_dir.resolve();scratch.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryFile(dir=scratch) as check:
            check.write(b'write-check')
        for key in ('COMSOL_TMPDIR','TEMP','TMP'):
            os.environ[key]=str(scratch)
        tempfile.tempdir=str(scratch)
    try:
        if args.solve_2d:
            print(solve_2d(args.results_root.resolve()), flush=True)
            return
        rows=run(args.results_root.resolve(),families=(args.family,) if args.family else FAMILIES,
                 solve=args.solve,prepare_only=args.prepare_mph,dry_run=args.dry_run,
                 keep_solution=args.keep_solution)
    except (OSError,ValueError,RuntimeError) as error:parser.exit(1,f'Error: {error}\n')
    if args.solve and any(r['status']!='solved' for r in rows):parser.exit(1,'Unsolved cases: see results/studies/coupler-3d/summary.csv\n')


def output_main(argv=None):
    parser = argparse.ArgumentParser(description="Manual basis, export and projection steps.")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--results-root", type=Path, default=ROOT / "results")
    common.add_argument("--field-root", type=Path)
    common.add_argument("--template", type=Path, default=MODEL_2D)
    commands = parser.add_subparsers(dest="action", required=True)
    basis = commands.add_parser("basis", parents=[common], help="inspect or explicitly solve the 2D output basis")
    basis.add_argument("--solve", action="store_true")
    export = commands.add_parser("export", parents=[common], help="sample a solved MPH")
    export.add_argument("--mph", type=Path, required=True)
    export.add_argument("--dataset", required=True, help="tag of a 3D Solution dataset")
    export.add_argument("--solution-number", type=int, required=True)
    export.add_argument("--outer-solution-number", type=int)
    export.add_argument("--distance-um", type=float, required=True, help="section distance from the inlet")
    export.add_argument("--electric", nargs=3, metavar=("EX", "EY", "EZ"), required=True,
                        help="expressions for the total complex electric field")
    export.add_argument("--magnetic", nargs=3, metavar=("HX", "HY", "HZ"), required=True,
                        help="expressions for the total complex magnetic field")
    export.add_argument("--flux", default="ewbe.Poavz", help="reference time-averaged axial power density")
    export.add_argument("--output", type=Path, required=True)
    for command in (basis, export):
        command.add_argument("--mode-count", type=int, default=8)
        command.add_argument("--neff-shift", type=float, default=2.15)
    project = commands.add_parser("project", parents=[common], help="project saved E/H in Python")
    project.add_argument("plane", type=Path)
    args = parser.parse_args(argv)
    try:
        allow_compute = args.action == "basis" and args.solve
        workspace = Workspace(ROOT, results_root=args.results_root, field_root=args.field_root,
                              allow_compute=allow_compute)
        if not args.template.is_file():
            raise FileNotFoundError(f"Working 2D template not found: {args.template}. See docs/workflow.md.")
        coupled = CoupledWaveguides2D(args.template, workspace=workspace)
        if args.action == "project":
            plane, recipe = workspace.comsol_results.load_plane(args.plane)
            count = recipe["section_settings"]["count"]
            shift = recipe["section_settings"]["shift"]
        else:
            count, shift = args.mode_count, args.neff_shift
        try:
            section = output_section(coupled, solve=allow_compute, mode_count=count, neff_shift=shift)
        except FileNotFoundError as error:
            raise FileNotFoundError(f"{error}\nДля отсутствующего сечения запустите basis --solve.") from error
        if args.action == "basis":
            print(section.path)
        elif args.action == "export":
            source = args.mph.resolve(strict=True)
            if source.suffix.lower() != ".mph":
                raise ValueError("Choose a solved .mph file")
            checksum = file_hash(source)
            coupler = StraightCoupler3D(model_path=source)
            plane = coupler.export_output_plane(
                section, dataset=args.dataset, solution_number=args.solution_number,
                outer_solution_number=args.outer_solution_number, distance_um=args.distance_um,
                electric_expr=args.electric, magnetic_expr=args.magnetic, flux_expr=args.flux,
            )
            if file_hash(source) != checksum:
                raise ValueError("The solved MPH changed during export")
            recipe = dict(
                version=1, source=relative_path(args.output.resolve().parent, source), source_sha256=checksum,
                dataset=args.dataset, solution_number=args.solution_number, outer_solution_number=args.outer_solution_number,
                distance_um=args.distance_um, electric_expr=args.electric, magnetic_expr=args.magnetic,
                flux_expr=args.flux, section_sha256=section.sha256, section_settings=section.settings,
            )
            print(workspace.comsol_results.save_plane(args.output, plane, recipe))
        else:
            if recipe["section_sha256"] != section.sha256 or recipe["section_settings"] != section.settings:
                raise ValueError("The verified 2D section differs from the basis recorded during export")
            modes, flux, residual = project_plane(plane, section)
            print(f"Net flux toward outlet: {flux:.9g} W | residual after projection: {residual:.9g} W")
            for direction, values in modes.items():
                for (family, symmetry), amplitude in values.items():
                    print(f"{direction:8} {family:8} {symmetry:13} {amplitude:.9g}")
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
