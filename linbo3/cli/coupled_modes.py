"""Command-line entry point for 2D supermode studies."""

import argparse
from pathlib import Path

from linbo3.comsol_models.coupled import MODEL_PATH, CoupledWaveguides2D
from linbo3.comsol_models.coupled.model import SOURCE_PATH
from linbo3.comsol_models.coupled.report import _references, build_report
from linbo3.comsol_models.coupled.template import build_template
from linbo3.workspace import Workspace
from studies import coupled_modes
from studies.coupled_modes import GAPS_UM, MESH_SCALE, MODE_COUNT, REPORT_SETTINGS, SHIFTS


PROJECT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--results-root", type=Path, default=PROJECT / "results")
    parser.add_argument("--verify-tm-turnover", action="store_true",
                        help="Also refine the mesh at gaps 1.6, 1.8 and 2.0 um")
    parser.add_argument("--pilot", action="store_true", help="Study only gap 0.8 µm")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--solve", action="store_true", help="Calculate missing points")
    action.add_argument("--dry-run", action="store_true", help="Show the requested points and cache status")
    args = parser.parse_args()
    try:
        if args.model.resolve() == MODEL_PATH.resolve() and not MODEL_PATH.is_file():
            if not SOURCE_PATH.is_file():
                raise FileNotFoundError(f"Нет исходной 2D-модели: {SOURCE_PATH}")
            if args.dry_run:
                gaps = (.8,) if args.pilot else GAPS_UM
                print(f"SOURCE_MODEL={SOURCE_PATH}")
                print(f"TEMPLATE_MISSING={MODEL_PATH}")
                print(f"GAPS_UM={list(gaps)} | shifts={SHIFTS} | modes={MODE_COUNT}")
                print("Контроль: плотная выборка 0.8; мелкая сетка "
                      + ("0.8" if args.pilot else "0.8, 3.0, 4.0"))
                print("--solve создаст рабочий шаблон и рассчитает недостающие точки.")
                return
            if not args.solve:
                raise FileNotFoundError("Нет рабочего 2D-шаблона. Выполни --solve или "
                                        "python -m linbo3.comsol_models.coupled.template " + str(SOURCE_PATH))
            build_template(SOURCE_PATH, MODEL_PATH)
        workspace = Workspace(PROJECT, results_root=args.results_root, allow_compute=args.solve)
        model = CoupledWaveguides2D(args.model, workspace=workspace)
        options = dict(solve=args.solve, dry_run=args.dry_run)
        pilot, checks = coupled_modes.pilot_search(model, **options)
        runs = pilot if args.pilot else coupled_modes.run_modal_search(model, GAPS_UM, **options)
        if not args.pilot:
            for gap in ((1.6, 1.8, 2., 3., 3.8, 4.) if args.verify_tm_turnover else (3., 3.8, 4.)):
                fine_end = coupled_modes.run_modal_search(model, [gap], **options, scale=MESH_SCALE)
                checks.append(("finer_mesh", gap, fine_end))
        if not args.dry_run:
            name = "coupled-modes-pilot" if args.pilot else "coupled-modes"
            legacy = coupled_modes.run_modal_search(model, [.8], solve=False, dry_run=False, grid=(21, 21),
                                                    shifts=(2.,), count=2)
            missing = build_report(model, runs, pilot, checks, [.8] if args.pilot else GAPS_UM,
                                   settings=REPORT_SETTINGS, legacy=legacy, name=name)
            if args.solve and missing:
                parser.exit(1, f"Не все сдвиги расчёта готовы для {missing} зазоров. См. coverage.csv.\n")
            if args.solve and any(len(_references(check_runs, gap)) < len(SHIFTS)
                                  for _, gap, check_runs in checks):
                parser.exit(1, "Не все контрольные расчёты готовы. См. verification.csv.\n")
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Ошибка: {error}\n")
