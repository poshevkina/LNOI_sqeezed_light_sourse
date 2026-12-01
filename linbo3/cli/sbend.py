"""Console commands for the S-bend study and the single-case walkthrough."""

import argparse
from pathlib import Path
import re
import sys

from linbo3.artifacts import digest_json, file_hash, read_json
from linbo3.comsol_models.sbend.report import report
from linbo3.comsol_models.sbend.modal_analysis import FAMILIES
from linbo3.comsol_models.sbend.sections import MODEL_PATH, ROOT, SOURCE, check_materials
from linbo3.comsol_models.sbend.workflow import CONFIG, Case, _mode_id, cases
from linbo3.workspace import Workspace
from studies.sbend_coupler import decompose_output, excitation, input_sections


SECTION_LABELS = ("isolated input arm", "wide input pair", "narrow output pair")


def sweep_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    parser.add_argument("--field-root", type=Path)
    parser.add_argument("--case", help="только указанное имя геометрии")
    parser.add_argument("--family", choices=FAMILIES, help="только указанная поляризация")
    parser.add_argument("--job-index", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--no-report", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--verify", action="store_true", help="добавить зеркальный запуск TE и сгущение сетки")
    action = parser.add_mutually_exclusive_group()
    for flag in ("dry-run", "solve-2d", "prepare-mph", "solve", "audit-mesh"):
        action.add_argument("--" + flag, action="store_true")
    args = parser.parse_args(argv)
    config = read_json(args.config)
    cores = config.get("cores", 4)
    report_name = config.get("report", "sbend")
    if not isinstance(report_name, str) or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", report_name):
        parser.error("report должен быть именем отчёта без пути")
    if not _mode_id(cores):
        parser.error("cores должен быть положительным целым числом")
    parameters = list(cases(config, args.verify))
    if args.job_index is not None:
        if not 0 <= args.job_index < len(parameters):
            parser.error("Номер задачи вне диапазона")
        parameters = [parameters[args.job_index]]
    if len({digest_json(item) for item in parameters}) != len(parameters):
        parser.error("Конфиг содержит одинаковые задачи")
    source = args.source.resolve(strict=True)
    if args.dry_run and not MODEL_PATH.is_file():
        selected = [item for item in parameters if (not args.case or item["name"] == args.case)
                    and (not args.family or item["family"] == args.family)]
        if not selected:
            parser.error("По заданным фильтрам нет задач")
        print(f"Нет рабочего 2D-шаблона: {MODEL_PATH}")
        for item in selected:
            print(f"{item['name']} | {item['family']} | {item['side']} | ждёт 2D-шаблон")
        return 0
    check_materials(source)
    root = args.results_root.resolve()
    source_hash = file_hash(source)
    workspace = Workspace(ROOT, results_root=root, field_root=args.field_root,
                          allow_compute=args.solve or args.solve_2d)
    jobs = [Case(workspace, source, source_hash, config, item, cores=cores)
            for item in parameters]
    selected = [job for job in jobs if (not args.case or job.parameters["name"] == args.case)
                and (not args.family or job.parameters["family"] == args.family)]
    if not selected:
        parser.error("По заданным фильтрам нет задач")
    failed = False
    for job in selected:
        status = "solved" if job.ready() else ("prepared" if job.desktop_path() else "missing")
        print(f"{job.folder.name} | {status}", flush=True)
        if args.solve_2d or args.prepare_mph or args.solve:
            try:
                if args.solve_2d:
                    for section in input_sections(job.pair, job.bend, solve=True):
                        print(section.path, flush=True)
                else:
                    _, profiles = excitation(job.pair, job.bend)
                    if args.solve:
                        print(job.bend.solve(profiles).path, flush=True)
                    else:
                        print(job.bend.prepare_mph(profiles), flush=True)
            except Exception as error:
                failed = True
                print(f"{job.folder.name} | {error}", file=sys.stderr, flush=True)
    if args.audit_mesh:
        from linbo3.comsol_models.sbend.mesh_audit import audit_cases
        from linbo3.comsol_models.sbend.radius_analysis import local_mesh_comparison

        audit_cases(selected, local_mesh_comparison(selected), cores=cores)
    if not (args.dry_run or args.solve_2d or args.no_report):
        report(workspace.reports, report_name, jobs)
        print(workspace.reports.path(report_name), flush=True)
    return int(failed)


def walkthrough_main(argv=None):
    from studies.sbend_walkthrough import REFERENCE

    parser = argparse.ArgumentParser(description="Inspect or run one S-bend from three 2D field sections.")
    parser.add_argument("--source", type=Path, default=SOURCE, help="3D source MPH")
    parser.add_argument("--template", type=Path, default=MODEL_PATH, help="working 2D pair MPH")
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    parser.add_argument("--field-root", type=Path)
    action = parser.add_mutually_exclusive_group()
    for flag in ("dry-run", "inspect-fields", "solve-2d", "prepare-mph", "solve", "project"):
        action.add_argument("--" + flag, action="store_true")
    args = parser.parse_args(argv)
    plan_only = not (args.inspect_fields or args.solve_2d or args.prepare_mph or args.solve or args.project)
    parameters = next(cases(REFERENCE))
    print(parameters)
    print(f"2D MPH {args.template}\n3D MPH {args.source}")
    missing = [path for path in (args.template, args.source) if not path.is_file()]
    if missing:
        for path in missing:
            print(f"Missing MPH: {path}", file=sys.stderr)
        if plan_only:
            for label in (*SECTION_LABELS, "3D Frequency Domain"):
                print(f"{label} | blocked by missing MPH")
        return int(not plan_only)

    workspace = Workspace(ROOT, results_root=args.results_root, field_root=args.field_root,
                          allow_compute=args.solve or args.solve_2d)
    job = Case(workspace, args.source.resolve(), file_hash(args.source), REFERENCE, parameters,
               cores=REFERENCE["cores"], model_path=args.template)
    if plan_only:
        for label, section, checksum in zip(SECTION_LABELS, job.sections, job.section_checksums(), strict=True):
            print(f"{label} | {'ready' if checksum else 'needs E/H'} | {section.path}")
        status = "solved" if job.ready() else ("prepared" if job.desktop_path() else "needs Frequency Domain")
        print(f"3D | {status} | {job.output_path}")
        return 0

    try:
        if args.solve or args.prepare_mph or args.solve_2d:
            check_materials(args.source, args.template)
        pair, bend = job.pair, job.bend
        sections, fields = excitation(pair, bend, solve_sections=args.solve_2d)
        for label, section in zip(SECTION_LABELS, sections, strict=True):
            print(f"{label} | ID to n_eff {section.neff}")
        print(f"Selected isolated mode {fields.modes['isolated']}")
        print(f"Selected input pair {fields.modes['incoming']}")
        print(f"Selected output modes {fields.modes['outgoing']}")
        print(f"Launch coefficients {fields.weights}")
        print(f"Capture {fields.modes['capture_fraction']:.4%}")
        print(f"Localization {fields.modes['localization_fraction']:.4%}")
        if args.prepare_mph:
            print(bend.prepare_mph(fields))
        if args.solve:
            result = bend.solve(fields)
            print(result.path)
            with result.open_arrays() as data:
                print(f"Output amplitudes {data['amplitudes']}")
                print(f"Input flux {float(data['input_flux_w']):g} W")
                print(f"Output flux {float(data['total_flux_w']):g} W")
        if args.project:
            result = bend.solve(fields)
            for direction, modes in decompose_output(result, fields).items():
                for (family, symmetry), amplitude in modes.items():
                    print(f"{direction} | {family} | {symmetry} | amplitude={amplitude:g}")
    except (FileNotFoundError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0
