"""Run stages of the R150 coupler chain independently."""

import argparse
from pathlib import Path
from shutil import copy2
from queue import Empty, Queue
import subprocess
import sys
from threading import Thread
from time import monotonic

import numpy as np

from linbo3.artifacts import file_hash, file_lock, read_json
from linbo3.comsol_models.coupled.model import CoupledWaveguides2D
from linbo3.comsol_models.sbend.model import SBendCoupler3D
from linbo3.comsol_models.sbend.sections import MODEL_PATH, ROOT, SOURCE, check_materials
from linbo3.workspace import Workspace
from studies.sbend_chain import assemble, measure_output, mode_parities, reference_column, run_transition, scattering_columns
from studies.sbend_coupler import input_sections


REPORT = "sbend-chain-r150"
CASES = {
    "pilot-te": ("input", "quasi-TE", "left", None),
    "in-te": ("input", "quasi-TE", "left", None),
    "in-tm": ("input", "quasi-TM", "left", None),
    "out-te": ("output", "quasi-TE", "left", None),
    "out-tm": ("output", "quasi-TM", "left", None),
    "mirror-te": ("input", "quasi-TE", "right", None),
    "out-te-even": ("output", "quasi-TE", "left", 1),
    "out-te-odd": ("output", "quasi-TE", "left", -1),
    "out-tm-even": ("output", "quasi-TM", "left", 1),
    "out-tm-odd": ("output", "quasi-TM", "left", -1),
}
PRODUCTION_CASES = ("out-te", "out-tm", "in-te", "in-tm")
OUTPUT_CASES = PRODUCTION_CASES[:2]
CHAIN_CONFIG = ROOT / "run_config_sbend_chain.json"
PILOT_GEOMETRY = dict(name="r150", g_in=4., g_out=.9, R1=150., R2=150., L_in=3., L_out=3.)


def adapter(workspace, case, cores, config=None):
    transition, family, side, parity = CASES[case]
    # The historical pilot is immutable. A custom geometry can use its own
    # separately solved reference without replacing the published pilot.
    geometry = PILOT_GEOMETRY if case == "pilot-te" else (
        read_json(CHAIN_CONFIG) if config is None else config)["geometry"]
    ln, bulk = (.22, .42) if case == "pilot-te" else (geometry["ln_hmax_um"], geometry["bulk_hmax_um"])
    direct_solver = None if case == "pilot-te" else geometry.get("direct_solver")
    return SBendCoupler3D(SOURCE, name=f"{geometry['name']}-{case}",
                        input_gap_um=geometry["g_in"], output_gap_um=geometry["g_out"],
                        radius_1_um=geometry["R1"], radius_2_um=geometry["R2"],
                        input_length_um=geometry["L_in"], output_length_um=geometry["L_out"],
                        family=family, side=side, transition=transition, launch_parity=parity,
                        ln_hmax_um=ln, bulk_hmax_um=bulk, spatial=2,
                        direct_solver=direct_solver, cores=cores, workspace=workspace)


def supervise(command, warn_s=1800):
    """Follow the worker without imposing a solve deadline."""
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace") as process:
        lines = Queue()

        def read():
            for line in process.stdout:
                lines.put(line)
            lines.put(None)

        Thread(target=read, daemon=True).start()
        started = None
        warned = False
        try:
            while True:
                try:
                    line = lines.get(timeout=1.)
                except Empty:
                    line = ""
                if line is None:
                    return process.wait()
                if line:
                    print(line, end="", flush=True)
                    if " | решение COMSOL" in line:
                        started = monotonic()
                    if line.startswith("EWFD_SOLVE_FINISHED"):
                        started = None
                if started is None:
                    continue
                elapsed = monotonic() - started
                if elapsed >= warn_s and not warned:
                    print("EWFD работает 30 минут и продолжает считать без лимита времени.", flush=True)
                    warned = True
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def run_series(workspace, command, report=REPORT, queue=PRODUCTION_CASES, comparable=True):
    with file_lock(workspace.results_root / f".{report}-series.lock", wait=False):
        failures = []
        for case in queue:
            print(f"=== {case} ===", flush=True)
            status = supervise([*command, "--worker", case])
            if status:
                failures.append(case)
                print(f"Ошибка {case}, код {status}. Перехожу к следующей задаче.", flush=True)
            elif subprocess.run([*command, "--inspect", case]).returncode:
                print(f"Не собрался отдельный отчёт {case}, исходный кэш сохранён.", flush=True)
            if case == "out-tm" and not any(name in failures for name in OUTPUT_CASES):
                if subprocess.run([*command, "--report-output"]).returncode:
                    print("Не собрался отчёт выходного перехода, исходный кэш сохранён.", flush=True)
            if case == "in-te" and not status and comparable:
                status = subprocess.run([*command, "--mesh-check"]).returncode
                if not status:
                    check = read_json(workspace.reports.path(f"{report}-mesh") / "mesh-convergence.json")
                    if not check["mesh_agrees"]:
                        print("Сетки расходятся по мощности или фазе. Диагностика сохранена, серия продолжается.",
                              flush=True)
        if failures:
            print("Незавершённые задачи: " + ", ".join(failures), file=sys.stderr)
            return 1
        return subprocess.run([*command, "--report"]).returncode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    parser.add_argument("--field-root", type=Path)
    parser.add_argument("--cores", type=int)
    parser.add_argument("--config", type=Path, default=CHAIN_CONFIG)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--dry-run", action="store_true")
    actions.add_argument("--solve-2d", action="store_true")
    actions.add_argument("--inspect-2d", action="store_true")
    actions.add_argument("--solve", choices=tuple(name for name in CASES if name != "pilot-te"))
    actions.add_argument("--inspect", choices=CASES)
    actions.add_argument("--mesh-check", action="store_true")
    actions.add_argument("--report-output", action="store_true")
    actions.add_argument("--report-bs", action="store_true", help="передача всего BS и общий вход TE + TM")
    actions.add_argument("--audit-propagation", action="store_true", help="проверка опорных плоскостей и перекачки по готовым полям")
    actions.add_argument("--design-study", action="store_true", help="подбор длины BS/PBS по готовым матрицам")
    actions.add_argument("--export-top-view", action="store_true", help="экспорт комплексных E/H из сохранённых решённых MPH")
    actions.add_argument("--top-view", action="store_true", help="когерентные карты сверху по готовым полям")
    actions.add_argument("--report", action="store_true")
    actions.add_argument("--series", action="store_true", help="четыре прогона на рабочей сетке и отчёт")
    actions.add_argument("--worker", choices=tuple(name for name in CASES if name != "pilot-te"), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        config = read_json(args.config)
        args.cores = args.cores if args.cores is not None else config.get("cores", 4)
        if type(args.cores) is not int or args.cores < 1:
            parser.error("--cores должно быть положительным целым")
        report = config.get("report", REPORT)
        workspace = Workspace(ROOT, results_root=args.results_root, field_root=args.field_root,
                              allow_compute=bool(args.solve_2d or args.worker))
        workspace.reports.path(report)
        pair = CoupledWaveguides2D(MODEL_PATH, mode_count=12, neff_shift=2.15,
                                  cores=args.cores, workspace=workspace)
        jobs = {name: adapter(workspace, name, args.cores, config) for name in CASES}
        reference = jobs["pilot-te"]
        section_case = jobs["in-te"]
        comparable = all(getattr(reference, key) == getattr(section_case, key) for key in
                         ("input_gap_um", "output_gap_um", "radius_1_um", "radius_2_um",
                          "input_length_um", "output_length_um"))
        active_cases = tuple(jobs) if comparable else tuple(name for name in jobs if name != "pilot-te")
        if args.design_study:
            from linbo3.comsol_models.sbend.design_report import write_design_report
            from linbo3.comsol_models.sbend.sections import WIDTH_UM

            name = f"{report}-design"
            geometry = tuple(config["geometry"][key] for key in ("g_in", "g_out", "R1", "R2", "L_in", "L_out"))
            existing_pdf = workspace.reports.path(name) / "README.pdf"
            with workspace.reports.publish(name) as output:
                write_design_report(workspace.reports.path(report), output, geometry, WIDTH_UM,
                                    top_view=workspace.reports.path(f"{report}-top-view"))
                if existing_pdf.is_file():
                    copy2(existing_pdf, output / existing_pdf.name)
            print(workspace.reports.path(name))
            return 0
        if args.report_bs:
            from linbo3.comsol_models.sbend.bs_report import write_bs_report

            name = f"{report}-bs"
            portable = workspace.reports.path(name) / "transfer-matrices.npz"
            with workspace.reports.publish(name) as output:
                write_bs_report(workspace.reports.path(report), output, portable)
            print(workspace.reports.path(name))
            return 0
        check_materials(SOURCE, MODEL_PATH)
        if args.solve_2d:
            sections = input_sections(pair, section_case, solve=True)
            for section in sections:
                print(section.path)
            return 0
        try:
            isolated, wide, narrow = input_sections(pair, section_case)
        except FileNotFoundError as error:
            if args.dry_run:
                for name in active_cases:
                    print(f"{name} | ждёт 2D-профили")
                print(f"{error}\nСледующий этап: --solve-2d")
                return 0
            raise FileNotFoundError(f"{error}\nСначала запустите --solve-2d.") from error

        if args.worker:
            print(run_transition(pair, jobs[args.worker]).path)
            return 0
        if args.inspect_2d:
            from linbo3.comsol_models.sbend.chain_report import write_section_modes, write_straight_report

            fields = section_case.build_profiles(isolated=isolated, wide=wide, narrow=narrow)
            outlet = jobs["out-te"].build_profiles(isolated=isolated, wide=wide, narrow=narrow)
            name = f"{report}-straight"
            with workspace.reports.publish(name) as output:
                write_straight_report(output, fields)
                write_section_modes(output, "wide-output-modes", outlet)
            print(workspace.reports.path(name))
            return 0
        if args.solve or args.series:
            command = [sys.executable, "-X", "utf8", "-u", "-m", "studies.sbend_chain",
                       "--results-root", str(workspace.results_root), "--field-root", str(workspace.field_root),
                       "--cores", str(args.cores), "--config", str(args.config.resolve())]
            if args.series:
                queue = config.get("queue", PRODUCTION_CASES)
                if not queue or any(case not in CASES or case == "pilot-te" for case in queue):
                    raise ValueError("queue должна содержать расчётные случаи без pilot-te")
                return run_series(workspace, command, report, queue, comparable)
            return supervise([*command, "--worker", args.solve])

        sections = (isolated, wide, narrow)
        source_hash = file_hash(SOURCE)
        checksums = tuple(section.sha256 for section in sections)
        results = {}
        missing = []
        for name in active_cases:
            bend = jobs[name]
            cache = workspace.comsol_results
            location = cache.sbend(bend.settings(), source_hash, [section.settings for section in sections])
            result = cache.load_sbend(location, checksums)
            if result is None:
                missing.append(name)
            else:
                results[name] = result
            print(f"{name} | {'готово' if result else 'нет 3D-кэша'} | {location.folder}")
        if args.dry_run:
            return 0
        if args.inspect:
            if args.inspect not in results:
                raise FileNotFoundError(f"Сначала запустите --solve {args.inspect}.")
            from linbo3.comsol_models.sbend.chain_report import plot_transition

            name = f"{report}-{args.inspect}"
            with workspace.reports.publish(name) as output:
                plot_transition(output, results[args.inspect])
            print(workspace.reports.path(name))
            return 0
        if args.mesh_check:
            from linbo3.comsol_models.sbend.chain_report import mesh_check

            required = ("pilot-te", "in-te")
            if any(name not in results for name in required):
                raise FileNotFoundError("Для сравнения сеток нужны --solve pilot-te и --solve in-te.")
            name = f"{report}-mesh"
            with workspace.reports.publish(name) as output:
                mesh_check(output, *(reference_column(results[case]) for case in required))
            print(workspace.reports.path(name))
            return 0
        required = OUTPUT_CASES if args.report_output else PRODUCTION_CASES
        required_missing = [name for name in required if name in missing]
        if required_missing:
            raise FileNotFoundError("Запустите отдельно: " + ", ".join(f"--solve {name}" for name in required_missing))

        if args.export_top_view:
            from linbo3.comsol_models.sbend.top_view_export import load_top_fields

            for name in (*PRODUCTION_CASES, "mirror-te"):
                if name in results:
                    load_top_fields(results[name], export=True, cores=args.cores)
            return 0

        fields = {name: jobs[name].build_profiles(isolated=isolated, wide=wide, narrow=narrow)
                  for name in ("in-te", "in-tm")}
        left_te, left_tm = fields["in-te"], fields["in-tm"]
        p = mode_parities(left_te.modes["incoming"])
        launch = np.column_stack((left_te.weights, p * left_te.weights, left_tm.weights, p * left_tm.weights))
        columns = {name: reference_column(result) for name, result in results.items()}
        outgoing = [columns[name] for name in OUTPUT_CASES]
        if args.report_output:
            from linbo3.comsol_models.sbend.chain_report import write_output_report

            name = f"{report}-output"
            with workspace.reports.publish(name) as output:
                write_output_report(output, measure_output(outgoing, left_te, launch))
            print(workspace.reports.path(name))
            return 0
        chain, reciprocity = assemble(columns["in-te"], columns["in-tm"], outgoing, left_te.incoming,
                                      left_te.outgoing, launch, left_te.modes["outgoing"], left_te.modes["incoming"])

        if args.top_view:
            from linbo3.comsol_models.sbend.top_view import write_top_view

            name = f"{report}-top-view"
            incident, _ = scattering_columns(columns["in-te"], columns["in-tm"], outgoing,
                                              left_te.modes["outgoing"], left_te.modes["incoming"])
            geometry = tuple(config["geometry"][key] for key in ("g_in", "g_out", "R1", "R2", "L_in", "L_out"))
            with workspace.reports.publish(name) as output:
                write_top_view(output, workspace.reports.path(f"{report}-design"), results, chain,
                               left_te, incident, geometry)
            print(workspace.reports.path(name))
            return 0

        if args.audit_propagation:
            from linbo3.comsol_models.sbend.chain_report import _mesh_comparison
            from linbo3.comsol_models.sbend.propagation_report import write_propagation_report

            name = f"{report}-propagation"
            summary = _mesh_comparison(columns["pilot-te"], columns["in-te"])[2] if "pilot-te" in columns else {}
            if "mirror-te" in columns:
                measured = columns["mirror-te"]
                predicted = (chain.input_transmission @ measured.incident
                             + chain.narrow_reflection @ measured.return_wave)
                summary["independent_max_amplitude_error"] = {
                    "mirror-te": float(np.max(abs(measured.transmitted - predicted)))}
            with workspace.reports.publish(name) as output:
                write_propagation_report(output, chain, left_te, results, summary,
                                         jobs["in-te"].output_length_um, reciprocity)
            print(workspace.reports.path(name))
            return 0

        from linbo3.comsol_models.sbend.chain_report import write_chain_report

        with workspace.reports.publish(report) as output:
            write_chain_report(output, chain, left_te, results, columns, reciprocity)
        print(workspace.reports.path(report))
        return 0
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        print(error, file=sys.stderr)
        return 1
