"""Run stages of the R150 coupler chain independently."""

import argparse
from pathlib import Path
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
from studies.sbend_chain import assemble, measure_output, mode_parities, reference_column, run_transition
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


def adapter(workspace, case, cores):
    transition, family, side, parity = CASES[case]
    ln, bulk = (.22, .42) if case == "pilot-te" else (.29, .70)
    direct_solver = None if case == "pilot-te" else "pardiso"
    return SBendCoupler3D(SOURCE, name=f"r150-{case}", input_gap_um=4., output_gap_um=.9,
                        radius_1_um=150., radius_2_um=150., input_length_um=3., output_length_um=3.,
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


def run_series(workspace, command):
    with file_lock(workspace.results_root / f".{REPORT}-series.lock", wait=False):
        failures = []
        for case in PRODUCTION_CASES:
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
            if case == "in-te" and not status:
                status = subprocess.run([*command, "--mesh-check"]).returncode
                if not status:
                    check = read_json(workspace.reports.path(f"{REPORT}-mesh") / "mesh-convergence.json")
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
    parser.add_argument("--cores", type=int, default=4)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--dry-run", action="store_true")
    actions.add_argument("--solve-2d", action="store_true")
    actions.add_argument("--inspect-2d", action="store_true")
    actions.add_argument("--solve", choices=tuple(name for name in CASES if name != "pilot-te"))
    actions.add_argument("--inspect", choices=CASES)
    actions.add_argument("--mesh-check", action="store_true")
    actions.add_argument("--report-output", action="store_true")
    actions.add_argument("--report-bs", action="store_true", help="передача всего BS и общий вход TE + TM")
    actions.add_argument("--report", action="store_true")
    actions.add_argument("--series", action="store_true", help="четыре прогона на рабочей сетке и отчёт")
    actions.add_argument("--worker", choices=tuple(name for name in CASES if name != "pilot-te"), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.cores < 1:
        parser.error("--cores должно быть положительным")

    workspace = Workspace(ROOT, results_root=args.results_root, field_root=args.field_root,
                          allow_compute=bool(args.solve_2d or args.worker))
    pair = CoupledWaveguides2D(MODEL_PATH, mode_count=12, neff_shift=2.15, cores=args.cores, workspace=workspace)
    jobs = {name: adapter(workspace, name, args.cores) for name in CASES}
    try:
        if args.report_bs:
            from linbo3.comsol_models.sbend.bs_report import write_bs_report

            name = f"{REPORT}-bs"
            portable = workspace.reports.path(name) / "transfer-matrices.npz"
            with workspace.reports.publish(name) as output:
                write_bs_report(workspace.reports.path(REPORT), output, portable)
            print(workspace.reports.path(name))
            return 0
        check_materials(SOURCE, MODEL_PATH)
        if args.solve_2d:
            sections = input_sections(pair, jobs["pilot-te"], solve=True)
            for section in sections:
                print(section.path)
            return 0
        try:
            isolated, wide, narrow = input_sections(pair, jobs["pilot-te"])
        except FileNotFoundError as error:
            if args.dry_run:
                for name in CASES:
                    print(f"{name} | ждёт 2D-профили")
                print(f"{error}\nСледующий этап: --solve-2d")
                return 0
            raise FileNotFoundError(f"{error}\nСначала запустите --solve-2d.") from error

        if args.worker:
            print(run_transition(pair, jobs[args.worker]).path)
            return 0
        if args.inspect_2d:
            from linbo3.comsol_models.sbend.chain_report import write_section_modes, write_straight_report

            fields = jobs["pilot-te"].build_profiles(isolated=isolated, wide=wide, narrow=narrow)
            outlet = jobs["out-te"].build_profiles(isolated=isolated, wide=wide, narrow=narrow)
            name = f"{REPORT}-straight"
            with workspace.reports.publish(name) as output:
                write_straight_report(output, fields)
                write_section_modes(output, "wide-output-modes", outlet)
            print(workspace.reports.path(name))
            return 0
        if args.solve or args.series:
            command = [sys.executable, "-X", "utf8", "-u", "-m", "studies.sbend_chain",
                       "--results-root", str(workspace.results_root), "--field-root", str(workspace.field_root),
                       "--cores", str(args.cores)]
            if args.series:
                return run_series(workspace, command)
            return supervise([*command, "--worker", args.solve])

        sections = (isolated, wide, narrow)
        source_hash = file_hash(SOURCE)
        checksums = tuple(section.sha256 for section in sections)
        results = {}
        missing = []
        for name, bend in jobs.items():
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
            if args.inspect in missing:
                raise FileNotFoundError(f"Сначала запустите --solve {args.inspect}.")
            from linbo3.comsol_models.sbend.chain_report import plot_transition

            name = f"{REPORT}-{args.inspect}"
            with workspace.reports.publish(name) as output:
                plot_transition(output, results[args.inspect])
            print(workspace.reports.path(name))
            return 0
        if args.mesh_check:
            from linbo3.comsol_models.sbend.chain_report import mesh_check

            required = ("pilot-te", "in-te")
            if any(name not in results for name in required):
                raise FileNotFoundError("Для сравнения сеток нужны --solve pilot-te и --solve in-te.")
            name = f"{REPORT}-mesh"
            with workspace.reports.publish(name) as output:
                mesh_check(output, *(reference_column(results[case]) for case in required))
            print(workspace.reports.path(name))
            return 0
        required = OUTPUT_CASES if args.report_output else PRODUCTION_CASES
        required_missing = [name for name in required if name in missing]
        if required_missing:
            raise FileNotFoundError("Запустите отдельно: " + ", ".join(f"--solve {name}" for name in required_missing))

        fields = {name: jobs[name].build_profiles(isolated=isolated, wide=wide, narrow=narrow)
                  for name in ("in-te", "in-tm")}
        left_te, left_tm = fields["in-te"], fields["in-tm"]
        p = mode_parities(left_te.modes["incoming"])
        launch = np.column_stack((left_te.weights, p * left_te.weights, left_tm.weights, p * left_tm.weights))
        columns = {name: reference_column(result) for name, result in results.items()}
        outgoing = [columns[name] for name in OUTPUT_CASES]
        if args.report_output:
            from linbo3.comsol_models.sbend.chain_report import write_output_report

            name = f"{REPORT}-output"
            with workspace.reports.publish(name) as output:
                write_output_report(output, measure_output(outgoing, left_te, launch))
            print(workspace.reports.path(name))
            return 0
        chain, reciprocity = assemble(columns["in-te"], columns["in-tm"], outgoing, left_te.incoming,
                                      left_te.outgoing, launch, left_te.modes["outgoing"], left_te.modes["incoming"])

        from linbo3.comsol_models.sbend.chain_report import write_chain_report

        with workspace.reports.publish(REPORT) as output:
            write_chain_report(output, chain, left_te, results, columns, reciprocity)
        print(workspace.reports.path(REPORT))
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        print(error, file=sys.stderr)
        return 1
