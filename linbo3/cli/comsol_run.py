"""Plan, launch and inspect a detached queue of S-bend COMSOL jobs."""

import argparse
from collections import deque
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from time import sleep, time
from uuid import uuid4

from linbo3.artifacts import digest_json, file_hash, file_lock, read_json, write_json
from linbo3.cli.sbend_chain import CASES, PRODUCTION_CASES, adapter
from linbo3.comsol_eta import append_progress, estimate, read_queue_timings
from linbo3.comsol_models.sbend.checkpoint import checkpoint_for_hashes, checkpoint_time
from linbo3.comsol_models.sbend.model import SBendCoupler3D
from linbo3.comsol_models.sbend.sections import MODEL_PATH, ROOT, SOURCE
from linbo3.comsol_models.sbend.workflow import Case, cases
from linbo3.comsol_session import PROGRESS_PREFIX
from linbo3.workspace import Workspace


@dataclass(frozen=True)
class Job:
    name: str
    command: list
    status: str
    fields: str | None = None
    checkpoint: str | None = None
    timing_key: str | None = None
    raw_log: str | None = None
    parameters: dict | None = None


def _timing_key(recipe, cores):
    parameters = {key: value for key, value in recipe["parameters"].items()
                  if key not in {"name", "family", "side", "mode_id", "input_pair_ids", "launch_parity"}}
    return digest_json([platform.node().casefold(), cores, recipe["source_sha256"], parameters])


def _job(workspace, parameters, config, cores, source_hash, command, name):
    if not MODEL_PATH.is_file():
        return Job(name, command, "missing-template", parameters=parameters)
    task = Case(workspace, SOURCE, source_hash, config, parameters, cores=cores)
    hashes = task.section_checksums()
    location = task.location
    recovery = location.export_path.parent / "recovery" / location.export_path.name
    checkpoint = checkpoint_for_hashes(recovery, hashes) if all(hashes) else None
    status = "missing-2d"
    if all(hashes):
        if workspace.comsol_results.load_sbend(location, hashes) is not None:
            status = "cached"
        else:
            try:
                status = "recoverable" if checkpoint_time(checkpoint) is not None else "pending"
            except ValueError:
                status = "invalid-checkpoint"
    return Job(name, command, status, str(location.output_path), str(checkpoint) if checkpoint else None,
               _timing_key(location.recipe, cores), str(location.folder / "comsol.log"), parameters)


def _base_command(study, workspace, config_path):
    module = "sbend_chain" if study == "sbend-chain" else "sbend_coupler"
    return [sys.executable, "-X", "utf8", "-u", "-m", f"studies.{module}", "--config", str(config_path),
            "--results-root", str(workspace.results_root), "--field-root", str(workspace.field_root)]


def _plan(workspace, config, config_path, action):
    study = config.get("study", "sbend")
    if study not in ("sbend", "sbend-chain"):
        raise ValueError("study должен быть sbend или sbend-chain")
    cores = config.get("cores", 4)
    if type(cores) is not int or cores < 1:
        raise ValueError("cores должен быть положительным целым")
    name = config.get("report", "sbend-chain-r150" if study == "sbend-chain" else "sbend")
    workspace.reports.path(name)
    base = _base_command(study, workspace, config_path)
    source_hash = file_hash(SOURCE)
    if study == "sbend-chain":
        queue = config.get("queue", list(PRODUCTION_CASES))
        if (not isinstance(queue, list) or not queue or any(case not in CASES or case == "pilot-te" for case in queue)
                or len(set(queue)) != len(queue)):
            raise ValueError("queue должна содержать разные расчётные случаи R150 без pilot-te")
        for case in PRODUCTION_CASES:
            adapter(workspace, case, cores, config).settings()
        config_2d = dict(mode_count=12, neff_shift=2.15)
        planned = [_job(workspace, adapter(workspace, case, cores, config).settings(), config_2d,
                        cores, source_hash, [*base, "--worker", case], case) for case in queue]
        two_d = [Job("2D-сечения", [*base, "--solve-2d"], "pending" if MODEL_PATH.is_file() else "missing-template")]
        return (planned if action == "solve" else two_d), study
    parameters = list(cases(config))
    if len({digest_json(item) for item in parameters}) != len(parameters):
        raise ValueError("Конфиг содержит одинаковые задачи")
    for item in parameters:
        SBendCoupler3D.from_case(SOURCE, item, cores=cores).settings()
    if action == "solve-2d":
        return [Job("2D-сечения", [*base, "--solve-2d"], "pending" if MODEL_PATH.is_file() else "missing-template")], study
    return [_job(workspace, params, config, cores, source_hash,
                 [*base, "--solve", "--no-report", "--job-index", str(index)],
                 f"{params['name']} {params['family']} {params['side']}")
            for index, params in enumerate(parameters)], study


def _legacy_history(workspace, study, config):
    if study != "sbend-chain" or config.get("cores", 4) != 4:
        return []
    historical = dict(geometry=dict(name="r150", g_in=4., g_out=.9, R1=150., R2=150.,
                                    L_in=3., L_out=3., ln_hmax_um=.29, bulk_hmax_um=.70,
                                    direct_solver="pardiso"))
    result = []
    source_hash = file_hash(SOURCE)
    for filename, initial in (("sbend-chain-r150-pardiso-output-first.log", None),
                              ("sbend-chain-r150-mirror-te.log", "mirror-te")):
        path = workspace.results_root / filename
        if not path.is_file() or not MODEL_PATH.is_file():
            continue
        with path.open(encoding="utf-8-sig", errors="replace") as stream:
            for case, timing in read_queue_timings(stream, initial):
                if case not in (*PRODUCTION_CASES, "mirror-te"):
                    continue
                params = adapter(workspace, case, 4, historical).settings()
                job = _job(workspace, params, dict(mode_count=12, neff_shift=2.15), 4, source_hash, [], case)
                if job.status != "cached" or not Path(job.raw_log).is_file():
                    continue
                with Path(job.raw_log).open(encoding="utf-8", errors="replace") as raw:
                    header = "".join(next(raw, "") for _ in range(20))
                if f"on {platform.node()}.".casefold() in header.casefold():
                    result.append(dict(key=job.timing_key, **timing))
    return result


def _history(directory):
    result = []
    for path in sorted(directory.glob("*/status.json"), reverse=True)[:30]:
        try:
            state = read_json(path)
        except (OSError, ValueError):
            continue
        for task in state["tasks"]:
            if task.get("duration") is not None and task.get("points") and task.get("timing_key"):
                result.append(dict(key=task["timing_key"], points=task["points"], duration=task["duration"]))
    return result


def _ranges(tasks, history):
    remaining = []
    for task in tasks:
        if task["status"] in ("solved", "cached", "failed", "recoverable"):
            continue
        if task["status"] == "running" and task.get("stage") in ("save", "export"):
            continue
        if task.get("stage") == "solve":
            eta = task.get("eta")
            if not eta or eta.get("scope") != "solve":
                return None
            remaining.append((eta["low_s"], eta["high_s"]))
        else:
            times = [entry["duration"] for entry in history if entry["key"] == task["timing_key"]]
            if not times:
                return None
            remaining.append((round(min(times)), round(max(times))))
    return [sum(x) for x in zip(*remaining)] if remaining else None


def _worker_command(command, task, publish, history):
    env = dict(os.environ, LNOI_PROGRESS_EVENTS="1")
    last_notice = None
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          encoding="utf-8", errors="replace", env=env) as process:
        for line in process.stdout:
            if line.startswith(PROGRESS_PREFIX):
                event = json.loads(line[len(PROGRESS_PREFIX):])
                kind = event["event"]
                if kind == "solve-started":
                    task.update(stage="solve", solve_at=time(), raw_log=event["log"], points=[], eta=None,
                                phase=None, percent=None, duration=None)
                    task.setdefault("raw_logs", []).append(event["log"])
                elif kind == "progress":
                    append_progress(task["points"], event["elapsed"], event["percent"], event["phase"])
                    task["phase"] = event["phase"]
                    task["percent"] = event["percent"]
                elif kind == "solve-finished":
                    task.update(stage="save", duration=event["elapsed"], eta=None)
                elif kind == "checkpoint-ready":
                    task.update(stage="save", checkpoint=event["path"])
                elif kind == "export-started":
                    task.update(stage="export", eta=None)
            else:
                print(line, end="", flush=True)
            if task.get("stage") == "solve":
                parameters = task.get("parameters") or {}
                solver = parameters.get("direct_solver", "gmres") if parameters else None
                task["eta"] = estimate(task["points"], time() - task["solve_at"], history, solver=solver)
                timing = task["eta"]
                if timing:
                    notice = (task["phase"], task["percent"], bool(timing.get("stale")))
                    if notice != last_notice:
                        print(f"{task['name']} | {task['phase']} {task['percent']}% | {_format_eta(timing)}",
                              flush=True)
                        last_notice = notice
            publish()
        return process.wait()


def _take_queue_lock(directory):
    return file_lock(directory / "queue.lock", wait=False)


def _run(queue_path, workspace):
    settings = read_json(queue_path / "request.json")
    path = queue_path / "status.json"
    state = read_json(path)
    history = []

    def publish():
        state["remaining_solve_range_s"] = _ranges(state["tasks"], history)
        # A concurrent status reader may briefly hold the file on Windows.
        for attempt in range(5):
            try:
                write_json(path, state)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                sleep(.04)
    with _take_queue_lock(queue_path.parent):
        state.update(status="running", pid=os.getpid(), started=time())
        publish()
        try:
            config_path = queue_path / "config.json"
            config = read_json(config_path)
            jobs, study = _plan(workspace, config, config_path, settings["action"])
            history = _history(queue_path.parent) + _legacy_history(workspace, study, config)
            state["tasks"] = [dict(job.__dict__, points=[], eta=None) for job in jobs]
            failures = []
            if any(job.status in ("missing-template", "missing-2d") for job in jobs):
                raise ValueError("Не хватает 2D-кэша или шаблона. Сначала выполните plan и start --action solve-2d.")
            for index, task in enumerate(state["tasks"], 1):
                if task["status"] == "cached":
                    print(f"{task['name']} | поля уже в кэше", flush=True)
                    continue
                if task["status"] == "invalid-checkpoint":
                    print(f"{task['name']}: контрольный MPH не прошёл SHA-256. Файл сохранён.", flush=True)
                    task.update(status="failed", exit_code=1)
                    failures.append(task["name"])
                    publish()
                    continue
                task.update(status="running", stage="loading", started=time())
                state["current"] = task["name"]
                publish()
                print(f"=== {task['name']} ===", flush=True)
                try:
                    comparable = [item for item in history if item["key"] == task["timing_key"]]
                    code = _worker_command(task["command"], task, publish, comparable)
                except OSError as error:
                    code = 1
                    print(error, flush=True)
                for log_index, raw in enumerate(dict.fromkeys(task.get("raw_logs", [])), 1):
                    if Path(raw).is_file():
                        archive = queue_path / f"task-{index:02}-{log_index:02}-comsol.log"
                        try:
                            shutil.copyfile(raw, archive)
                            task["raw_log"] = str(archive)
                        except OSError as error:
                            print(f"Журнал остался в исходном каталоге: {error}", flush=True)
                task.update(status="solved" if code == 0 else "failed", exit_code=code, ended=time(), eta=None)
                if code:
                    failures.append(task["name"])
                elif task.get("duration") is not None and task["timing_key"] and task.get("points"):
                    history.append(dict(key=task["timing_key"], points=task["points"], duration=task["duration"]))
                publish()
            state.update(status="failed" if failures else "complete", failures=failures, current=None)
            print("Очередь завершилась с ошибками." if failures else "Очередь завершена.", flush=True)
        except Exception as error:
            state.update(status="failed", error=str(error))
            print(error, file=sys.stderr, flush=True)
        finally:
            state["ended"] = time()
            publish()
    return int(state["status"] != "complete")


def _latest(directory, run_id):
    if run_id is not None and not re.fullmatch(r"[a-z0-9-]+", run_id):
        raise ValueError("Недопустимый ID запуска")
    matches = sorted(directory.glob("*/status.json"), reverse=True) if run_id is None else [
        directory / run_id / "status.json"]
    if not matches or not matches[0].is_file():
        raise ValueError("Запуски не найдены")
    return matches[0].parent


def _read_status(path):
    state = read_json(path / "status.json")
    if state["status"] == "running":
        try:
            with _take_queue_lock(path.parent):
                state = read_json(path / "status.json")
                if state["status"] == "running":
                    state.update(status="interrupted", remaining_solve_range_s=None)
                    for task in state["tasks"]:
                        if task["status"] == "running":
                            task.update(status="interrupted", eta=None)
        except BlockingIOError:
            pass
    return state


def _show_status(path):
    state = _read_status(path)
    print(f"{path.name} | {state['status']} | {path / 'queue.log'}")
    if state.get("error"):
        print(state["error"])
    if state.get("remaining_solve_range_s"):
        low, high = state["remaining_solve_range_s"]
        print(f"Осталось на решение задач очереди: {_duration(low)}–{_duration(high)}")
    for task in state["tasks"]:
        print(f"{task['name']} | {task['status']}", end="")
        if task.get("started"):
            print(f" | прошло {_duration(round(task.get('ended', time()) - task['started']))}", end="")
        if task["status"] == "running":
            stage = task.get("stage")
            labels = dict(loading="загрузка", solve="решение", save="сохранение MPH", export="выгрузка полей")
            print(f" | {(task.get('phase') if stage == 'solve' else None) or labels.get(stage, stage)}", end="")
            if task.get("percent") is not None and task.get("stage") == "solve":
                print(f" {task['percent']}%", end="")
            timing = task.get("eta")
            if timing:
                print(f" | {_format_eta(timing)}", end="")
        print()
        for key in ("fields", "checkpoint", "raw_log"):
            if task.get(key) and Path(task[key]).exists():
                print(f"  {task[key]}")


def _duration(seconds):
    hours, seconds = divmod(max(0, seconds), 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


def _format_eta(timing):
    if timing.get("stale"):
        return "оценка устарела"
    target = "решение" if timing["scope"] == "solve" else f"отметка {timing['target']}%"
    return f"{target} через {_duration(timing['low_s'])}–{_duration(timing['high_s'])} ({timing['source']})"


def _start(directory, workspace, config, action):
    directory.mkdir(parents=True, exist_ok=True)
    with file_lock(directory / "start.lock", wait=False):
        # A second launcher cannot enter before the detached worker has
        # acquired the persistent queue lock and published running status.
        with _take_queue_lock(directory):
            run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f-") + uuid4().hex[:6]
            path = directory / run_id
            write_json(path / "config.json", config)
            write_json(path / "request.json", dict(action=action))
            write_json(path / "status.json", dict(status="starting", tasks=[]))
        command = [sys.executable, "-X", "utf8", "-u", "-m", "studies.comsol_run",
                   "--results-root", str(workspace.results_root), "--field-root", str(workspace.field_root),
                   "_worker", run_id]
        detach = (dict(creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP)
                  if os.name == "nt" else dict(start_new_session=True))
        with (path / "queue.log").open("wb") as stream:
            process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream,
                                       stderr=subprocess.STDOUT, **detach)
        while True:
            if read_json(path / "status.json")["status"] != "starting":
                break
            if process.poll() is not None:
                raise RuntimeError(f"Фоновый запуск не стартовал. Журнал: {path / 'queue.log'}")
            sleep(.1)
        print(f"{run_id} | {path / 'queue.log'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    parser.add_argument("--field-root", type=Path)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "start"):
        action = sub.add_parser(name)
        action.add_argument("--config", type=Path, required=True)
        action.add_argument("--action", choices=("solve", "solve-2d"), default="solve")
    sub.add_parser("status").add_argument("--run-id")
    log = sub.add_parser("log")
    log.add_argument("--run-id")
    log.add_argument("--follow", action="store_true")
    log.add_argument("--tail", type=int, default=40, help="сколько последних строк показать перед чтением новых")
    worker = sub.add_parser("_worker", help=argparse.SUPPRESS)
    worker.add_argument("run_id")
    args = parser.parse_args(argv)
    workspace = Workspace(ROOT, results_root=args.results_root, field_root=args.field_root)
    directory = workspace.results_root / ".comsol-runs"
    try:
        if args.command in ("plan", "start"):
            config = read_json(args.config)
            jobs, _ = _plan(workspace, config, args.config.resolve(), args.action)
            for job in jobs:
                print(f"{job.name} | {job.status}")
                if job.parameters:
                    print(json.dumps(job.parameters, ensure_ascii=False))
                if job.fields:
                    print(job.fields)
                if job.checkpoint and Path(job.checkpoint).is_file():
                    print(job.checkpoint)
            if any(job.status == "missing-template" for job in jobs):
                print(f"Нужен подготовленный 2D-шаблон: {MODEL_PATH}")
            elif any(job.status == "missing-2d" for job in jobs):
                print(f'Подготовка профилей: python -m studies.comsol_run start --config "{args.config}" --action solve-2d')
            if args.command == "start":
                if any(job.status.startswith("missing-") for job in jobs):
                    raise ValueError("Подготовьте 2D-шаблон или выполните start --action solve-2d.")
                _start(directory, workspace, config, args.action)
            return 0
        path = _latest(directory, args.run_id)
        if args.command == "_worker":
            with ((path / "queue.log").open("a", encoding="utf-8", buffering=1) as stream,
                  redirect_stdout(stream), redirect_stderr(stream)):
                return _run(path, workspace)
        if args.command == "status":
            _show_status(path)
        else:
            if args.tail < 0:
                raise ValueError("--tail должен быть неотрицательным")
            with (path / "queue.log").open(encoding="utf-8", errors="replace") as stream:
                for line in deque(stream, maxlen=args.tail):
                    print(line, end="", flush=True)
                while True:
                    for line in stream:
                        print(line, end="", flush=True)
                    if not args.follow or _read_status(path)["status"] in ("complete", "failed", "interrupted"):
                        break
                    sleep(1)
        return 0
    except BlockingIOError:
        print("В этом каталоге результатов уже работает очередь COMSOL.", file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        print(str(error), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
