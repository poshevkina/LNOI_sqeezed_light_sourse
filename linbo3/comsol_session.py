"""Shared MPh session management and COMSOL progress reporting."""

from contextlib import contextmanager
import json
from pathlib import Path
import re
import sys
import os
from threading import Event, Thread
from time import monotonic


PROGRESS_PREFIX = "LNOI_PROGRESS "
_PERCENT = re.compile(r"Current Progress:\s*(\d{1,3})\s*%\s*-\s*(.*)")


def progress_event(event, **details):
    if os.environ.get("LNOI_PROGRESS_EVENTS") == "1":
        print(PROGRESS_PREFIX + json.dumps(dict(event=event, **details), ensure_ascii=True), flush=True)


@contextmanager
def _progress(client, log: Path, label: str, interval: float = 10.0):
    finished = Event()
    start = monotonic()

    def watch():
        position = 0
        while True:
            done = finished.wait(interval)
            if not done:
                print(f"{label} | решатель работает {monotonic() - start:.0f} с", flush=True)
            try:
                with log.open("rb") as stream:
                    stream.seek(position)
                    chunk = stream.read()
                    end = chunk.rfind(b"\n") + 1
                    if done:
                        end = len(chunk)
                    position += end
                    lines = chunk[:end].decode("utf-8", errors="replace").splitlines()
                for line in reversed(lines):
                    match = _PERCENT.search(line)
                    if match and match[2].strip():
                        progress_event("progress", elapsed=monotonic() - start,
                                       percent=int(match[1]), phase=match[2].strip())
                        break
                progress = [line for line in lines if "Current Progress:" in line or "Parameter lbd =" in line]
                warnings = [line for line in lines if line.startswith(("Warning:", "Error:"))]
                for line in (*progress[-4:], *warnings[-4:]):
                    encoding = sys.stdout.encoding or "utf-8"
                    printable = line.encode(encoding, errors="backslashreplace").decode(encoding)
                    print(f"  COMSOL | {printable}", flush=True)
            except OSError:
                pass
            if done:
                break

    try:
        client.java.showProgress(str(log.resolve()))
    except Exception as error:
        print(f"{label} | недоступен журнал COMSOL: {error}", flush=True)
    thread = Thread(target=watch, daemon=True)
    thread.start()
    try:
        yield
    finally:
        finished.set()
        thread.join()
        try:
            client.java.showProgress(False)
        except Exception:
            pass


@contextmanager
def open_model(path, *, cores, label=""):
    import mph

    if sys.platform == "win32":
        mph.option("session", "stand-alone")
    if label:
        print(f"{label} | загрузка модели", flush=True)
    client = mph.start(cores=cores)
    # Optional per-session storage override; do not change global COMSOL preferences.
    scratch = os.environ.get("LNOI_COMSOL_SCRATCH")
    if scratch:
        root = Path(scratch).resolve()
        for key, subdir in (("tempfiles.tempfiles.tmpdir", "tmp"),
                            ("tempfiles.recovery.recoverydir", "recoveries")):
            directory = root / subdir
            directory.mkdir(parents=True, exist_ok=True)
            client.java.setPreference(key, str(directory))
    model = client.load(Path(path).resolve(strict=True))
    try:
        yield client, model
    finally:
        client.remove(model)


def solve_study(client, model, study, *, log, label):
    if log is None:
        model.solve(study)
    else:
        print(f"{label} | решение COMSOL", flush=True)
        progress_event("solve-started", label=label, log=str(log.resolve()))
        with _progress(client, log, label):
            model.solve(study)
