"""Shared cache and lazy results for COMSOL modal exports."""

from contextlib import ExitStack
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import traceback

import numpy as np
import pandas as pd

from ..artifacts import file_hash, file_lock, read_json, relative_path, save_arrays, utc_now, write_csv, write_manifest
from ..modes import ModalSolutions
from ..saved_modes import load_modal_npz


@dataclass(frozen=True)
class ModalTask:
    group: str
    name: str
    label: str
    columns: dict
    directory: Path
    settings: dict
    model_name: str
    calculate: Callable[..., ModalSolutions]
    status_key: str | None = None

    @property
    def fields(self):
        return self.directory / "field.npz"


@dataclass(frozen=True)
class ModalRun:
    run_dir: Path
    tasks: tuple[ModalTask, ...]

    def load_modes(self):
        frames = []
        for task in self.tasks:
            path = self.run_dir / task.group / f"{task.name}_raw.csv"
            frames.append(pd.read_csv(path, float_precision="round_trip").assign(**task.columns))
        return pd.concat(frames, ignore_index=True)

    def load_fields(self, case: str, band: str = "MODES"):
        reference = self.run_dir / case / f"{band}_field.json"
        stored = read_json(reference)
        return load_modal_npz(reference.parent / stored["npz"], expected_sha256=stored["field_sha256"])


def _valid_checksum(task):
    try:
        stored = read_json(task.directory / "settings.json")
        if all(stored.get(key) == value for key, value in task.settings.items()):
            checksum = stored["field_sha256"]
            if checksum == file_hash(task.fields):
                return checksum
    except (OSError, ValueError, KeyError):
        pass
    return None


def _export_exists(task, directory, checksum):
    try:
        reference = read_json(directory / f"{task.name}_field.json")
        return (reference["field_sha256"] == checksum
                and (directory / reference["npz"]).resolve() == task.fields.resolve()
                and (directory / f"{task.name}_raw.csv").is_file())
    except (OSError, ValueError, KeyError):
        return False


def _validate_raw(raw, wavelengths):
    count = len(raw.wavelength_um)
    if not np.array_equal(np.unique(raw.wavelength_um), wavelengths):
        raise ValueError("В выгрузке отсутствуют или изменились точки сетки")
    if (raw.neff.shape != (count,) or raw.outer_solnum.shape != (count,)
            or raw.solnum.shape != (count,) or raw.field.ndim != 3
            or raw.field.shape[:2] != (count, 3)
            or raw.coordinates.shape != (2, raw.field.shape[2])):
        raise ValueError("Поля, координаты и массивы идентификаторов не согласованы")
    if len(np.unique(np.column_stack((raw.outer_solnum, raw.solnum)), axis=0)) != count:
        raise ValueError("Идентификаторы решений повторяются")


def _save_raw_csv(path, raw):
    table = pd.DataFrame(dict(
        wavelength_um=raw.wavelength_um, outer_solnum=raw.outer_solnum, solnum=raw.solnum,
        neff_real=raw.neff.real, neff_imag=raw.neff.imag,
    ))
    write_csv(path, table, encoding="utf-8-sig", na_rep="NaN")


class ComsolRunStore:
    @staticmethod
    def read_status(run_dir):
        try:
            return read_json(run_dir / "status.json")
        except FileNotFoundError:
            return {}

    @staticmethod
    def save_config(run_dir, manifest):
        write_manifest(run_dir / "config.json", manifest)

    @staticmethod
    def save_status(run_dir, status):
        write_manifest(run_dir / "status.json", status)

    def execute(self, run_dir, manifest, tasks, collect, *, summary_key):
        """Publish case status only after the adapter has saved its artifacts."""
        with ExitStack() as stack:
            try:
                stack.enter_context(file_lock(run_dir / ".run.lock", wait=False))
            except BlockingIOError as error:
                raise RuntimeError(f"COMSOL-прогон {run_dir.name} уже запущен") from error

            print(f"RESULT_DIR={run_dir}", flush=True)
            self.save_config(run_dir, manifest)
            previous = self.read_status(run_dir)
            pairs = {}
            for task in tasks:
                group = task.status_key or task.group
                state = previous.get("pairs", {}).get(group, {}).get(task.name, {"state": "pending"})
                pairs.setdefault(group, {})[task.name] = state
            status = {"state": "running", summary_key: dict(previous.get(summary_key, {})), "pairs": pairs}
            self.save_status(run_dir, status)
            failures = []
            completed = 0
            try:
                for task in tasks:
                    label = f"[{completed}/{len(tasks)} готово] {task.label}"
                    group = task.status_key or task.group
                    state = pairs[group]
                    state[task.name] = {"state": "running"}
                    self.save_status(run_dir, status)
                    directory = run_dir / task.group
                    directory.mkdir(exist_ok=True)
                    diagnostic = directory / f"{task.name}_error.json"
                    try:
                        collect(task, directory, label)
                    except Exception as error:
                        failures.append(f"{task.label}: {error}")
                        state[task.name] = {"state": "failed", "error": str(error)}
                        write_manifest(diagnostic, {"error": str(error), "traceback": traceback.format_exc()})
                        print(f"{label} | ошибка: {error}", flush=True)
                    else:
                        diagnostic.unlink(missing_ok=True)
                        state[task.name] = {"state": "complete"}
                        completed += 1
                        print(f"[{completed}/{len(tasks)} готово] {task.label} | сохранено", flush=True)
                    states = {pair["state"] for pair in state.values()}
                    if states <= {"complete", "failed"}:
                        status[summary_key][group] = "failed" if "failed" in states else "ready"
                    self.save_status(run_dir, status)
                if failures:
                    raise RuntimeError("Незавершённые пары COMSOL: " + " | ".join(failures))
            except BaseException as error:
                status.update(state="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                              error=str(error))
                self.save_status(run_dir, status)
                raise
            status.update(state="complete", completed_at=utc_now())
            self.save_status(run_dir, status)
        print(f"Готово | {run_dir}", flush=True)


class FieldCache:
    def __init__(self, root):
        self.root = Path(root)

    def section(self, model_path, gap, cross_width, isolated, count, shift):
        from .sbend.sections import Section

        current = Section(self.root, gap, cross_width, isolated, count, shift, model_path=model_path)
        for historical in current.historical_variants():
            if historical.manifest.is_file():
                if self.checksum(current) is not None:
                    break
                if self.checksum(historical) is not None:
                    return historical
        return current

    @staticmethod
    def checksum(section):
        try:
            metadata = read_json(section.manifest)
            checksum = file_hash(section.path)
            return checksum if metadata == dict(section.settings, sha256=checksum) else None
        except (KeyError, OSError, TypeError, ValueError):
            return None

    def load_section(self, section, *, allow_compute=False, cores=4):
        checksum = self.checksum(section)
        if checksum is not None:
            return section.read_fields(checksum)
        if not allow_compute:
            settings = section.settings
            kind = "изолированное плечо" if settings["isolated"] else "пара волноводов"
            raise FileNotFoundError(f"Нет проверенных E/H: {kind}, g={settings['gap_um']:g} мкм ({section.path})")
        with file_lock(section.folder / ".case.lock"):
            checksum = self.checksum(section)
            if checksum is None:
                save_arrays(section.path, section.calculate(cores))
                checksum = file_hash(section.path)
                result = section.read_fields(checksum)
                write_manifest(section.manifest, dict(section.settings, sha256=checksum),
                               kind="comsol-cross-section", related=(section.path,))
                return result
            return section.read_fields(checksum)

    def run_modal(self, run_dir, manifest, tasks, *, source, fingerprint, run_store, solve=False,
                  dry_run=False, status_summary="groups", allow_partial=False):
        result = ModalRun(run_dir, tuple(tasks))
        if dry_run or not solve:
            checksums = [_valid_checksum(task) for task in result.tasks]
            if dry_run:
                print(f"MODEL={(run_dir / manifest['model']).resolve()} | RUN={run_dir}")
                for task, checksum in zip(result.tasks, checksums, strict=True):
                    print(f"{task.label} | {'кэш' if checksum else 'нет проверенной карты'}")
                return result
            missing = [task.label for task, checksum in zip(result.tasks, checksums, strict=True) if not checksum]
            if missing and allow_partial:
                return result
            if missing:
                raise RuntimeError("Нет готовых карт для " + ", ".join(missing) + ". Для досчёта добавь --solve.")
            if (run_store.read_status(run_dir).get("state") == "complete"
                    and all(_export_exists(task, run_dir / task.group, checksum)
                            for task, checksum in zip(result.tasks, checksums, strict=True))):
                return result

        def collect(task, directory, label):
            with file_lock(task.directory / ".field.lock"):
                checksum = _valid_checksum(task)
                if checksum:
                    print(f"{label} | готовое решение из кэша", flush=True)
                    if _export_exists(task, directory, checksum):
                        return
                    raw = load_modal_npz(task.fields, expected_sha256=checksum)
                    _validate_raw(raw, task.settings["wavelengths_um"])
                else:
                    if not solve:
                        raise RuntimeError("Кэш стал недоступен. Для досчёта добавь --solve.")
                    if task.fields.is_file():
                        print(f"{label} | неполный или повреждённый кэш", flush=True)
                    raw = task.calculate(log=task.directory / "comsol.log", label=label)
                    _validate_raw(raw, task.settings["wavelengths_um"])
                    if fingerprint() != source:
                        raise RuntimeError("Модель или таблицы материалов изменились во время расчёта COMSOL")
                    save_arrays(task.fields, raw.arrays())
                    checksum = file_hash(task.fields)
                    write_manifest(task.directory / "settings.json", {
                        **task.settings, "field_id": task.directory.name,
                        "model_name": task.model_name, "field_sha256": checksum,
                    }, kind="comsol-fields", related=(task.fields,))
                _save_raw_csv(directory / f"{task.name}_raw.csv", raw)
                write_manifest(directory / f"{task.name}_field.json", {
                    **task.settings, "field_id": task.directory.name, "model_name": task.model_name,
                    "field_sha256": checksum, "npz": relative_path(directory, task.fields),
                }, kind="comsol-field-reference", related=(task.fields,))

        run_store.execute(run_dir, manifest, result.tasks, collect, summary_key=status_summary)
        return result
