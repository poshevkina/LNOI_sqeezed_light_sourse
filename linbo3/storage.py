"""Workspace storage for analysis artifacts and transactional report publication."""

from contextlib import ExitStack, contextmanager
from pathlib import Path
import re
from shutil import rmtree

from .artifacts import file_hash, file_lock, read_json, relative_path, utc_now, write_manifest
from .maintenance import maintenance_guard


def analysis_root(run_dir, *, profile="main"):
    if not isinstance(profile, str) or not profile or any(
        not (character.isalnum() or character in "_-") for character in profile
    ):
        raise ValueError("Недопустимое имя профиля анализа")
    return Path(run_dir) / "analysis" / profile


def remove_owned(path, owner):
    path, owner = Path(path), Path(owner).resolve()
    target = path.resolve()
    if target == owner or not target.is_relative_to(owner) or path.is_symlink():
        raise ValueError(f'Небезопасный путь очистки: {path}')
    if path.is_dir():
        rmtree(path)
    elif path.exists():
        path.unlink()


class AnalysisCache:
    def __init__(self, profile="main"):
        self.profile = profile

    def directory(self, run_dir):
        return analysis_root(run_dir, profile=self.profile)

    def resolve(self, output, recipe, files, *, build, restore, force=False, allow_compute=True):
        output = Path(output)
        marker = output / "analysis-cache.json"
        def ready():
            if not force:
                try:
                    stored = read_json(marker)
                    return stored["recipe"] == recipe and stored["files"] == {
                        name: file_hash(output / name) for name in files
                    }
                except (KeyError, OSError, ValueError):
                    return False
            return False

        if not allow_compute:
            if not ready():
                raise FileNotFoundError(f"Нет проверенной классификации и отслеженных ветвей: {output}")
            return restore(), True
        with file_lock(output / ".analysis.lock"):
            if ready():
                return restore(), True
            result = build()
            write_manifest(marker, dict(recipe=recipe, files={name: file_hash(output / name) for name in files}),
                           kind="source-analysis", related=tuple(output / name for name in files))
            return result, False


class ReportStore:
    def __init__(self, results_root):
        self.results_root = Path(results_root)

    def path(self, name):
        if not isinstance(name, str) or re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name) is None:
            raise ValueError("Имя исследования задаётся латиницей, цифрами и дефисом")
        return self.results_root / "studies" / name

    def publish(self, name):
        return self.publish_path(self.path(name))

    @staticmethod
    @contextmanager
    def publish_path(output):
        """Build beside the report so relative case links survive publication."""
        output = Path(output)
        if re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", output.name) is None:
            raise ValueError("Имя исследования задаётся латиницей, цифрами и дефисом")
        output = output.parent.resolve() / output.name
        output.parent.mkdir(parents=True, exist_ok=True)
        work = output.with_name(f".work-{output.name}")
        backup = output.with_name(f".previous-{output.name}")
        lock = output.with_name(f".lock-{output.name}")
        with ExitStack() as stack:
            try:
                stack.enter_context(file_lock(lock, wait=False))
            except BlockingIOError as error:
                raise RuntimeError(f"Исследование уже запущено: {output.name}") from error
            stack.enter_context(maintenance_guard(output.parent.parent))
            for path in (output, work, backup):
                if path.resolve() != path or path.is_symlink() or getattr(path, "is_junction", lambda: False)():
                    raise ValueError(f"Ожидается обычная папка отчёта: {path}")
            if backup.exists():
                if output.exists():
                    rmtree(backup)
                else:
                    backup.rename(output)
            if work.exists():
                rmtree(work)
            work.mkdir()
            try:
                yield work
                try:
                    if output.exists():
                        output.rename(backup)
                    work.rename(output)
                except BaseException:
                    if backup.exists() and not output.exists():
                        backup.rename(output)
                    raise
                if backup.exists():
                    rmtree(backup)
            finally:
                if work.exists():
                    rmtree(work)

    @staticmethod
    def metadata(run_dir, output, **settings):
        manifest = read_json(Path(run_dir) / "config.json")
        return {
            **settings,
            "comsol_run": manifest.get("run_id", Path(run_dir).name),
            "comsol_path": relative_path(output, run_dir),
            "model_sha256": manifest.get("model_sha256"),
            "pump_wavelength_um": manifest.get("pump_wavelength_um", .775),
            "length_m": manifest.get("length_m", .12),
            "started_at": utc_now(),
        }
