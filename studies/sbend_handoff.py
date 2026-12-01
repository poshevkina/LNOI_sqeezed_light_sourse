"""Verify and install an R150 field package without running COMSOL."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile


ROOT = Path(__file__).resolve().parents[1]
SOURCE = "linbo3/comsol_models/sbend/lnoi_sbend_coupler.mph"
TEMPLATE = "linbo3/comsol_models/coupled/coupled_waveguides_2d_clean.mph"


def allowed(name):
    parts = PurePosixPath(name).parts
    if str(PurePosixPath(name)) != name or any(part in (".", "..") or ":" in part for part in parts) or "\\" in name:
        return False
    if name in (SOURCE, TEMPLATE):
        return True
    if len(parts) == 3 and parts[0] == "field_maps":
        return parts[1].startswith("sbend-section-") and parts[2] in ("modes.npz", "settings.json")
    if parts[:3] != ("results", "comsol", "sbend"):
        return False
    if len(parts) == 5 and parts[3].startswith("r150-"):
        return parts[4] in ("sections.npz", "settings.json")
    return (len(parts) == 6 and parts[3:5] == ("exports", "recovery")
            and parts[5].startswith("r150-") and PurePosixPath(name).suffix in (".mph", ".json"))


def sha256(stream):
    return hashlib.file_digest(stream, "sha256").hexdigest()


def install_package(package, root, *, install=False):
    root = root.resolve()
    with ZipFile(package) as archive:
        entries = json.loads(archive.read("manifest.json"))["files"]
        paths = {entry["path"] for entry in entries}
        if (len(paths) != len(entries) or len(archive.namelist()) != len(paths) + 1
                or set(archive.namelist()) != paths | {"manifest.json"} or SOURCE not in paths or TEMPLATE not in paths):
            raise ValueError("Состав архива расходится с манифестом")
        pending = []
        for entry in entries:
            name, expected = entry["path"], entry["sha256"]
            if not allowed(name) or archive.getinfo(name).file_size != entry["bytes"]:
                raise ValueError(f"Недопустимый путь или размер в архиве: {name}")
            target = root / name
            if target.resolve() != target:
                raise ValueError(f"Путь проходит через ссылку или перенаправление: {target}")
            with archive.open(name) as stream:
                if sha256(stream) != expected:
                    raise ValueError(f"Не совпадает SHA-256 в архиве: {name}")
            if target.exists():
                with target.open("rb") as stream:
                    if sha256(stream) != expected:
                        raise ValueError(f"В проекте уже есть другая версия файла: {target}")
            else:
                pending.append((name, target))
        if install:
            for name, target in pending:
                target.parent.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(dir=target.parent, delete=False) as output:
                    temporary = Path(output.name)
                    try:
                        with archive.open(name) as stream:
                            shutil.copyfileobj(stream, output, length=1024 * 1024)
                        output.close()
                        if os.name == "nt":
                            # Windows rename fails if the destination already exists.
                            temporary.rename(target)
                        else:
                            os.link(temporary, target)
                    finally:
                        output.close()
                        temporary.unlink(missing_ok=True)
    return len(entries), len(pending)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--install", action="store_true", help="установить недостающие файлы после проверки")
    args = parser.parse_args(argv)
    try:
        total, pending = install_package(args.archive, ROOT, install=args.install)
    except (OSError, ValueError, KeyError, BadZipFile) as error:
        parser.exit(1, f"{error}\n")
    print(f"SHA-256 проверен у {total} файлов. " + (
        f"Установлено {pending} файлов." if args.install else f"Для установки доступно {pending} файлов."
    ))


if __name__ == "__main__":
    main()
