"""Persist a solved EWFD model before sampling its fields."""

from ...artifacts import digest_json, file_hash, read_json, write_json


def checkpoint_path(recovery, sections):
    return checkpoint_for_hashes(recovery, [section.sha256 for section in sections])


def checkpoint_for_hashes(recovery, checksums):
    inputs = digest_json(list(checksums))[:16]
    return recovery.with_name(f"{recovery.stem}-{inputs}.mph")


def save_checkpoint(path, model, solve_s):
    print(f"Сохраняю решённую модель: {path}", flush=True)
    # COMSOL can keep the saved MPH locked until the model is closed on Windows.
    # Publish the checksum manifest only after the save to the final name returns.
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    write_json(path.with_suffix(".json"), dict(sha256=file_hash(path), solve_s=solve_s))
    print(f"Решённая модель сохранена: {path}", flush=True)


def checkpoint_time(path):
    if path is None or not path.is_file() or not path.with_suffix(".json").is_file():
        return None
    stored = read_json(path.with_suffix(".json"))
    if file_hash(path) != stored["sha256"]:
        raise ValueError(f"Изменилась SHA-256 контрольной модели: {path}")
    return float(stored["solve_s"])
