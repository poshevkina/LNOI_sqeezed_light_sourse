"""Sample complex fields from verified, already solved EWFD checkpoints."""

import numpy as np

from ...artifacts import file_hash, file_lock, read_json, save_arrays, write_json
from ...comsol_session import open_model
from .checkpoint import checkpoint_for_hashes, checkpoint_time
from .model import _geometry_unit
from .sections import complex_data, coordinates


JOIN_UM = 1.5
SAMPLING_VERSION = 1


def _sample(model):
    java = model.java
    component = java.component("comp1")
    geom_scale = _geometry_unit(component.geom("geom1"))
    total = java.param().evaluate("L_total") * 1e6
    x = np.linspace(-4.8, 4.8, 121)
    y = np.linspace(-2.4, 2.4, 41)
    sections = np.linspace(.1, total-.1, int(np.ceil((total-.2)/.14))+1)
    # Construct one half and its exact longitudinal reflection.
    left = np.unique(np.r_[sections[sections < total/2], JOIN_UM])
    z = np.r_[left, total/2, total-left[::-1]]
    xy = coordinates(x*1e-6, y*1e-6)
    interpolation = java.result().numerical().create("sbtopview", "Interp")
    interpolation.set("data", "sbsolution")
    interpolation.set("expr", [f"comp1.E{axis}" for axis in "xyz"] + [f"comp1.sbh{axis}" for axis in "xyz"])
    fields = np.empty((len(z), 6, len(y), len(x)), dtype=np.complex64)
    for first in range(0, len(z), 6):
        batch = z[first:first+6]
        points = np.vstack((np.tile(xy, len(batch)), np.repeat(batch*1e-6, xy.shape[1])))
        interpolation.setInterpolationCoordinates((points/geom_scale).tolist())
        values = complex_data(interpolation)[:, 0].reshape(6, len(batch), len(y), len(x))
        if not np.isfinite(values).all():
            raise ValueError("COMSOL вернул пропуски на сетке карты сверху")
        fields[first:first+len(batch)] = values.transpose(1, 0, 2, 3)
    return dict(x_um=x, y_um=y, z_um=z, fields=fields)


def load_top_fields(result, *, export=False, cores=4):
    root = result.path.parent.parent
    case = result.path.parent.name
    target = root / "top-view" / case / "fields.npz"
    manifest = target.with_suffix(".json")
    checkpoint = checkpoint_for_hashes(root / "exports" / "recovery" / f"{case}.mph", result.section_sha256)
    expected = dict(sampling_version=SAMPLING_VERSION, result_sha256=result.sha256)

    def cached():
        if not (manifest.is_file() and target.is_file()):
            return None
        meta = read_json(manifest)
        if any(meta.get(key) != value for key, value in expected.items()) or meta.get("sha256") != file_hash(target):
            return None
        with np.load(target, allow_pickle=False) as arrays:
            return {key: arrays[key] for key in ("x_um", "y_um", "z_um", "fields")}

    if (fields := cached()) is not None:
        return fields
    if not export:
        raise FileNotFoundError(f"Нет комплексной карты {case}. Сначала запустите --export-top-view.")
    with file_lock(target.with_suffix(".lock")):
        if (fields := cached()) is not None:
            return fields
        if checkpoint_time(checkpoint) is None:
            raise FileNotFoundError(f"Нет проверенной решённой MPH: {checkpoint}")
        print(f"Экспорт готового решения без solve: {case}", flush=True)
        with open_model(checkpoint, cores=cores) as (_, model):
            fields = _sample(model)
        save_arrays(target, fields)
        write_json(manifest, dict(expected, checkpoint_sha256=read_json(checkpoint.with_suffix(".json"))["sha256"],
                                  sha256=file_hash(target)))
        return fields
