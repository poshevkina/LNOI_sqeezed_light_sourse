"""Measure tetrahedra inside the LiNbO3 ridges of a prepared model."""

from itertools import combinations

import numpy as np
import pandas as pd

from ...artifacts import file_hash, file_lock, read_json, save_arrays, write_csv, write_manifest
from ...comsol_session import open_model
from .model import _geometry_unit, configure_geometry


def tetrahedron_metrics(corners):
    """Return the longest edge and tetrahedral mean-ratio quality."""
    edges = np.stack([np.sum((corners[:, i] - corners[:, j])**2, axis=1)
                      for i, j in combinations(range(4), 2)], axis=1)
    vectors = corners[:, 1:] - corners[:, :1]
    volume = abs(np.linalg.det(vectors)) / 6
    quality = 12 * (3 * volume)**(2 / 3) / edges.sum(axis=1)
    return np.sqrt(edges.max(axis=1)), quality


def _collect(source, case, cores):
    with open_model(source, cores=cores, label=f"Сетка | {case['name']}") as (_, model):
        configure_geometry(model, case)
        java = model.java
        component = java.component("comp1")
        geometry = component.geom("geom1")
        mesh = component.mesh("mesh1")
        mesh.run()
        vertices = np.array(mesh.getVertex(), dtype=float, copy=True).T
        bounds = np.asarray(geometry.getBoundingBox()).reshape(3, 2)
        extent = np.ptp(vertices, axis=0)
        geom_unit = _geometry_unit(geometry)
        ratio = extent / np.diff(bounds, axis=1)[:, 0]
        if np.allclose(ratio, 1):
            vertices *= geom_unit * 1e6
        elif np.allclose(ratio / geom_unit, 1):
            vertices *= 1e6
        else:
            raise ValueError("Координаты сетки и геометрии имеют разные границы")
        domains = np.asarray(mesh.getElemEntity("tet"), dtype=int)
        connectivity = np.asarray(mesh.getElem("tet"), dtype=int).T
        if connectivity.min() != 0 or connectivity.max() >= len(vertices):
            raise ValueError("Нумерация вершин тетраэдров отличается от ожидаемой")
        ln = component.selection("geom1_ln_dom").entities(3)
        physical = component.selection("physical").entities(3)
        region = np.isin(domains, np.intersect1d(ln, physical))
        corners = vertices[connectivity[region]]
        centers = corners.mean(axis=1)
        # The film and the ridges form a single solid. Their centroids
        # distinguish the ridge volume by height above the top of the film.
        film_top = java.param().evaluate("h_film") * 1e6
        ridge_top = java.param().evaluate("h_core") * 1e6
        if np.any(centers[:, 1] > ridge_top + 1e-6):
            raise ValueError("Отбор LiNbO₃ захватил элементы выше гребней")
        ridge = centers[:, 1] > film_top
        if not ridge.any():
            raise ValueError("В сетке не найдены тетраэдры гребней")
        longest, quality = tetrahedron_metrics(corners[ridge])
        if not np.isfinite(quality).all():
            raise ValueError("В гребнях обнаружены некорректные тетраэдры")
        return dict(
            ridge_xyz_um=centers[ridge], edge_um=longest, mean_ratio=quality,
            ln_hmax_um=java.param().evaluate("h_mesh_ln") * 1e6,
            tetrahedra=len(domains), tetrahedra_ln=int(region.sum()),
            comsol_min_quality=float(mesh.getMinQuality("tet")),
            comsol_mean_quality=float(mesh.getMeanQuality("tet")),
        )


def audit(source, folder, recipe, *, cores):
    with file_lock(folder / ".mesh-audit.lock"):
        if _item(folder, recipe) is not None:
            return
        out = folder / "mesh_audit.npz"
        save_arrays(out, _collect(source, recipe["parameters"], cores))
        write_manifest(folder / "mesh_audit.json", dict(version=2, recipe=recipe, data_sha256=file_hash(out)))


def _item(folder, recipe):
    out = folder / "mesh_audit.npz"
    try:
        meta = read_json(folder / "mesh_audit.json")
        if meta["version"] == 1:
            prepared = read_json(folder / "prepared.json")
            matches = prepared["recipe"] == recipe and prepared["sha256"] == meta["mph_sha256"]
        else:
            matches = meta["version"] == 2 and meta["recipe"] == recipe
        if not matches or meta["data_sha256"] != file_hash(out):
            return None
        with np.load(out, allow_pickle=False) as data:
            return {name: data[name] for name in data.files}
    except (KeyError, OSError, ValueError):
        return None


def _mesh_key(job):
    return tuple((k, v) for k, v in job.parameters.items()
                 if k not in ("family", "side", "mode_id", "input_pair_ids"))


def audit_cases(jobs, comparison, *, cores):
    unique = {_mesh_key(job): job for job in reversed(jobs)}
    for job in reversed(unique.values()):
        audit(job.source, job.folder, job.recipe, cores=cores)
    if not comparison.empty:
        coarse = jobs[0].folder.parent / comparison.iloc[0].coarse_case_id
        recipe = read_json(coarse / "settings.json")["recipe"]
        audit(jobs[0].source, coarse, recipe, cores=cores)


def write_mesh_report(output, jobs, comparison, *, finish=None):
    from matplotlib import pyplot as plt

    def save_figure(fig, path):
        try:
            fig.savefig(path, dpi=165)
        finally:
            plt.close(fig)

    render = save_figure if finish is None else finish
    meshes = {}
    for job in jobs:
        key = _mesh_key(job)
        if key not in meshes and (data := _item(job.folder, job.recipe)) is not None:
            meshes[key] = (job.parameters["name"], data)
    audits = list(meshes.values())
    if not comparison.empty and jobs:
        first = comparison.iloc[0]
        coarse = jobs[0].folder.parent / first.coarse_case_id
        recipe = read_json(coarse / "settings.json")["recipe"]
        if (data := _item(coarse, recipe)) is not None:
            audits.append((f"{first.geometry} · исходная", data))
    if not audits:
        return
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.25), layout="constrained")
    fig.suptitle("Реальные тетраэдры внутри гребней LiNbO₃")
    for label, item in audits:
        xyz, edges, quality = (item[key] for key in ("ridge_xyz_um", "edge_um", "mean_ratio"))
        hmax = float(item["ln_hmax_um"])
        label = f"{label} · {hmax:.2f} мкм"
        bins = np.linspace(0, 1, 31)
        axes[0].hist(quality, bins=bins, density=True, histtype="step", linewidth=1.5, label=label)
        axes[1].hist(edges, bins=np.linspace(0, max(.35, edges.max()), 35), density=True,
                     histtype="step", linewidth=1.5, label=label)
        boundaries = np.linspace(xyz[:, 2].min(), xyz[:, 2].max(), 34)
        index = np.clip(np.searchsorted(boundaries, xyz[:, 2], side="right") - 1, 0, len(boundaries) - 2)
        locations = (boundaries[1:] + boundaries[:-1]) / 2
        p95 = [np.quantile(edges[index == i], .95) if np.any(index == i) else np.nan
               for i in range(len(locations))]
        axes[2].plot(locations, p95, label=label)
        poorest = xyz[np.argmin(quality)]
        rows.append(dict(model=label, ln_hmax_um=hmax, all_tetrahedra=int(item["tetrahedra"]),
                         ln_physical_tetrahedra=int(item["tetrahedra_ln"]), ridge_tetrahedra=len(edges),
                         ridge_edge_median_um=float(np.median(edges)), ridge_edge_p95_um=float(np.quantile(edges, .95)),
                         ridge_quality_min=float(quality.min()), ridge_quality_p01=float(np.quantile(quality, .01)),
                         comsol_min_quality=float(item["comsol_min_quality"]),
                         min_quality_x_um=poorest[0], min_quality_y_um=poorest[1], min_quality_z_um=poorest[2]))
    for ax, title, xlabel, ylabel in zip(
        axes, ("Форма тетраэдров", "Наибольшее ребро элемента", "Размеры вдоль гребней"),
        ("Качество mean ratio", "Длина ребра, мкм", "z, мкм"), ("Плотность", "Плотность", "95-й процентиль, мкм"),
        strict=True,
    ):
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.grid(alpha=.22)
        ax.legend(fontsize=7)
    render(fig, output / "ridge_mesh_quality.png")
    if finish is None:
        write_csv(output / "ridge_mesh_quality.csv", pd.DataFrame(rows))

    rows = (len(audits) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(11, 3.15 * rows), squeeze=False, layout="constrained")
    fig.suptitle("Где находятся 2% тетраэдров с наименьшим качеством формы")
    for ax, (name, item) in zip(axes.flat, audits):
        xyz, quality = item["ridge_xyz_um"], item["mean_ratio"]
        local = quality <= np.quantile(quality, .02)
        ax.scatter(xyz[::15, 2], xyz[::15, 0], s=2, c="0.78", alpha=.5, linewidths=0)
        color = ax.scatter(xyz[local, 2], xyz[local, 0], c=quality[local], s=7,
                           cmap="viridis", vmin=0, vmax=1, linewidths=0)
        ax.set(title=f"{name} · hₘₐₓ = {float(item['ln_hmax_um']):.2f} мкм",
               ylabel="x, мкм", xlabel="z, мкм")
        ax.grid(alpha=.18)
    for ax in list(axes.flat)[len(audits):]:
        ax.set_visible(False)
    fig.colorbar(color, ax=axes, label="Качество mean ratio")
    render(fig, output / "ridge_mesh_hotspots.png")
