"""Field atlases and comparison figures for the S-bend radius study."""

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, SymLogNorm
import numpy as np
import pandas as pd

from ...artifacts import write_csv
from ...mode_classification import CrossSection
from ..coupled.analysis import ridge_polygons
from ..coupled.plots import draw_cross_section
from .sections import WIDTH_UM
from ...modal_projection import parity_power
from .radius_analysis import RadiusResult, local_mesh_comparison
from .spatial import poynting


TE, TM = "#0072b2", "#d55e00"
COLORS = ("#0072b2", "#009e73", "#cc79a7", "#d55e00", "#56b4e9")
WALLS = ("Левая", "Правая", "Нижняя", "Верхняя")
REGIONS = ("Вход", "Дуга 1", "Дуга 2", "Выход")


def _finish(fig, path):
    try:
        fig.savefig(path, dpi=165, facecolor="white")
    finally:
        plt.close(fig)


def _grid(axes):
    for ax in np.asarray(axes).flat:
        ax.grid(alpha=.22)


def _cuts(ax, result):
    for marker in result.landmarks:
        ax.axvline(marker, color="0.5", linewidth=.8, linestyle="--", alpha=.65)
    ax.axvline(result.outlet.z_um, color="0.35", linewidth=.9, linestyle=":")


def _abs_norm(data, floor=1e-5):
    peak = max(float(np.max(data)), np.finfo(float).tiny)
    return LogNorm(vmin=peak * floor, vmax=peak, clip=True)


def _signed_norm(data, floor=.015):
    peak = max(float(np.max(np.abs(data))), np.finfo(float).tiny)
    return SymLogNorm(linthresh=peak * floor, vmin=-peak, vmax=peak, base=10)


def _center_lines(ax, axis, centers):
    for side in (-1, 1):
        ax.plot(axis, side * centers, color="#56b4e9", linestyle="--", linewidth=.85)


def transport(result, folder, *, finish=_finish):
    data, z = result.data, result.z
    axial, near = data["window_power_w"], result.near_ridges()
    side = result.outward.sum(axis=0)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, layout="constrained")
    fig.suptitle(f"Куда уходит мощность · {result.name}")
    for values, label in ((axial, "Всё контрольное окно"), (near, "Окрестность гребней"),
                          (axial - near, "Вне окрестности гребней")):
        axes[0, 0].plot(z, values * 100, label=label)
    for values, label in ((axial - axial[result.reference], "Изменение продольного потока"),
                          (side, "Накопленный вынос через стенки"),
                          (result.closure, "Невязка баланса")):
        axes[0, 1].plot(z, values * 100, label=label)
    axes[0, 1].axvline(z[result.reference], color="0.2", lw=.9, label="Опорное сечение баланса")
    for row, label in zip(data["wall_w_per_um"], WALLS, strict=True):
        axes[1, 0].plot(z, row * 1000, label=label)
    axes[1, 1].plot(z, (axial - near) * 100, color=TE, label="В окне вне гребней")
    axes[1, 1].plot(z, side * 100, color=TM, label="Через стенки окна")
    for ax, ylabel, title in zip(
        axes.flat, ("% от 1 Вт", "п. п. от 1 Вт", "мВт/мкм", "% от 1 Вт"),
        ("Продольный перенос", "Баланс контрольного объёма", "Локальный вынос по стенкам",
         "Поток вне гребней и через границы"), strict=True
    ):
        _cuts(ax, result)
        ax.set(ylabel=ylabel, title=title)
        ax.grid(alpha=.22)
        ax.legend(fontsize=8)
    fig.supxlabel("Координата вдоль завода z, мкм")
    finish(fig, folder / "01_power_transport.png")


def longitudinal_maps(result, folder, *, finish=_finish):
    data, z = result.data, result.z
    x, y = (data[key] for key in ("map_x_um", "map_y_um"))
    e2, (sx, _, sz) = (data[key] for key in ("map_e2", "map_s_w_m2"))
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), sharex=True, layout="constrained")
    fig.suptitle(f"Продольные проекции поля и потока · {result.name}")
    for row, (axis, dim, coordinate, step) in enumerate(((x, 1, "x", y[1] - y[0]),
                                                         (y, 2, "y", x[1] - x[0]))):
        intensity = e2.sum(axis=dim, dtype=float).T * step * 1e-6
        flow = sz.sum(axis=dim, dtype=float).T * step * 1e-6
        heat = axes[row, 0].pcolormesh(z, axis, intensity, cmap="inferno", norm=_abs_norm(intensity),
                                      shading="auto", rasterized=True)
        signed = axes[row, 1].pcolormesh(z, axis, flow, cmap="RdBu_r", norm=_signed_norm(flow),
                                        shading="auto", rasterized=True)
        fig.colorbar(heat, ax=axes[row, 0], label="∫ |E|², В²/м")
        fig.colorbar(signed, ax=axes[row, 1], label="∫ Sᶻ, Вт/м")
        for ax in axes[row]:
            _cuts(ax, result)
            ax.set(ylabel=f"{coordinate}, мкм")
    for ax in axes[0]:
        _center_lines(ax, z, data["ridge_center_um"])
    sx_x, sz_x = (field.sum(axis=1, dtype=float).T for field in (sx, sz))
    strength = np.hypot(sx_x, sz_x)
    valid = strength > strength.max() * .035
    direction = [np.divide(field, strength, out=np.full_like(field, np.nan), where=valid)[::9, ::5]
                 for field in (sz_x, sx_x)]
    axes[0, 1].quiver(z[::5], x[::9], *direction, color="0.16", alpha=.75, scale=38,
                     width=.0018, angles="xy")
    axes[0, 0].set(title="Вид сверху · поле")
    axes[0, 1].set(title="Вид сверху · Sᶻ и направление переноса")
    axes[1, 0].set(title="Вид сбоку · поле")
    axes[1, 1].set(title="Вид сбоку · продольный поток")
    fig.supxlabel("Координата вдоль завода z, мкм")
    finish(fig, folder / "02_longitudinal_maps.png")


def atlas(result, folder, *, finish=_finish):
    data, z = result.data, result.z
    x, y = (data[key] for key in ("map_x_um", "map_y_um"))
    first, joint, end = result.landmarks
    positions = (z[0], first, (first + joint) / 2, joint, (joint + end) / 2, end, result.outlet.z_um)
    labels = ("У входа", "Начало дуги 1", "Середина дуги 1", "Стык", "Середина дуги 2",
              "Конец дуги 2", "Выходной анализ")
    for suffix, volume, caption, cmap, normalize in (
        ("03_transverse_intensity.png", data["map_e2"], "|E|², В²/м²", "inferno", _abs_norm),
        ("04_transverse_flux.png", data["map_s_w_m2"][2], "Sᶻ, Вт/м²", "RdBu_r", _signed_norm),
    ):
        fig, axes = plt.subplots(2, 4, figsize=(13, 6.4), sharex=True, sharey=True, layout="constrained")
        fig.suptitle(f"Поперечные сечения · {result.name} · {caption}")
        norm = normalize(volume)
        for ax, pos, label in zip(axes.flat, positions, labels):
            i = int(np.argmin(abs(z - pos)))
            heat = ax.pcolormesh(x, y, volume[i], cmap=cmap, norm=norm, shading="auto", rasterized=True)
            ax.scatter(np.array([-1, 1]) * data["ridge_center_um"][i], [.45, .45], facecolors="none",
                       edgecolors="#56b4e9", s=18, linewidths=.8)
            ax.set(title=f"{label} · {z[i]:.2f} мкм", xlim=(-4.2, 4.2), ylim=(-2, 2.1), aspect="equal")
        axes.flat[-1].set_visible(False)
        fig.colorbar(heat, ax=axes, label=caption)
        fig.supxlabel("x, мкм")
        fig.supylabel("y, мкм")
        finish(fig, folder / suffix)


def outlet_figures(result, folder, *, finish=_finish):
    data, outlet = result.data, result.outlet
    e, h = data["electric"][-1], data["magnetic"][-1]
    even, _ = outlet.reconstruct(direction="forward", parity="even")
    odd, _ = outlet.reconstruct(direction="forward", parity="odd")
    guided, guided_h = outlet.reconstruct()
    maps = [np.sum(abs(field)**2, axis=0) for field in (e, even, odd, guided, e - guided)]
    fig = plt.figure(figsize=(12, 5.9), layout="constrained")
    grid = fig.add_gridspec(3, 3, height_ratios=(1, 1, .075))
    axes = np.asarray([fig.add_subplot(grid[row, col]) for row in range(2) for col in range(3)])
    fig.suptitle(f"Разложение комплексного поля · {result.name} · z = {outlet.z_um:.2f} мкм")
    norm = _abs_norm(np.asarray(maps))
    labels = ("Поле EWFD", "Прямые симметричные", "Прямые антисимметричные",
              "Когерентная сумма мод", "Остаточное поле")
    outlines = ridge_polygons(CrossSection(.6, .3, 62.5), WIDTH_UM, result.case["g_out"])
    for ax, values, label in zip(axes, maps, labels):
        image = ax.pcolormesh(outlet.x_um, outlet.y_um, values, norm=norm, cmap="inferno", shading="auto")
        draw_cross_section(ax, outlines, .3, dark=True)
        ax.set(title=label)
    axis = "x" if result.case["family"] == "quasi-TE" else "y"
    component = e["xy".index(axis)]
    mask = abs(component) > .03 * abs(component).max()
    angular = axes[-1].pcolormesh(outlet.x_um, outlet.y_um, np.where(mask, np.angle(component), np.nan),
                                 cmap="twilight", vmin=-np.pi, vmax=np.pi, shading="auto")
    draw_cross_section(axes[-1], outlines, .3, dark=False)
    axes[-1].set(title=f"Фаза E{axis}")
    for i, ax in enumerate(axes):
        ax.set(xlim=(-3.5, 3.5), ylim=(-1.6, 1.6), aspect="equal")
        ax.tick_params(labelbottom=i >= 3, labelleft=i % 3 == 0)
        if i >= 3:
            ax.set_xlabel("x, мкм")
        if i % 3 == 0:
            ax.set_ylabel("y, мкм")
    fig.colorbar(image, cax=fig.add_subplot(grid[-1, :2]), orientation="horizontal", label="|E|², В²/м²")
    fig.colorbar(angular, cax=fig.add_subplot(grid[-1, 2]), orientation="horizontal", label="рад")
    finish(fig, folder / "05_output_decomposition.png")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.45), layout="constrained")
    fig.suptitle(f"Комплексные коэффициенты на выходе · {result.name}")
    amps = outlet.amplitudes
    names = [f"{mode['family'].split('-')[1]}{'+' if mode['vector_parity'] > 0 else '−'}"
             for mode in outlet.modes]
    colors = [TE, "#56b4e9", TM, "#cc79a7"]
    indices = np.arange(len(names))
    axes[0].bar(indices - .18, abs(amps[0])**2 * 100, .36, color=colors, label="Вперёд")
    axes[0].bar(indices + .18, abs(amps[1])**2 * 100, .36, color="0.55", label="Назад")
    axes[0].set(xticks=indices, xticklabels=names, ylabel="% от 1 Вт", title="Модовые мощности", yscale="log")
    axes[0].legend()
    first = int(np.argmax(abs(amps[0])))
    shown = amps[0] * np.exp(-1j * np.angle(amps[0, first]))
    extent = max(.3, abs(shown).max() * 1.18)
    for index, (amplitude, label, color) in enumerate(zip(shown, names, colors, strict=True)):
        axes[1].annotate("", xy=(amplitude.real, amplitude.imag), xytext=(0, 0),
                         arrowprops=dict(arrowstyle="-|>", color=color, lw=1.7))
        axes[1].annotate(label, xy=(amplitude.real, amplitude.imag), xytext=(5, 4 if index % 2 == 0 else -9),
                         textcoords="offset points", color=color)
    axes[1].set(xlim=(-extent, extent), ylim=(-extent, extent), title=f"Фазоры · фаза {names[first]} = 0",
                xlabel="Re a", ylabel="Im a", aspect="equal")
    phases = [np.angle(pair[1] * pair[0].conj()) for pair in
              (outlet.coefficients("quasi-TE"), outlet.coefficients("quasi-TM"))]
    axes[2].bar([0, 1], phases, color=[TE, TM], width=.55)
    axes[2].set(xticks=[0, 1], xticklabels=["TE", "TM"], ylabel="рад", ylim=(-np.pi, np.pi),
                title="Фаза a− относительно a+")
    _grid(axes)
    finish(fig, folder / "06_modal_phases.png")

    total = parity_power(e, h, outlet.basis.area)
    recon = parity_power(guided, guided_h, outlet.basis.area)
    flux = poynting(e, h)[2]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.6), layout="constrained")
    axes[0].bar(np.arange(2) - .17, np.array(total) * 100, width=.34, color=TE, label="Полное поле")
    axes[0].bar(np.arange(2) + .17, np.array(recon) * 100, width=.34, color=TM, label="Базис супермод")
    axes[0].set(xticks=[0, 1], xticklabels=["Симметр.", "Антисимметр."], ylabel="% от 1 Вт",
                title="Чистый поток по чётности")
    axes[0].legend(fontsize=8)
    image = axes[1].pcolormesh(outlet.x_um, outlet.y_um, flux, cmap="RdBu_r", norm=_signed_norm(flux),
                              shading="auto")
    axes[1].set(title="Поток через выходное сечение", xlabel="x, мкм", ylabel="y, мкм", aspect="equal")
    fig.colorbar(image, ax=axes[1], label="Sᶻ, Вт/м²")
    finish(fig, folder / "07_output_flux_parity.png")


def wall_maps(result, folder, *, finish=_finish):
    data = result.data
    x, y = (data[key] for key in ("map_x_um", "map_y_um"))
    sx, sy, _ = data["map_s_w_m2"]
    samples = ((y, -sx[:, :, 0], "y"), (y, sx[:, :, -1], "y"),
               (x, -sy[:, 0, :], "x"), (x, sy[:, -1, :], "x"))
    scale = _signed_norm([abs(sample).max() for _, sample, _ in samples])
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, layout="constrained")
    fig.suptitle(f"Наружный поток в ближайшем к стенке слое отсчётов · {result.name}")
    for ax, (coordinate, sample, axis), title in zip(axes.flat, samples, WALLS, strict=True):
        heat = ax.pcolormesh(result.z, coordinate, sample.T, cmap="RdBu_r", norm=scale, shading="auto")
        _cuts(ax, result)
        ax.set(title=f"{title} стенка", ylabel=f"{axis}, мкм")
    fig.colorbar(heat, ax=axes, label="S·n, Вт/м²")
    fig.supxlabel("Координата вдоль завода z, мкм")
    finish(fig, folder / "08_wall_flux_maps.png")


def arm_transfer(result, folder, *, finish=_finish):
    data = result.data
    x, y = (data[key] for key in ("map_x_um", "map_y_um"))
    area = (x[1] - x[0]) * (y[1] - y[0]) * 1e-12
    flux = data["map_s_w_m2"][2]
    halves = [flux[..., mask].sum(axis=(1, 2), dtype=float) * area for mask in (x < 0, x > 0)]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), sharex=True, sharey=True, layout="constrained")
    fig.suptitle(f"Как меняется поток по двум плечам · {result.name}")
    for ax, powers, title in zip(axes, (result.ridge_powers(), halves),
                                 ("Движущиеся окна около гребней", "Весь поток слева и справа от x = 0"),
                                 strict=True):
        for power, label, color in zip(powers, ("Левое", "Правое"), (TE, TM), strict=True):
            ax.plot(result.z, power * 100, color=color, label=label)
        _cuts(ax, result)
        ax.set(title=title, xlabel="z, мкм", ylabel="% от 1 Вт")
        ax.grid(alpha=.22)
        ax.legend()
    finish(fig, folder / "09_arm_transfer.png")


def _groups(results):
    return [(family, sorted([item for item in results if item.case["family"] == family],
                            key=lambda item: (item.case["R1"], item.case["R2"])))
            for family in sorted({item.case["family"] for item in results})]


def _radius_label(result):
    first, second = result.case["R1"], result.case["R2"]
    return f"R = {first:g} мкм" if first == second else f"R₁/R₂ = {first:g}/{second:g} мкм"


def radius_curves(metrics, output, *, finish=_finish):
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.4), layout="constrained", sharex=True)
    fig.suptitle("Радиусы дуг при одинаковых зазорах на входе и выходе")
    paired = metrics.r1_um.eq(metrics.r2_um).all()
    radii = sorted(set(zip(metrics.r1_um, metrics.r2_um, strict=True)))
    radius_indices = {pair: i for i, pair in enumerate(radii)}
    for family, rows in metrics.groupby("family"):
        rows = rows.sort_values(["r1_um", "r2_um"])
        radius = rows.r1_um if paired else [radius_indices[pair] for pair in
                                          zip(rows.r1_um, rows.r2_um, strict=True)]
        color = TE if family == "quasi-TE" else TM
        for axis, columns in zip(axes.flat, (
            (("outlet_flux_w", "Весь поток"), ("guided_forward_w", "Прямые супермоды")),
            (("outlet_residual_w", "Вне модового базиса"), ("window_wall_escape_w", "Через стенки окна")),
            (("even_forward_w", "Симметричная"), ("odd_forward_w", "Антисимметричная")),
            (("phase_odd_minus_even_rad", "Антисимметр. − симметр."),),
        ), strict=True):
            for i, (column, label) in enumerate(columns):
                factor = 1 if column.endswith("_rad") else 100
                axis.plot(radius, rows[column] * factor, marker=("o", "s")[i], color=color,
                          linestyle=("-", "--")[i], label=f"{family} · {label}")
    for axis, title, unit in zip(axes.flat, (
        "Пропускание", "Модовый остаток и боковой вынос", "Выходные моды поляризации ввода",
        "Относительная модовая фаза",
    ), ("% от 1 Вт", "% от 1 Вт", "% от 1 Вт", "рад"), strict=True):
        axis.set(title=title, ylabel=unit)
        axis.legend(fontsize=7.7)
    _grid(axes)
    if not paired:
        axes[-1, 0].set(xticks=range(len(radii)), xticklabels=[f"{a:g}/{b:g}" for a, b in radii])
    fig.supxlabel("Общий радиус R₁ = R₂, мкм" if paired else "Радиусы R₁/R₂, мкм")
    finish(fig, output / "transmission_and_phase_by_radius.png")


def axial_comparison(results, output, *, finish=_finish):
    groups = _groups(results)
    fig, axes = plt.subplots(len(groups), 3, figsize=(13.6, 3.8 * len(groups)), sharex=True,
                             squeeze=False, layout="constrained")
    fig.suptitle("Где поле покидает области вокруг гребней")
    for row, (family, cases) in enumerate(groups):
        for color, result in zip(COLORS, cases):
            data = result.data
            x, near = result.bend_coordinate, result.near_ridges()
            label = _radius_label(result)
            axes[row, 0].plot(x, (data["window_power_w"] - near) * 100, color=color, label=label)
            axes[row, 1].plot(x, data["wall_w_per_um"].sum(axis=0) * 1000, color=color, label=label)
            axes[row, 2].plot(x, result.outward.sum(axis=0) * 100, color=color, label=label)
        for axis, title, label in zip(axes[row], ("В окне вне гребней", "Через стенки на этом участке",
                                                "Накоплено через стенки"),
                                      ("% от 1 Вт", "мВт/мкм", "% от 1 Вт"), strict=True):
            for station in (0, 1):
                axis.axvline(station, color=".55", linewidth=.75, linestyle="--")
            for color, result in zip(COLORS, cases):
                a, b, c = result.landmarks
                axis.axvline((b - a) / (c - a), color=color, linewidth=.65, linestyle=":", alpha=.42)
            axis.axhline(0, color=".75", linewidth=.7)
            axis.set(title=f"{family} · {title}", ylabel=label)
            axis.legend(fontsize=8)
    _grid(axes)
    fig.supxlabel("Нормированная координата вдоль изгиба · начало 0, конец 1, стык отмечен точками")
    finish(fig, output / "where_power_leaves.png")


def field_comparison(results, output, *, finish=_finish):
    groups = _groups(results)
    count = max(len(cases) for _, cases in groups)
    fig, axes = plt.subplots(len(groups), count, figsize=(4.4 * count, 3.9 * len(groups)),
                             sharex=True, sharey=True, squeeze=False, layout="constrained")
    fig.suptitle("Поле в плоскости xz · общая абсолютная шкала для всех радиусов")
    projected = [[case.data["map_e2"].sum(axis=1, dtype=float).T * (
        case.data["map_y_um"][1] - case.data["map_y_um"][0]) * 1e-6
                  for case in cases] for _, cases in groups]
    norm = _abs_norm([plane.max() for family in projected for plane in family])
    for row, (family, cases) in enumerate(groups):
        for column, (result, intensity) in enumerate(zip(cases, projected[row], strict=True)):
            ax = axes[row, column]
            image = ax.pcolormesh(result.bend_coordinate, result.data["map_x_um"], intensity,
                                  cmap="inferno", norm=norm, shading="auto", rasterized=True)
            _center_lines(ax, result.bend_coordinate, result.data["ridge_center_um"])
            ax.set(title=f"{family} · {_radius_label(result)}", ylabel="x, мкм")
        for ax in axes[row, len(cases):]:
            ax.set_visible(False)
    fig.colorbar(image, ax=axes, label="∫ |E|² dy, В²/м")
    fig.supxlabel("Нормированная координата вдоль изгиба")
    finish(fig, output / "field_comparison.png")


def segments(segments, output, *, finish=_finish):
    grouped = list(segments.groupby("family"))
    fig, axes = plt.subplots(len(grouped), 2, figsize=(10.8, 3.6 * len(grouped)), squeeze=False,
                             layout="constrained", sharex=True)
    fig.suptitle("Сегменты S-завода и боковой вынос")
    for row, (family, data) in enumerate(grouped):
        groups = list(data.groupby("geometry", sort=False))
        width = .78 / len(groups)
        for i, (name, values) in enumerate(groups):
            x = np.arange(len(REGIONS)) + (i - (len(groups) - 1) / 2) * width
            for axis, key in zip(axes[row], ("outward_w", "near_ridge_change_w"), strict=True):
                axis.bar(x, values[key] * 100, width=width, color=COLORS[i % len(COLORS)], label=name)
        for axis, title in zip(axes[row], ("Боковой вынос", "Изменение потока рядом с гребнями"), strict=True):
            axis.axhline(0, color=".35", linewidth=.7)
            axis.set(title=f"{family} · {title}", ylabel="п. п. от 1 Вт",
                     xticks=np.arange(len(REGIONS)), xticklabels=REGIONS)
            axis.legend(fontsize=8)
    _grid(axes)
    finish(fig, output / "segment_power.png")


def quality(metrics, output, *, finish=_finish):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.35), layout="constrained")
    fig.suptitle("Дискретизация и проверка баланса")
    for family, rows in metrics.groupby("family"):
        rows = rows.sort_values("r1_um")
        color = TE if family == "quasi-TE" else TM
        for ax, key, factor in zip(axes, ("elements", "dof", "window_closure_w"),
                                   (1e-6, 1e-6, 100), strict=True):
            ax.plot(rows.r1_um, rows[key] * factor, marker="o", color=color, label=family)
    for ax, title, unit in zip(axes, ("Элементы", "Степени свободы", "Невязка у выходного сечения"),
                               ("млн", "млн", "п. п. от 1 Вт"), strict=True):
        ax.set(title=title, xlabel="R, мкм", ylabel=unit)
        ax.legend(fontsize=8)
    axes[2].axhline(0, color=".65", linewidth=.75)
    _grid(axes)
    finish(fig, output / "mesh_and_balance.png")


def conversion(metrics, output, *, finish=_finish):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    fig.suptitle("Обратная волна и переход в другую поляризацию")
    for family, rows in metrics.groupby("family"):
        rows = rows.sort_values(["r1_um", "r2_um"])
        color = TE if family == "quasi-TE" else TM
        labels = [f"{a:g}" if a == b else f"{a:g}/{b:g}" for a, b in zip(rows.r1_um, rows.r2_um, strict=True)]
        axes[0].plot(labels, rows.entrance_backward_in_basis_w * 100, marker="o", color=color,
                     label=f"{family} · у входа")
        axes[0].plot(labels, rows.guided_backward_w * 100, marker="s", color=color, linestyle="--",
                     label=f"{family} · на выходе")
        axes[1].plot(labels, rows.cross_family_forward_w * 100, marker="o", color=color, label=family)
    for axis, title in zip(axes, ("Обратный поток в модовом базисе",
                                 "Другая поляризация на выходе"), strict=True):
        axis.set(title=title, xlabel="Радиусы, мкм", ylabel="% от 1 Вт", yscale="log")
        axis.legend(fontsize=8)
    _grid(axes)
    finish(fig, output / "reflection_and_conversion.png")


def mesh_comparison(comparison, output, *, finish=_finish):
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.9), layout="constrained")
    fig.suptitle("Что меняет локальное сгущение сетки LiNbO₃")
    x = np.arange(len(comparison))
    labels = comparison.geometry + " · " + comparison.family
    axes[0].bar(x - .17, comparison.coarse_elements * 1e-6, .34, label="Исходная", color=TE)
    axes[0].bar(x + .17, comparison.fine_elements * 1e-6, .34, label="Сгущённая", color=TM)
    axes[0].set(ylabel="млн", title="Число элементов")
    axes[0].legend()
    axes[1].bar(x, comparison.max_mode_power_change_w * 100, width=.56, color=TE)
    axes[1].set(ylabel="п. п. от 1 Вт", title="Максимальное изменение мощности моды")
    axes[2].bar(x, comparison.relative_phase_change_rad, width=.56, color=TM)
    axes[2].set(ylabel="рад", title="Изменение относительной фазы")
    for axis in axes:
        axis.set(xticks=x, xticklabels=labels)
    _grid(axes)
    finish(fig, output / "local_mesh_comparison.png")


def write_case_figures(result, folder):
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder / "longitudinal.csv", result.longitudinal())
    transport(result, folder)
    longitudinal_maps(result, folder)
    atlas(result, folder)
    outlet_figures(result, folder)
    wall_maps(result, folder)
    arm_transfer(result, folder)


def write_radius_report(output, jobs):
    results = [RadiusResult.load(job) for job in jobs if job.parameters.get("spatial") and job.ready()]
    if not results:
        return
    metrics, segments = [], []
    for result in results:
        folder = output / "cases" / (result.case["name"] + "-" + result.case["family"].lower()
                                     + "-" + result.case["side"])
        metrics.append(result.metrics())
        segments.append(result.segments())
        write_case_figures(result, folder)
    metrics = pd.DataFrame(metrics)
    segments = pd.concat(segments, ignore_index=True)
    write_csv(output / "radius_metrics.csv", metrics)
    write_csv(output / "segment_flux.csv", segments)
    write_csv(output / "output_phasors.csv", pd.concat([result.phasors() for result in results], ignore_index=True))
    radius_curves(metrics, output)
    axial_comparison(results, output)
    field_comparison(results, output)
    segments(segments, output)
    quality(metrics, output)
    conversion(metrics, output)
    comparison = local_mesh_comparison(jobs)
    if not comparison.empty:
        write_csv(output / "local_mesh_comparison.csv", comparison)
        mesh_comparison(comparison, output)
    from .mesh_audit import write_mesh_report

    write_mesh_report(output, jobs, comparison)
