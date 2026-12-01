"""Field maps and coupling figures for the 2D and straight 3D couplers."""

import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.colors import LogNorm, SymLogNorm
from matplotlib.patches import Polygon
import numpy as np

from ...artifacts import atomic_path
from .analysis import component_parity, ridge_polygons



def draw_cross_section(ax, outlines, film_y, *, dark):
    edge, halo = ("white", "#222222") if dark else ("#151515", "white")
    effects = [patheffects.withStroke(linewidth=2.5, foreground=halo)]
    for outline in outlines:
        ax.add_patch(Polygon(outline, fill=False, edgecolor=edge, linewidth=1.2,
                             path_effects=effects, zorder=4))
    ax.axhline(film_y, color=edge, linewidth=.8, linestyle="--", alpha=.8,
               path_effects=effects, zorder=3)


def plot_modes(path, modes, geometry, width, *, diagnostic=False):
    gap = modes[0].gap
    outlines = ridge_polygons(geometry, width, gap)
    fig, axes = plt.subplots(len(modes), 2, figsize=(9, 2.05 * len(modes) + .4),
                             sharex=True, sharey=True, squeeze=False, layout="constrained")
    densities, components = [], []
    for item in modes:
        x, y, electric = item.profile.x_um, item.profile.y_um, item.profile.electric
        density = np.sum(abs(electric)**2, axis=0)
        area = (x[1] - x[0]) * (y[1] - y[0])
        scale = np.sqrt(np.nansum(density) * area)
        densities.append(density / scale**2)
        component = electric[np.argmax(item.fractions[:2])]
        amplitude = np.where(x[None, :] > 0, abs(component), np.nan)
        row, col = np.unravel_index(np.nanargmax(amplitude), amplitude.shape)
        components.append((component * np.exp(-1j*np.angle(component[row, col]))).real / scale)
    max_density = max(np.nanmax(density) for density in densities)
    max_amplitude = max(np.nanmax(abs(component)) for component in components)

    for row, (item, density, component) in enumerate(zip(modes, densities, components, strict=True)):
        x, y = item.profile.x_um, item.profile.y_um
        heat = axes[row, 0].pcolormesh(x, y, density / max_density, shading="nearest",
                                      cmap="inferno", vmin=0, vmax=1)
        signed = axes[row, 1].pcolormesh(x, y, component / max_amplitude, shading="nearest",
                                        cmap="RdBu_r", vmin=-1, vmax=1)
        parity = "even" if item.parity >= .9 else "odd" if item.parity <= -.9 else "mixed"
        phase = "in phase" if item.component_phase >= .9 else "opposite phase" if item.component_phase <= -.9 else "mixed phase"
        axis = ("x", "y")[np.argmax(item.fractions[:2])]
        axes[row, 0].set_ylabel("y (µm)")
        prefix = f"{item.polarization} · {item.key} · " if diagnostic else ""
        axes[row, 0].set_title(fr"{prefix}$|E|^2$ · vector-{parity} · $n_{{eff}}$={item.neff.real:.8f}",
                               fontsize=10 if diagnostic else None)
        axes[row, 1].set_title(fr"$Re(E_{axis})$ · {phase}")
        for col, ax in enumerate(axes[row]):
            draw_cross_section(ax, outlines, geometry.film_height_um, dark=col == 0)
            ax.set_aspect("equal")
            ax.set_xlim(-gap/2-width-.7, gap/2+width+.7)
            ax.set_ylim(-.55, 1.15)
    for ax in axes[-1]:
        ax.set_xlabel("x (µm)")
    fig.colorbar(heat, ax=axes[:, 0], label=r"Relative $|E|^2$")
    fig.colorbar(signed, ax=axes[:, 1], label=r"Relative $Re(E)$")
    label = "Low-loss localized candidates" if diagnostic else modes[0].polarization
    fig.suptitle(f"{label}   w = {width:g} µm   g = {gap:g} µm")
    fig.savefig(path, dpi=175)
    plt.close(fig)


def plot_coupling(output, pairs, wavelength_um):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), layout="constrained")
    transfer, transfer_axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True, layout="constrained")
    z = np.linspace(0, 200, 401)
    for i, (family, color) in enumerate((("quasi-TE", "C0"), ("quasi-TM", "C1"))):
        table = [row for row in pairs if row["family"] == family]
        gap = np.array([row["gap_um"] for row in table])
        delta = np.array([row["delta_neff"] for row in table])
        length = np.array([row["L_pi_um"] for row in table])
        measured = np.isfinite(delta) & (delta > 0)
        resolved = np.isfinite(length)
        axes[0].plot(gap, np.where(resolved, delta, np.nan), "o-", color=color, label=family)
        axes[0].scatter(gap[measured & ~resolved], delta[measured & ~resolved], edgecolors=color,
                        facecolors="none", marker="o")
        signed_delta = np.array([row["even_minus_odd_neff"] for row in table])
        gx, ly = break_at_sign_change(gap, length, signed_delta)
        axes[1].plot(gx, ly, "o-", color=color, label=family)
        for g, splitting in zip(gap[resolved], delta[resolved], strict=True):
            transfer_axes[i].plot(z, np.sin(np.pi * splitting * z / wavelength_um)**2, label=f"{g:g}")
        ax = transfer_axes[i]
        ax.set(title=family, xlabel="Propagation distance z (µm)", ylim=(0, 1.02))
        if resolved.any():
            ax.legend(title="g (µm)", ncol=2, fontsize=7)
    for ax, label in zip(axes, (r"$|\Delta\mathrm{Re}(n_{eff})|$", r"$L_\pi$ (µm)"), strict=True):
        ax.set(xlabel="Top gap g (µm)", ylabel=label, yscale="log")
        ax.legend()
        ax.grid(alpha=.2)
    transfer_axes[0].set_ylabel("Power fraction in the other guide")
    fig.suptitle("Open markers: splitting unresolved or awaiting verification")
    transfer.suptitle("Straight coupler · low-loss two-mode estimate")
    fig.savefig(output / "splitting_and_length.png", dpi=170)
    transfer.savefig(output / "power_transfer.png", dpi=170)
    plt.close(fig)
    plt.close(transfer)


def signed_component(profile, axis):
    """Fix the arbitrary common phase at the left ridge; return |Ec| sign Re(Ec)."""
    component = profile.electric[axis]
    left = np.where(profile.x_um[None, :] < 0, np.abs(component), np.nan)
    iy, ix = np.unravel_index(np.nanargmax(left), left.shape)
    fixed = component * np.exp(-1j * np.angle(component[iy, ix]))
    signed = abs(fixed) * np.sign(fixed.real)
    return signed / np.nanmax(abs(fixed))


def plot_signed_quartet(path, pairs, geometry, width):
    """2x2 maps: scalar-component symmetry (not vector parity), with actual neff."""
    if set(pairs) != {"quasi-TE", "quasi-TM"}:
        return
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.2), layout="constrained")
    audit = []
    for row, family in enumerate(("quasi-TE", "quasi-TM")):
        axis = 0 if family == "quasi-TE" else 1
        # For Ex vector reflection changes the scalar symmetry sign.
        ordered = sorted(pairs[family], key=lambda m: -component_parity(m.profile, axis))
        for column, item in enumerate(ordered):
            ax = axes[row, column]
            pc = component_parity(item.profile, axis)
            scalar = "симметрична" if pc >= .9 else "антисимметрична" if pc <= -.9 else "смешанная симметрия"
            relation = "+" if pc >= 0 else "−"
            vp = "+" if item.parity > 0 else "−"
            field = signed_component(item.profile, axis)
            mesh = ax.pcolormesh(item.profile.x_um, item.profile.y_um, field,
                                cmap="RdBu_r", vmin=-1, vmax=1, shading="nearest")
            draw_cross_section(ax, ridge_polygons(geometry, width, item.gap),
                               geometry.film_height_um, dark=False)
            ax.set(xlim=(-1.5, 1.5), ylim=(-.35, 1.05), aspect="equal",
                   xlabel="x, мкм", ylabel="y, мкм")
            ax.set_title(f"{family}: E{'x' if axis == 0 else 'y'} {scalar} относительно x = 0\n"
                         f"Re(n_eff) = {item.neff.real:.9f}", fontsize=10)
            audit.append(dict(family=family, axis="Ex" if axis==0 else "Ey", neff_real=item.neff.real,
                              scalar_x_parity=pc, vector_x_parity=item.parity,
                              solution_id=item.key))
    fig.colorbar(mesh, ax=axes, label=r"$|E_c|\,\mathrm{sign}(\mathrm{Re}\,E_c)/\max|E_c|$", shrink=.85)
    fig.suptitle("Зазор 0,8 мкм · λ = 1,55 мкм · фаза зафиксирована на левом гребне")
    fig.savefig(path, dpi=190)
    fig.savefig(path.with_name("field_profiles_gap08_clear.png"), dpi=190)
    plt.close(fig)
    import pandas as pd
    pd.DataFrame(audit).to_csv(path.with_suffix(".csv"), index=False)


def plot_index_branches(output, pairs, wavelength_um):
    """Plot neff with persistent parity labels; keep uncertainty and signed splitting."""
    import pandas as pd
    table = pd.DataFrame(pairs)
    fig, ax = plt.subplots(figsize=(10.5, 5.3), layout="constrained")
    figz, az = plt.subplots(figsize=(9.5, 4.8), layout="constrained")
    figs, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")

    for family, color in (("quasi-TE", "C0"), ("quasi-TM", "C1")):
        group = table[table.family == family]
        for key, parity, marker, ls in (("even_neff_real", "vector-even", "o", "-"),
                                        ("odd_neff_real", "vector-odd", "s", "--")):
            ax.plot(group.gap_um, group[key], color=color, marker=marker, ls=ls,
                    markersize=4, label=f"{family}, " + ("симм." if (parity == "vector-even") == (family == "quasi-TM") else "антисимм.") + (" Ex" if family == "quasi-TE" else " Ey"))
            if family == "quasi-TM":
                az.plot(group.gap_um, group[key], color="C2" if parity=="vector-even" else "C3",
                        marker=marker, ls=ls, label="симметричная Ey" if parity=="vector-even" else "антисимметричная Ey")
        split = group.even_minus_odd_neff
        axes[0].plot(group.gap_um, split, "o-", color=color, label=family)
        axes[1].plot(group.gap_um, split, "o-", color=color, label=family)

    ax.set(xlabel="Зазор между верхними краями g, мкм", ylabel=r"$\mathrm{Re}(n_\mathrm{eff})$",
           title="Эффективные показатели четырёх связанных супермод · λ = 1550 нм")
    ax.legend(ncol=2); ax.grid(alpha=.25)
    fig.savefig(output / "neff_vs_gap.png", dpi=190);plt.close(fig)
    az.set(xlim=(1.35, 2.25), ylim=(1.7876, 1.78845), xlabel="Зазор g, мкм",
           ylabel=r"$\mathrm{Re}(n_\mathrm{eff})$", title="Quasi-TM: смена порядка супермод по эффективному показателю")
    az.legend();az.grid(alpha=.25)
    figz.savefig(output / "tm_neff_zoom.png", dpi=190);plt.close(figz)
    for a in axes:
        a.axhline(0, color=".3", lw=.8);a.grid(alpha=.25)
        a.set(xlabel="Зазор g, мкм", ylabel=r"$\mathrm{Re}(n_{even}-n_{odd})$")
        a.legend()
    axes[0].set_title("Знаковое расщепление: вся серия")
    axes[1].set(xlim=(1.35, 2.25), ylim=(-1.6e-4, 2.0e-4), title="Область разворота quasi-TM")
    figs.savefig(output / "signed_splitting.png", dpi=190);plt.close(figs)
    plot_fixed_length_transfer(output, table, wavelength_um)



def break_at_sign_change(gap, values, signed):
    """Do not draw a finite length curve across a possible zero-splitting pole."""
    xx, yy = [], []
    for i, (x, y) in enumerate(zip(gap, values, strict=True)):
        if i and signed[i-1] * signed[i] < 0:
            xx.append((gap[i-1]+x)/2); yy.append(np.nan)
        xx.append(x); yy.append(y)
    return np.asarray(xx), np.asarray(yy)


def plot_tm_checks(output, pairs, verification):
    import pandas as pd
    table = pd.DataFrame(pairs)
    tm = table[(table.family == "quasi-TM") & table.gap_um.between(1.4,2.4)]
    checks = pd.DataFrame(verification)
    checks = checks[(checks.family == "quasi-TM") & (checks.check == "finer_mesh")
                    & checks.gap_um.between(1.4,2.4) & (checks.status == "matched")]
    fig, axes = plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    axes[0].plot(tm.gap_um, tm.even_minus_odd_neff*1e4, "o-", label="Исходная сетка")
    if not checks.empty:
        axes[0].plot(checks.gap_um, checks.checked_signed_delta_neff*1e4, "s", ms=8,
                     mfc="none", color="C3", label="Сгущённая сетка")
    axes[0].axhline(0,color=".4",lw=.8)
    axes[0].set(ylabel=r"$10^4\,\mathrm{Re}(n_{even}-n_{odd})$", title="Проверка смены знака TM-расщепления")
    xx,yy=break_at_sign_change(tm.gap_um.to_numpy(),tm.L_pi_um.to_numpy()/1000,
                              tm.even_minus_odd_neff.to_numpy())
    axes[1].plot(xx,yy,"o-",color="C1")
    axes[1].axvspan(1.6,1.8,color=".85",alpha=.5,label="Интервал смены знака")
    axes[1].set(ylabel=r"$L_\pi$, мм", title="Длина: линия не проводится через возможный полюс")
    for ax in axes:
        ax.set_xlabel("Зазор g, мкм");ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.savefig(output/"tm_turnover_checks.png",dpi=190);plt.close(fig)


def plot_fixed_length_transfer(output, table, wavelength_um):
    """Do not interpolate a sparsely sampled oscillatory transfer function in gap."""
    fig, axes = plt.subplots(1,3,figsize=(15,4.8),layout="constrained")
    for family,color in (("quasi-TE","C0"),("quasi-TM","C1")):
        group = table[table.family==family]
        axes[0].plot(group.gap_um,group.P_cross_200um*100,"o",color=color,label=family)
        weak=group[group.gap_um>=2.]
        axes[1].semilogy(weak.gap_um,weak.P_cross_200um*100,"o",color=color,label=family)
    axes[0].set(xlabel="Зазор g, мкм",ylabel="Передача в соседнее плечо, %",
                title="При z = 200 мкм: отдельные точки",ylim=(-3,103))
    axes[0].annotate("g = 1,2: почти возврат\nв исходное плечо",xy=(1.2,.01573),xytext=(1.65,43),
                     fontsize=8,arrowprops=dict(arrowstyle="->",color=".4"))
    axes[1].axhline(1,color=".4",ls="--",label="1% (пример допуска)")
    axes[1].set(xlabel="Зазор g, мкм",ylabel="Передача при z = 200 мкм, %",
                title="Увеличение области g ≥ 2 мкм")
    z=np.linspace(0,210,1001)
    for gap,color in ((1.,"C2"),(1.2,"C3"),(1.4,"C4")):
        rows=table[(table.family=="quasi-TE") & np.isclose(table.gap_um,gap)]
        if len(rows)!=1 or not np.isfinite(rows.iloc[0].L_pi_um):continue
        row=rows.iloc[0]
        curve=np.sin(np.pi*row.delta_neff*z/wavelength_um)**2
        axes[2].plot(z,curve*100,color=color,label=f"TE: g = {gap:g} мкм")
        axes[2].plot(200,row.P_cross_200um*100,"o",color=color)
    axes[2].axvline(200,color=".4",ls="--",lw=.8)
    axes[2].set(xlabel="Расстояние z, мкм",ylabel="Передача в соседнее плечо, %",
                title="Возврат TE при 200 ≈ 2Lπ (g = 1,2)",ylim=(-3,103))
    for ax in axes:ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.suptitle("Двухмодовый прогноз: минимум передачи в одном сечении не означает слабую связь",fontsize=12)
    fig.savefig(output/"cross_power_200um.png",dpi=190)
    fig.savefig(output/"transfer_200um_three_panels.png",dpi=190);plt.close(fig)


def plot_straight_case(output, model, data, power, *, input_left):
    geometry = model.cross_section()
    x, y = data["x_um"], data["y_um"]
    z, left, right = power["z_um"], power["left_w"], power["right_w"]
    _, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    axes[0].plot(z, power["cross_fraction"], label="COMSOL 3D")
    if input_left:
        axes[0].plot(z, power["prediction_2d"], "--", label="2D two-mode prediction")
    axes[0].set(ylabel="Cross power fraction", ylim=(0, 1.03))
    axes[1].plot(z, left, label="Left half")
    axes[1].plot(z, right, label="Right half")
    axes[1].plot(z, left+right, ":", color="0.25", label="Net flux")
    axes[1].set(ylabel="Power (W)")
    for ax in axes:
        ax.set_xlabel("Distance from input (µm)")
        ax.legend()
    stem = f"g_{model.gap_um:g}_{model.family}"
    axes[0].figure.savefig(output / f"{stem}_power.png", dpi=165)
    plt.close(axes[0].figure)
    slices = data["electric_squared"]
    fig, axes = plt.subplots(len(slices), 1, figsize=(6.5, 2*len(slices)), sharex=True,
                             squeeze=False, layout="constrained")
    outlines = ridge_polygons(geometry, model.width_um, model.gap_um)
    limit = slices.max()
    for ax, image, distance in zip(axes[:, 0], slices, data["slice_um"], strict=True):
        color = ax.pcolormesh(x, y, image / limit, shading="nearest", cmap="inferno", vmin=0., vmax=1.)
        draw_cross_section(ax, outlines, geometry.film_height_um, dark=True)
        ax.set(xlim=(-model.gap_um/2-1.2, model.gap_um/2+1.2), ylim=(-.65, 1.25),
               ylabel="y (µm)", title=f"Distance from input {distance:g} µm", aspect="equal")
    axes[-1, 0].set_xlabel("x (µm)")
    fig.colorbar(color, ax=axes[:, 0], label=r"Relative $|E|^2$")
    fig.savefig(output / f"{stem}_fields.png", dpi=165)
    plt.close(fig)


def plot_straight_volume(path, model, data):
    intensity = data["electric_squared_volume"]
    flux = data["longitudinal_flux_w_m2"]
    x, y, z = data["x_um"], data["y_um"], data["z_um"]
    iy = int(np.argmax(intensity.sum(axis=(0, 2), dtype=np.float64)))
    center = (model.gap_um + model.width_um) / 2
    left, right = [int(np.argmin(abs(x-position))) for position in (-center, center)]
    intensity_peak = max(float(intensity.max()), np.finfo(np.float32).tiny)
    flux_peak = max(float(np.max(abs(flux))), np.finfo(np.float32).tiny)
    intensity_norm = LogNorm(vmin=1e-5, vmax=1.)
    flux_norm = SymLogNorm(linthresh=.01, vmin=-1., vmax=1.)
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.3), sharex=True, layout="constrained")

    heat = axes[0, 0].pcolormesh(z, x, (intensity[:, iy] / intensity_peak).T,
                                shading="nearest", cmap="inferno", norm=intensity_norm)
    signed = axes[0, 1].pcolormesh(z, x, (flux[:, iy] / flux_peak).T,
                                  shading="nearest", cmap="RdBu_r", norm=flux_norm)
    axes[0, 0].set(title=fr"$|E|^2$ at y = {y[iy]:.2f} µm", ylabel="x (µm)")
    axes[0, 1].set(title=fr"Signed forward flux at y = {y[iy]:.2f} µm", ylabel="x (µm)")
    for ax in axes[0]:
        ax.axhline(0, color=".6", linewidth=.7, linestyle=":")

    for ax, index in zip(axes[1], (left, right), strict=True):
        ax.pcolormesh(z, y, (intensity[:, :, index] / intensity_peak).T,
                      shading="nearest", cmap="inferno", norm=intensity_norm)
        ax.set(title=fr"$|E|^2$ at x = {x[index]:.2f} µm",
               ylabel="y (µm)", xlabel="Distance from input (µm)")
    fig.colorbar(heat, ax=[axes[0, 0], *axes[1]], label=r"Relative $|E|^2$")
    fig.colorbar(signed, ax=axes[0, 1], label="Relative signed power flux")
    try:
        with atomic_path(path) as temporary:
            fig.savefig(temporary, dpi=160)
    finally:
        plt.close(fig)
