"""Entry point and plots for the native four-BMA straight 3D coupler."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    # Direct execution puts the studies directory on the import path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, SymLogNorm
import numpy as np
import pandas as pd

from linbo3.artifacts import atomic_path, write_csv
from linbo3.comsol_models.coupled.analysis import ridge_polygons
from linbo3.comsol_models.coupled.plots import draw_cross_section




def case_metrics(data):
    powers = data["power_w"]
    total = powers.sum(axis=1)
    if not np.isfinite(total).all() or np.min(total) <= 0:
        raise ValueError("Продольный поток должен быть положителен от входа к выходу")
    incoming = int(np.argmin(abs(data["z_um"]-.1)))
    return dict(left_in=float(powers[incoming, 0]/total[incoming]),
                cross_out=float(powers[-1, 1]/total[-1]), power_in_w=float(total[incoming]),
                power_out_w=float(total[-1]), power_drift=float(np.max(abs(total/total[incoming]-1))),
                layers=None, elements=int(data["elements"]), dof=int(data["dof"]),
                elapsed_s=float(data["elapsed_s"]))


def plot_case(output, case, data, geometry):
    excitation = case.excitation
    x, y, z = data["x_um"], data["y_um"], data["z_um"]
    powers = data["power_w"]
    _, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    left, right = powers.T
    ideal = np.sin((excitation.beta[0]-excitation.beta[1]) * z * 1e-6/2)**2
    axes[0].plot(z, right/(left+right), label="COMSOL 3D")
    if getattr(excitation, 'input_left', True):
        axes[0].plot(z, ideal, "--", label="2D two-mode prediction")
    axes[0].set(ylabel="Cross power fraction", ylim=(0, 1.03))
    axes[1].plot(z, left, label="Left half")
    axes[1].plot(z, right, label="Right half")
    axes[1].plot(z, left+right, ":", color="0.25", label="Net flux")
    axes[1].set(ylabel="Power (W)")
    for ax in axes:
        ax.set_xlabel("Distance from input (µm)")
        ax.legend()
    stem = f"g_{excitation.gap_um:g}_{excitation.family}_{case.layers}layers"
    axes[0].figure.savefig(output / f"{stem}_power.png", dpi=165)
    plt.close(axes[0].figure)
    write_csv(output / f"{stem}_power.csv", pd.DataFrame(
        dict(z_um=z, left_w=left, right_w=right, cross_fraction=right/(left+right), prediction_2d=ideal)))

    slices = data["electric_squared"]
    fig, axes = plt.subplots(len(slices), 1, figsize=(6.5, 2*len(slices)), sharex=True,
                             squeeze=False, layout="constrained")
    outlines = ridge_polygons(geometry, excitation.width_um, excitation.gap_um)
    limit = slices.max()
    for ax, image, distance in zip(axes[:, 0], slices, data["slice_um"], strict=True):
        color = ax.pcolormesh(x, y, image / limit, shading="nearest", cmap="inferno", vmin=0., vmax=1.)
        draw_cross_section(ax, outlines, geometry.film_height_um, dark=True)
        ax.set(xlim=(-excitation.gap_um/2-1.2, excitation.gap_um/2+1.2), ylim=(-.65, 1.25),
               ylabel="y (µm)", title=f"Distance from input {distance:g} µm", aspect="equal")
    axes[-1, 0].set_xlabel("x (µm)")
    fig.colorbar(color, ax=axes[:, 0], label=r"Relative $|E|^2$")
    fig.savefig(output / f"{stem}_fields.png", dpi=165)
    plt.close(fig)


def plot_volume(path, case, data, volume):
    intensity = volume["electric_squared_volume"]
    flux = volume["longitudinal_flux_w_m2"]
    x, y, z = data["x_um"], data["y_um"], data["z_um"]
    iy = int(np.argmax(intensity.sum(axis=(0, 2), dtype=np.float64)))
    center = (case.excitation.gap_um + case.excitation.width_um) / 2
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


def main():
    from linbo3.comsol_models.coupler_3d.numeric import main as numeric_main
    numeric_main()


if __name__ == "__main__":
    main()
