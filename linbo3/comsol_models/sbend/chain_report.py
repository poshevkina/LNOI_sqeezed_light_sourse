"""Plots and numerical exports for the R150 transition experiment."""

import csv

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

from ...artifacts import save_arrays, write_csv, write_json
from ...coupler_chain import ARM_LABELS, MODE_LABELS, half_grams, translate
from ...modal_projection import OutputModes
from .modal_analysis import modal_beta
from .radius_analysis import RadiusResult
from .radius_plots import segments, write_case_figures


def _csv(path, headers, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)


def _save(figure, path):
    try:
        figure.savefig(path, dpi=145)
    finally:
        plt.close(figure)


def _db(field):
    maximum = max(float(np.max(field)), np.finfo(float).tiny)
    return 10 * np.log10(np.maximum(field / maximum, 1e-5))


def write_straight_report(folder, fields):
    modes = fields.modes["outgoing"]
    beta = modal_beta(modes)
    splitting = abs((beta[::2] - beta[1::2]).real)
    if not np.isfinite(splitting).all() or np.any(splitting <= 0):
        raise ValueError("Не подтверждено конечное расщепление прямой пары")
    lengths = np.pi / splitting * 1e6
    write_section_modes(folder, "straight-modes", fields)
    write_json(folder / "beat-length.json", dict(gap_um=.9, wavelength_um=1.55,
                                                l_pi_te_um=float(lengths[0]), l_pi_tm_um=float(lengths[1])))
    z = np.unique(np.r_[np.linspace(0, 2*max(lengths), 801), lengths])
    cross = np.sin(np.pi * z[:, None] / (2 * lengths))**2
    _csv(folder / "ideal-beating.csv", ("length_um", "te_cross_fraction", "tm_cross_fraction"),
         [(length, *row) for length, row in zip(z, cross, strict=True)])
    figure, ax = plt.subplots(layout="constrained", figsize=(8, 4))
    for i, label in enumerate(("quasi-TE", "quasi-TM")):
        line, = ax.plot(z, cross[:, i], label=f"{label}, Lπ = {lengths[i]:.2f} мкм")
        ax.axvline(lengths[i], color=line.get_color(), linestyle=":")
    ax.set(title="Идеальная перекачка в прямой паре", xlabel="длина, мкм", ylabel="доля мощности в другом плече")
    ax.legend()
    _save(figure, folder / "ideal-beating.png")


def write_section_modes(folder, name, fields):
    modes = fields.modes["outgoing"]
    _csv(folder / f"{name}.csv", ("family", "vector_parity", "dominant_component_cos", "neff_real", "neff_imag"),
         [(m["family"], m["vector_parity"], m["component_phase_cos"], m["neff_real"], m["neff_imag"]) for m in modes])
    figure, axes = plt.subplots(2, 4, layout="constrained", figsize=(13, 6))
    for row, (vectors, label) in enumerate(((fields.outgoing.electric, "|E|²"), (fields.outgoing.magnetic, "|H|²"))):
        values = _db(np.sum(abs(vectors)**2, axis=1))
        for ax, field, mode in zip(axes[row], values, MODE_LABELS, strict=True):
            image = ax.pcolormesh(fields.x*1e6, fields.y*1e6, field, vmin=-50, vmax=0, shading="auto")
            ax.set(title=f"{mode} · {label}", xlabel="x, мкм", ylabel="y, мкм")
        figure.colorbar(image, ax=axes[row], label="дБ")
    _save(figure, folder / f"{name}.png")


def plot_transition(output, result):
    output.mkdir(parents=True, exist_ok=True)
    with result.open_arrays() as arrays:
        x, y = arrays["x_um"], arrays["y_um"]
        z, xx, yy = (arrays[f"map_{axis}_um"] for axis in "zxy")
        s = arrays["map_s_w_m2"][2]
        e2, h2 = arrays["map_e2"], arrays["map_h2"]
        centers = arrays["ridge_center_um"]
        walls = arrays["wall_cumulative_w"]
        window, closure = arrays["window_power_w"], arrays["window_closure_w"]
        modal = arrays["amplitudes"]
        figure, axes = plt.subplots(2, 2, layout="constrained", figsize=(9, 6))
        for row, key in enumerate(("electric", "magnetic")):
            fields = abs(arrays[key])**2
            intensity = _db(fields.sum(axis=1))
            for col in range(2):
                ax = axes[row, col]
                image = ax.pcolormesh(x, y, intensity[col], vmin=-50, vmax=0, shading="auto")
                ax.set(title=f"{key} · {'вход' if col == 0 else 'выход'}", xlabel="x, мкм", ylabel="y, мкм")
        figure.colorbar(image, ax=axes, label="дБ от максимума для данного поля")
        _save(figure, output / "port-fields.png")

        figure, axes = plt.subplots(3, 5, layout="constrained", figsize=(14, 8))
        planes = np.linspace(0, len(z)-1, axes.shape[1], dtype=int)
        for row, (fields, label) in enumerate(((e2, "|E|²"), (h2, "|H|²"), (s, "S_z"))):
            levels = fields if row == 2 else _db(fields)
            limit = max(float(np.max(abs(levels))), np.finfo(float).tiny)
            norm = Normalize(-limit, limit) if row == 2 else Normalize(-50, 0)
            for col, index in enumerate(planes):
                ax = axes[row, col]
                image = ax.pcolormesh(xx, yy, levels[index], norm=norm, shading="auto",
                                      cmap="RdBu_r" if row == 2 else "viridis")
                ax.set(title=f"{label}, z={z[index]:.1f} мкм", xlabel="x, мкм", ylabel="y, мкм")
            figure.colorbar(image, ax=axes[row], label="Вт/м²" if row == 2 else "дБ")
        _save(figure, output / "field-atlas.png")

        figure, axes = plt.subplots(3, 1, layout="constrained", figsize=(9, 9))
        for ax, (fields, label) in zip(axes, ((e2, "|E|²"), (h2, "|H|²"), (s, "S_z")), strict=True):
            lateral = fields.sum(axis=1)
            values = lateral if label == "S_z" else _db(lateral)
            image = ax.pcolormesh(z, xx, values.T, shading="auto")
            ax.plot(z, centers, "w--", lw=.7)
            ax.plot(z, -centers, "w--", lw=.7)
            ax.set(title=label, xlabel="z, мкм", ylabel="x, мкм")
            figure.colorbar(image, ax=ax, label="Сумма S_z по y" if label == "S_z" else "дБ")
        _save(figure, output / "longitudinal-fields.png")

        figure, axes = plt.subplots(2, 1, layout="constrained", figsize=(9, 7))
        area = (xx[1] - xx[0]) * (yy[1] - yy[0]) * 1e-12
        for mask, label in ((xx < 0, "левое плечо"), (xx >= 0, "правое плечо")):
            axes[0].plot(z, area * s[..., mask].sum(axis=(1, 2)), label=label)
        axes[0].plot(z, window, label="весь поток")
        for wall, label in zip(walls, ("левая", "правая", "нижняя", "верхняя"), strict=True):
            axes[1].plot(z, wall, label=label)
        axes[1].plot(z, closure, "k--", label="невязка баланса")
        for ax in axes:
            for landmark in arrays["arc_limits_um"]:
                ax.axvline(landmark, color=".65", linestyle=":")
            ax.legend()
            ax.set(xlabel="z, мкм", ylabel="Вт")
        _save(figure, output / "power-and-pml.png")

        figure, ax = plt.subplots(layout="constrained", figsize=(8, 3.8))
        idx = np.arange(4)
        ax.bar(idx-.18, abs(modal[0])**2, width=.36, label="передача на выходе")
        ax.bar(idx+.18, abs(arrays["input_amplitudes"][1])**2, width=.36, label="отражение на входе")
        ax.set(xticks=idx, xticklabels=MODE_LABELS, ylabel="Вт при поданном 1 Вт")
        ax.legend()
        _save(figure, output / "transmission-reflection.png")
        launch_phase = np.angle(np.vdot(arrays["expected_input"], arrays["input_amplitudes"][0]))
        target = float(arrays["reference_z_um"][1])
        coefficients = translate(modal, modal_beta(result.modes["outgoing"]), target - arrays["z_um"][1])
        coefficients *= np.exp(-1j*launch_phase)
        _csv(output / "output-modes.csv", ("direction", "mode", "z_reference_um", "real", "imag", "power_w", "phase_rad"),
             [(direction, label, target, amplitude.real, amplitude.imag, abs(amplitude)**2, np.angle(amplitude))
              for direction, row in zip(("forward", "backward"), coefficients, strict=True)
              for label, amplitude in zip(MODE_LABELS, row, strict=True)])
        figure, axes = plt.subplots(1, 2, layout="constrained", figsize=(9, 4))
        for ax, title, offset in zip(axes, ("quasi-TE", "quasi-TM"), (0, 2), strict=True):
            pair = coefficients[0, offset:offset+2]
            limit = max(float(np.max(abs(pair))) * 1.18, 1e-8)
            ax.axhline(0, color=".8", lw=.7)
            ax.axvline(0, color=".8", lw=.7)
            for value, label, color in zip(pair, ("симметричная", "антисимметричная"), ("C0", "C1"), strict=True):
                ax.quiver(0, 0, value.real, value.imag, angles="xy", scale_units="xy", scale=1, color=color, label=label)
            ax.set(title=title, xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal", xlabel="Re(a)", ylabel="Im(a)")
            ax.legend(fontsize=8, loc="upper left")
        figure.suptitle("Прямые моды на выходе относительно фазы возбуждения")
        _save(figure, output / "output-phasors.png")
        case = result.settings
        if case["transition"] == "output":
            case.update(g_in=case["g_out"], g_out=case["g_in"])
        data = dict(map_x_um=xx, map_y_um=yy, map_z_um=z, map_e2=e2, map_s_w_m2=arrays["map_s_w_m2"],
                    ridge_center_um=centers, arc_limits_um=arrays["arc_limits_um"], window_power_w=window,
                    wall_cumulative_w=walls, wall_w_per_um=arrays["wall_w_per_um"],
                    electric=arrays["electric"], magnetic=arrays["magnetic"])
        outlet = OutputModes.from_arrays(arrays, result.modes["outgoing"])
        spatial = RadiusResult(case, data, outlet)
        write_case_figures(spatial, output)
        sections = spatial.segments()
        write_csv(output / "segment_flux.csv", sections)
        segments(sections, output)
        _four_modes_figure(outlet, output)
        metrics = {key: float(arrays[key]) for key in ("solve_s", "export_s", "elements", "dof", "mesh_min_quality",
                                                       "input_flux_w", "total_flux_w", "residual_flux_w", "input_residual_w")}
        metrics.update(window_closure_max_w=float(np.max(abs(closure))), walls_out_w=float(walls[:, -1].sum()),
                       guided_transmitted_w=float(np.sum(abs(modal[0])**2)),
                       guided_reflected_w=float(np.sum(abs(arrays["input_amplitudes"][1])**2)),
                       guided_incident_from_output_w=float(np.sum(abs(modal[1])**2)),
                       gui_max_modal_power_error_w=float(np.max(abs(abs(modal)**2-abs(arrays["gui_amplitudes"])**2))))
    write_json(output / "metrics.json", metrics)
    return metrics


def _four_modes_figure(outlet, output):
    figure, axes = plt.subplots(2, 4, layout="constrained", figsize=(13, 6), sharex=True, sharey=True)
    for row, (vectors, field) in enumerate(((outlet.basis.electric, "|E|²"), (outlet.basis.magnetic, "|H|²"))):
        scaled = _db(np.sum(abs(vectors)**2, axis=1) * abs(outlet.amplitudes[0, :, None, None])**2)
        for ax, values, label in zip(axes[row], scaled, MODE_LABELS, strict=True):
            image = ax.pcolormesh(outlet.x_um, outlet.y_um, values, shading="auto", vmin=-50, vmax=0, cmap="inferno")
            ax.set(title=f"{label} · {field}", xlim=(-3.5, 3.5), ylim=(-1.6, 1.6), aspect="equal")
        figure.colorbar(image, ax=axes[row], label="дБ от максимума среди четырёх мод")
    figure.supxlabel("x, мкм")
    figure.supylabel("y, мкм")
    figure.suptitle("Отдельные вклады четырёх прямых супермод на выходном сечении")
    _save(figure, output / "four-output-modes.png")


def _matrix_plots(folder, tin, tout):
    figure, axes = plt.subplots(2, 2, layout="constrained", figsize=(11, 8))
    _matrix_panel(figure, axes[0], tin, ARM_LABELS, MODE_LABELS, "Вход")
    _matrix_panel(figure, axes[1], tout, MODE_LABELS, ARM_LABELS, "Выход")
    _save(figure, folder / "transition-matrices.png")


def _matrix_panel(figure, axes, matrix, inputs, outputs, label):
    power, phase = axes
    p = power.imshow(abs(matrix)**2, vmin=0, vmax=1)
    phi = np.ma.masked_where(abs(matrix)**2 < .01, np.angle(matrix))
    q = phase.imshow(phi, cmap="twilight", vmin=-np.pi, vmax=np.pi)
    for ax, title in ((power, "мощность"), (phase, "фаза")):
        ax.set(title=f"{label} · {title}", xticks=range(4), xticklabels=inputs, yticks=range(4), yticklabels=outputs)
    figure.colorbar(p, ax=power, label="доля")
    figure.colorbar(q, ax=phase, label="рад")


def write_output_report(folder, response):
    arm_response = response["arm_response"]
    return_response = response["wide_return_response"]
    save_arrays(folder / "output-response.npz", response)
    _csv(folder / "output-response.csv", ("source", "destination", "real", "imag", "power", "phase_rad"),
         [(MODE_LABELS[j], ARM_LABELS[i], value.real, value.imag, abs(value)**2, np.angle(value))
          for (i, j), value in np.ndenumerate(arm_response)])
    figure, axes = plt.subplots(2, 2, layout="constrained", figsize=(11, 8))
    _matrix_panel(figure, axes[0], arm_response, MODE_LABELS, ARM_LABELS, "Измеренный отклик на выходе")
    _matrix_panel(figure, axes[1], return_response, MODE_LABELS, MODE_LABELS, "Возврат с широкого торца")
    _save(figure, folder / "output-response.png")
    write_json(folder / "output-response.json", dict(
        wide_transmitted_power_by_narrow_drive=dict(zip(MODE_LABELS, response["wide_transmitted_power"].tolist(), strict=True)),
        wide_return_power_by_narrow_drive=dict(zip(MODE_LABELS, response["wide_return_power"].tolist(), strict=True)),
        includes_response_to_wide_return=True))


def _mesh_comparison(pilot_column, fine_column):
    pilot, fine = (column.transmitted / np.linalg.norm(column.incident) for column in (pilot_column, fine_column))
    phase_delta = np.angle(fine[1] * fine[0].conj() * pilot[1].conj() * pilot[0])
    peak_delta = np.max(abs(abs(fine)**2-abs(pilot)**2))
    phase_checked = bool(np.min(abs(np.r_[pilot[:2], fine[:2]])**2) > .01)
    result = dict(mesh_max_power_delta_w=float(peak_delta), mesh_te_phase_delta_rad=float(phase_delta),
                  mesh_te_phase_comparable=phase_checked,
                  mesh_agrees=bool(peak_delta <= .02 and phase_checked and abs(phase_delta) <= .1))
    return pilot, fine, result


def mesh_check(output, pilot_column, fine_column):
    pilot, fine, result = _mesh_comparison(pilot_column, fine_column)
    figure, ax = plt.subplots(layout="constrained", figsize=(7, 4))
    ax.bar(np.arange(4)-.16, abs(pilot)**2, width=.32, label="контрольная")
    ax.bar(np.arange(4)+.16, abs(fine)**2, width=.32, label="рабочая")
    ax.set(xticks=range(4), xticklabels=MODE_LABELS, ylabel="доля мощности", title="Сходимость сетки")
    ax.legend()
    _save(figure, output / "mesh-convergence.png")
    write_json(output / "mesh-convergence.json", result)
    return result


def write_chain_report(output, chain, fields, results, columns, reciprocity):
    metrics = {name: plot_transition(output / name, result) for name, result in results.items()}
    _csv(output / "transitions.csv", ("case", *next(iter(metrics.values()))),
         [(name, *values.values()) for name, values in metrics.items()])
    l_pi, optimum = chain.l_pi_um, chain.first_cross_maximum()
    lengths = np.unique(np.r_[np.linspace(0, 2*l_pi, 1001), l_pi, optimum])
    first = np.array([chain.through(length) for length in lengths])
    repeated = np.array([chain.through(length, round_trips=True) for length in lengths])
    p = abs(first)**2
    best = int(np.argmin(abs(lengths - optimum)))
    beta = chain.beta

    mesh = mesh_check(output, columns["pilot-te"], columns["in-te"]) if "pilot-te" in columns else {}
    parity_in = np.sign([m["vector_parity"] for m in fields.modes["incoming"]])
    parity_out = np.sign([m["vector_parity"] for m in fields.modes["outgoing"]])
    independent_errors = {}
    for name in ("mirror-te", "out-te-even", "out-te-odd", "out-tm-even", "out-tm-odd"):
        measured = columns.get(name)
        if measured is None:
            continue
        transfer, reflection = ((chain.input_transmission, chain.narrow_reflection) if name == "mirror-te"
                                else (chain.output_transmission, chain.wide_reflection))
        predicted = transfer @ measured.incident + reflection @ measured.return_wave
        independent_errors[name] = float(np.max(abs(measured.transmitted - predicted)))
    readout = chain.output_arms
    wide_gram = readout.conj().T @ fields.incoming.gram @ readout
    launch_gram = chain.launch.conj().T @ fields.incoming.gram @ chain.launch
    wide_halves = half_grams(fields.incoming, fields.x)
    localization = np.einsum("mi,imn,ni->i", readout.conj(), wide_halves[[0, 1, 0, 1]], readout).real
    narrow_gram = fields.outgoing.gram
    wide_gram_error = float(np.max(abs(wide_gram - np.eye(4))))
    narrow_gram_error = float(np.max(abs(narrow_gram - np.eye(4))))
    checks = dict(l_pi_um=l_pi, first_cross_maximum_um=optimum, first_cross_te_w=float(p[best, 1, 0]),
                  first_cross_te_round_trips_w=float(abs(repeated[best, 1, 0])**2),
                  round_trip_max_power_delta_w=float(np.max(abs(p-abs(repeated)**2))),
                  independent_max_amplitude_error=independent_errors,
                  reciprocity_max_amplitude_error=float(np.max(abs(reciprocity))),
                  wide_power_orthogonality_error=wide_gram_error, narrow_power_orthogonality_error=narrow_gram_error,
                  input_launch_max_overlap=float(np.max(abs(launch_gram - np.eye(4)))),
                  output_arm_localization=dict(zip(ARM_LABELS, localization.tolist(), strict=True)),
                  peak_guided_power_w=float(np.max(p.sum(axis=1))),
                  max_window_closure_w=max(item["window_closure_max_w"] for item in metrics.values()), **mesh)
    write_json(output / "summary.json", checks)
    arms = half_grams(fields.outgoing, fields.x)
    modes_along = np.exp(-1j*lengths[:, None]*1e-6*beta)[:, :, None] * (chain.input_transmission @ chain.launch)
    arms_w = np.einsum("lmi,amn,lni->lai", modes_along.conj(), arms, modes_along).real
    tin = chain.input_transmission @ chain.launch
    tout = np.linalg.solve(readout, chain.output_transmission)
    _csv(output / "transition-amplitudes.csv", ("transition", "source", "destination", "real", "imag", "power", "phase_rad"),
         [(name, sources[j], destinations[i], value.real, value.imag, abs(value)**2, np.angle(value))
          for name, response, sources, destinations in (("input", tin, ARM_LABELS, MODE_LABELS),
                                                        ("output", tout, MODE_LABELS, ARM_LABELS))
          for (i, j), value in np.ndenumerate(response)])
    save_arrays(output / "matrices.npz", dict(length_um=lengths, beta_rad_m=beta, T_in=tin, T_out=tout,
                reflection_narrow=chain.narrow_reflection, reflection_wide=chain.wide_reflection,
                arm_basis=chain.launch, arm_readout_basis=readout, parity_wide=parity_in, parity_narrow=parity_out,
                arm_power_gram=wide_gram, narrow_power_gram=narrow_gram,
                reciprocity_residual=reciprocity, T_device=first, T_device_round_trips=repeated,
                basis_narrow_e=fields.outgoing.electric, basis_narrow_h=fields.outgoing.magnetic,
                x_m=fields.x, y_m=fields.y, arm_power_w=arms_w))
    write_straight_report(output, fields)
    _csv(output / "length-scan.csv", ("length_um", "launch", *ARM_LABELS, "outside_forward_basis_w", "cross_te_round_trips_w"),
         [(length, ARM_LABELS[j], *p[i, :, j], 1-p[i, :, j].sum(), abs(repeated[i, 1, j])**2)
          for i, length in enumerate(lengths) for j in (0, 2)])
    _matrix_plots(output, tin, tout)

    figure, axes = plt.subplots(2, 2, layout="constrained", figsize=(12, 8), sharex=True)
    for row, j in enumerate((0, 2)):
        for i, label in enumerate(ARM_LABELS):
            axes[row, 0].plot(lengths, p[:, i, j], label=label)
        axes[row, 0].plot(lengths, 1-p[:, :, j].sum(axis=1), "k:", label="1 Вт − сумма мод")
        axes[row, 1].plot(lengths, arms_w[:, 0, j], label="левое плечо")
        axes[row, 1].plot(lengths, arms_w[:, 1, j], label="правое плечо")
        axes[row, 0].set_title(f"Выход устройства · {ARM_LABELS[j]}")
        axes[row, 1].set_title(f"Поток внутри прямой пары · {ARM_LABELS[j]}")
    axes[0, 0].plot(lengths, abs(repeated[:, 1, 0])**2, "--", label="TE справа с отражениями")
    for ax in axes.flat:
        ax.axvline(l_pi, color=".7", linestyle=":", label=f"Lπ = {l_pi:.2f} мкм")
        ax.axvline(optimum, color=".4", linestyle="--", label=f"Первый максимум = {optimum:.2f} мкм")
        ax.set(xlabel="длина прямой пары, мкм", ylabel="мощность, Вт")
        ax.legend(fontsize=8)
    _save(figure, output / "length-scan.png")

    figure, ax = plt.subplots(layout="constrained", figsize=(6, 4))
    image = ax.imshow(abs(reciprocity))
    ax.set(title="Невязка взаимности", xticks=range(4), xticklabels=MODE_LABELS,
                yticks=range(4), yticklabels=MODE_LABELS)
    figure.colorbar(image, ax=ax, label="ошибка амплитуды")
    _save(figure, output / "validation.png")
