"""Transfer through the complete R150 splitter from its assembled matrices."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks

from ...artifacts import read_json, save_arrays
from ...coupler_chain import Chain
from .chain_report import _csv, _save, plt


PORTS = ("TE слева", "TE справа", "TM слева", "TM справа")
COLORS = ("#156994", "#2d99c3", "#9d3e6f", "#dc779d")


def _read_chain(path):
    with np.load(path) as arrays:
        data = {key: arrays[key] for key in ("arm_basis", "arm_readout_basis", "arm_power_gram",
                "beta_rad_m", "T_in", "T_out", "reflection_narrow", "reflection_wide")}
        if "reference_length_um" in arrays:
            data.update(reference_length_um=arrays["reference_length_um"],
                        reference_transfer=arrays["reference_transfer"])
        else:
            lengths = arrays["length_um"]
            index = len(lengths) // 2
            data.update(reference_length_um=lengths[index],
                        reference_transfer=arrays["T_device_round_trips"][index])
    launch, readout = data["arm_basis"], data["arm_readout_basis"]
    chain = Chain(
        data["beta_rad_m"], launch, np.linalg.solve(launch.T, data["T_in"].T).T,
        readout @ data["T_out"], data["reflection_narrow"], data["reflection_wide"],
        readout=readout,
    )
    if not np.allclose(chain.through(float(data["reference_length_um"]), round_trips=True),
                       data["reference_transfer"], atol=1e-12):
        raise ValueError("Передача, восстановленная из матриц, расходится с сохранённой кривой BS")
    input_vectors = np.linalg.solve(readout, launch)[:, [0, 2]]
    gram = input_vectors.conj().T @ data["arm_power_gram"] @ input_vectors
    return chain, gram, data


def _mix(transfer, phases, gram):
    """Equal field weights in the two input modes, scaled to 1 W total."""
    drives = np.stack((np.ones_like(phases), np.exp(1j * phases)), axis=-1)
    input_power = np.einsum("pi,ij,pj->p", drives.conj(), gram, drives).real
    return abs(np.einsum("...ci,pi->...pc", transfer, drives))**2 / input_power[:, None]


def write_bs_report(source, output, portable):
    summary = read_json(source / "summary.json")
    full_archive = source / "matrices.npz"
    chain, gram, matrices = _read_chain(full_archive if full_archive.is_file() else portable)
    save_arrays(output / "transfer-matrices.npz", matrices)
    te_length = summary["first_cross_maximum_um"]
    tm_beat = np.pi / abs((chain.beta[2] - chain.beta[3]).real) * 1e6
    lengths = np.unique(np.r_[np.linspace(0, 2 * tm_beat, 1201), te_length])
    transfer = np.asarray([chain.through(length, round_trips=True) for length in lengths])[:, :, [0, 2]]
    single = abs(transfer)**2
    tm_curve = np.asarray([abs(chain.through(length)[3, 2])**2 for length in lengths])
    peaks, _ = find_peaks(tm_curve, prominence=1e-4)
    if not peaks.size:
        raise ValueError("В сканируемом диапазоне нет разрешимого максимума передачи TM")
    first = peaks[0]
    tm_peak = minimize_scalar(
        lambda length: -abs(chain.through(length)[3, 2])**2,
        bounds=(lengths[first - 1], lengths[first + 1]), method="bounded",
    )
    index = np.searchsorted(lengths, te_length)
    phases = np.linspace(-np.pi, np.pi, 721)
    mixed = _mix(transfer[index], phases, gram)
    same_phase = _mix(transfer, np.array([0.]), gram)[:, 0]
    incoherent = single.mean(axis=-1)
    right = (1, 3)

    fig, axes = plt.subplots(1, 2, layout="constrained", figsize=(12, 4.4), sharey=True)
    for drive, (ax, label) in enumerate(zip(axes, ("quasi-TE слева", "quasi-TM слева"), strict=True)):
        for port, color, curve in zip(PORTS, COLORS, single[:, :, drive].T, strict=True):
            ax.plot(lengths, curve, color=color, label=port)
        ax.plot(lengths, single[:, :, drive].sum(axis=1), color="#25252b", linestyle="--", label="Сумма мод")
        ax.axhline(1, color=".7", lw=1)
        ax.axvline(te_length, color=".45", linestyle=":", label=f"Длина TE: {te_length:.2f} мкм")
        ax.set(title=label, xlabel="Длина прямой пары, мкм", ylabel="Выходная мощность, Вт")
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("Весь BS R150 · два S-перехода и прямая пара")
    _save(fig, output / "bs-transfer.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for port, color, curve in zip(PORTS, COLORS, same_phase.T, strict=True):
        axes[0].plot(lengths, curve, color=color, label=port)
    axes[0].plot(lengths, same_phase[:, right].sum(axis=1), color="#25252b", label="Сумма справа")
    axes[0].plot(lengths, incoherent[:, right].sum(axis=1), "--", color="#6e6e74", label="Сумма справа без общей фазы")
    axes[0].axvline(te_length, color=".45", linestyle=":")
    axes[0].set(title="TE + TM при одинаковой входной фазе", xlabel="Длина прямой пары, мкм")
    for port, color, curve in zip(PORTS, COLORS, mixed.T, strict=True):
        axes[1].plot(phases / np.pi, curve, color=color, label=port)
    axes[1].plot(phases / np.pi, mixed[:, right].sum(axis=1), color="#25252b", label="Сумма справа")
    axes[1].axhline(incoherent[index, list(right)].sum(), color="#6e6e74", linestyle="--", label="Сумма справа без общей фазы")
    axes[1].set(title=f"Влияние фазы TE/TM при {te_length:.2f} мкм", xlabel="Фаза TM относительно TE, в долях π")
    for ax in axes:
        ax.set(ylabel="Выходная мощность, Вт")
        ax.legend(fontsize=8, loc="best")
    fig.suptitle("Одновременная подача TE и TM · 1 Вт суммарно")
    _save(fig, output / "bs-te-tm.png")

    cases = (("TE слева", single[index, :, 0]), ("TM слева", single[index, :, 1]),
             ("TE + TM, фаза 0", same_phase[index]), ("TE + TM, без общей фазы", incoherent[index]))
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    bottom = np.zeros(len(cases))
    for port, color, power in zip(PORTS, COLORS, np.array([item[1] for item in cases]).T, strict=True):
        ax.bar([item[0] for item in cases], power, bottom=bottom, color=color, label=port)
        bottom += power
    ax.axhline(1, color=".3", linestyle="--", label="Входные 1 Вт")
    ax.set(title=f"Распределение мощности при {te_length:.2f} мкм", ylabel="Выходная мощность, Вт")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncols=5, fontsize=8)
    _save(fig, output / "bs-operating-point.png")

    _csv(output / "bs-operating-point.csv", ("input", *PORTS, "left_w", "right_w", "total_w"),
         [(name, *power, sum(power[[0, 2]]), sum(power[list(right)]), sum(power)) for name, power in cases])
    _csv(output / "bs-length-scan.csv", ("length_um", *[
        f"{drive} · {port}" for drive in ("TE", "TM", "TE+TM phase=0", "TE+TM incoherent") for port in PORTS]),
        [(length, *p.T.flatten(), *mix, *avg) for length, p, mix, avg in
         zip(lengths, single, same_phase, incoherent, strict=True)])
    _csv(output / "bs-phase-scan.csv", ("relative_phase_rad", *PORTS, "right_w", "total_w"),
         [(phase, *power, sum(power[list(right)]), sum(power))
          for phase, power in zip(phases, mixed, strict=True)])

    te, tm, together, average = [item[1] for item in cases]
    phase_right = mixed[:, right].sum(axis=1)
    mirror_error = summary["independent_max_amplitude_error"].get("mirror-te")
    mirror_note = (f"Расхождение зеркальной проверки — {mirror_error:.3f} по комплексной амплитуде. "
                   if mirror_error is not None else "")
    text = f"""# Передача через весь BS R150

В расчёт входят входной S-переход **4 → 0,9 мкм**, прямая пара с зазором 0,9 мкм и выходной S-переход **0,9 → 4 мкм**. Радиусы изгибов 150 мкм, длина волны 1550 нм. Каждый переход посчитан в 3D COMSOL. Комплексные амплитуды сведены в Python через фазовый набег четырёх мод прямой пары с учётом повторных отражений. Сканирование длины выполнено по готовым матрицам.

![Передача TE и TM через всё устройство](bs-transfer.png)

## Что выходит при длине {te_length:.2f} мкм

Длина выбрана по первому максимуму правого TE. Для идеальной прямой пары без переходов длина TE-перекачки составляет {chain.l_pi_um:.2f} мкм. Для TM первый максимум справа приходится примерно на {tm_peak.x:.2f} мкм. Обе длины найдены по кривым первого прохода, чтобы мелкие колебания от повторных отражений не смещали поиск максимума.

- **Только TE слева, 1 Вт.** Правый TE имеет мощность {te[1]:.3f} Вт, левый TE — {te[0]:.3f} Вт. Суммарная мощность в четырёх выходных модах — {te.sum():.3f} Вт.
- **Только TM слева, 1 Вт.** TM распределяется между левым и правым плечом с мощностями {tm[2]:.3f} и {tm[3]:.3f} Вт. Сумма четырёх мод — {tm.sum():.3f} Вт.
- **TE и TM одновременно.** Обе моды подаются слева с равными весами по мощности и суммарным входом 1 Вт. При одинаковой фазе слева выходит {together[[0, 2]].sum():.3f} Вт, справа — {together[list(right)].sum():.3f} Вт. Без фиксированной общей фазы средние мощности составляют {average[[0, 2]].sum():.3f} и {average[list(right)].sum():.3f} Вт. При изменении относительной фазы выход справа меняется от {phase_right.min():.3f} до {phase_right.max():.3f} Вт. Фаза влияет на мощность, потому что вклады двух возбуждений попадают в одни и те же выходные моды.

![Мощности в четырёх выходных модах](bs-operating-point.png)

![Совместная передача и зависимость от относительной фазы](bs-te-tm.png)

## Точность

При выбранной длине TE выходит преимущественно справа, а TM остаётся в обоих плечах. Абсолютные мощности предварительны. В нескольких точках сумма выходных мощностей превышает входные 1 Вт. {mirror_note}Невязка взаимности — {summary["reciprocity_max_amplitude_error"]:.3f}, расхождение сеток по модовой мощности — {100 * summary["mesh_max_power_delta_w"]:.2f} п.п. при цели 2 п.п. Значения оставлены в исходном виде, включая превышения 1 Вт. Потери в дБ по этим данным не оцениваются.

[Мощности в рабочей точке](bs-operating-point.csv) · [Сканирование длины](bs-length-scan.csv) · [Сканирование фазы](bs-phase-scan.csv) · [Комплексные матрицы сборки](transfer-matrices.npz)
"""
    (output / "README.md").write_text(text, encoding="utf-8")
