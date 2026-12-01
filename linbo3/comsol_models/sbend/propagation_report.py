"""Audit the basis conversion and reconstruct propagation in the R150 pair."""

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.signal import find_peaks

from ...artifacts import write_json
from ...coupler_chain import half_grams
from ...modal_projection import Basis, cross_z
from .chain_report import _csv, _save, plt


FAMILIES = ("TE", "TM")
DRIVES = (0, 2)
LEFT, RIGHT = "#246b92", "#bb4b62"


def _power_scan(chain, lengths, *, reflections=False):
    matrices = np.asarray([chain.through(float(z), round_trips=reflections) for z in lengths])
    return abs(matrices[:, :, DRIVES])**2


def _right_share(powers):
    return (powers[..., 1, :] + powers[..., 3, :]) / powers.sum(axis=-2)


def _first_peak(z, power, objective):
    peaks, _ = find_peaks(power, prominence=1e-4)
    if not peaks.size:
        raise ValueError("В диапазоне нет максимума передачи")
    i = peaks[0]
    return minimize_scalar(lambda x: -objective(x), bounds=(z[i-1], z[i+1]), method="bounded").x


def _first_split(chain, z, share, drive):
    crossings = np.flatnonzero((share[:-1] - .5) * (share[1:] - .5) < 0)
    if not crossings.size:
        raise ValueError("В диапазоне нет точки 50:50")
    i = crossings[0]
    return brentq(lambda length: _right_share(abs(chain.through(length)[:, DRIVES])**2)[drive] - .5,
                  z[i], z[i+1])


def pair_amplitudes(chain, distance_um):
    incident = chain.launched_modes(0)[:, DRIVES]
    factors = np.exp(-1j * np.asarray(distance_um)[:, None] * 1e-6 * chain.beta)
    return factors[:, :, None] * incident


def _pair_flux(amplitudes, grams):
    return np.einsum("zmi,amn,zni->zai", amplitudes.conj(), grams, amplitudes).real


def _max_power_gain(scattering, wide_gram, narrow_gram):
    gram = np.block([[wide_gram, np.zeros_like(wide_gram)], [np.zeros_like(narrow_gram), narrow_gram]])
    root = np.linalg.cholesky(gram).conj().T
    weighted = np.linalg.solve(root.T, (root @ scattering).T).T
    return float(np.linalg.norm(weighted, 2)**2)


def _plot_length(output, lengths, powers, round_trip, l_pi, lead, markers):
    share = _right_share(powers)
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), layout="constrained", sharex=True)
    for drive, name in enumerate(FAMILIES):
        ax = axes[0, drive]
        ax.plot(lengths, share[:, drive], color=RIGHT, label="Правая доля")
        ax.plot(lengths, 1 - share[:, drive], color=LEFT, label="Левая доля")
        ax.plot(lengths, np.sin(np.pi * (lengths + 2 * lead) / (2 * l_pi[drive]))**2,
                "--", color=".35", label="Идеальная прямая пара · вправо")
        ax.axhline(.5, linestyle=":", color=".65", linewidth=1)
        ax.set(title=f"Вход {name} слева · доли всех выходных мод", ylabel="Доля направляемой мощности")
        ax.legend(loc="lower right", fontsize=8)
        secondary = ax.secondary_xaxis("top", functions=(lambda x: x + 2 * lead, lambda x: x - 2 * lead))
        secondary.set_xlabel("Прямое расстояние между изгибами, мкм")
        ax = axes[1, drive]
        for port, color, style in ((0, LEFT, "-"), (1, RIGHT, "-"), (2, LEFT, ":"), (3, RIGHT, ":")):
            family = FAMILIES[port // 2]
            side = ("слева", "справа")[port % 2]
            ax.plot(lengths, powers[:, port, drive], color=color, linestyle=style,
                    label=f"{family} {side}")
        ax.plot(lengths, powers[:, :, drive].sum(axis=1), color="#20252f", linestyle="--", label="Сумма мод")
        ax.axhline(1, color=".55", linewidth=1, label="Входные 1 Вт")
        ax.set(title=f"Вход {name} слева · абсолютные мощности", xlabel="Отдельная вставка, мкм",
               ylabel="Мощность, Вт")
        ax.legend(loc="lower right", ncols=2, fontsize=8)
        for plot in axes[:, drive]:
            for value in markers:
                plot.axvline(value, linewidth=.75, color=".55", alpha=.55)
            plot.set_xlim(lengths[0], lengths[-1])
    fig.suptitle("R150 · передача через оба S-каплера")
    _save(fig, output / "transfer-vs-length.png")
    _csv(output / "transfer-vs-length.csv",
         ("insert_um", "between_bends_um", "input", "te_left_w", "te_right_w",
          "tm_left_w", "tm_right_w", "right_fraction", "total_w", "total_with_reflections_w"),
         [(length, length + 2 * lead, family, *powers[i, :, drive], share[i, drive],
           powers[i, :, drive].sum(), round_trip[i, :, drive].sum())
          for i, length in enumerate(lengths) for drive, family in enumerate(FAMILIES)])


def _plot_inside(output, chain, lead, cases, basis, x, y):
    halves = half_grams(basis, x)
    total_gram = basis.gram
    fig, axes = plt.subplots(2, len(cases), figsize=(18, 7.5), layout="constrained", sharey=True)
    rows = []
    for col, (title, insert) in enumerate(cases):
        position = np.unique(np.r_[np.linspace(0, insert + 2 * lead, 601), lead, insert + lead])
        amplitudes = pair_amplitudes(chain, position)
        flux = _pair_flux(amplitudes, halves)
        expected = _pair_flux(amplitudes, total_gram[None])[:, 0]
        np.testing.assert_allclose(flux.sum(axis=1), expected, atol=1e-11)
        modal = abs(amplitudes)**2
        for drive, label in enumerate(FAMILIES):
            ax = axes[drive, col]
            ax.axvspan(0, lead, color=".87")
            ax.axvspan(lead + insert, position[-1], color=".87")
            ax.plot(position, flux[:, 0, drive], color=LEFT, label="Поток слева")
            ax.plot(position, flux[:, 1, drive], color=RIGHT, label="Поток справа")
            ax.plot(position, modal[:, 2*drive, drive], "--", color="#6d647a", label=f"{label} even")
            ax.plot(position, modal[:, 2*drive+1, drive], ":", color="#6d647a", label=f"{label} odd")
            ax.set(title=f"{title} · вход {label}", xlabel="z от конца входного изгиба, мкм",
                   xlim=(0, position[-1]))
            if col == 0:
                ax.set_ylabel("Мощность, Вт")
                ax.legend(fontsize=8, loc="best")
            rows.extend((title, label, insert, z, left, right, *mods, phase)
                        for z, left, right, mods, phase in zip(position, *flux[:, :, drive].T,
                            modal[:, :, drive], np.unwrap(np.angle(
                                amplitudes[:, 2*drive+1, drive] * amplitudes[:, 2*drive, drive].conj())), strict=True))
    fig.suptitle("Перекачка внутри прямой пары · серым отмечены узкие подводы S-каплеров")
    _save(fig, output / "inside-pair.png")
    _csv(output / "inside-pair.csv", ("point", "input", "insert_um", "z_from_bend_um", "left_w",
         "right_w", "te_even_w", "te_odd_w", "tm_even_w", "tm_odd_w", "odd_minus_even_rad"), rows)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.7), layout="constrained", sharey=True)
    e, h = basis.electric, basis.magnetic
    # Keep cross terms at every x and integrate only y. Unit is W per µm in x.
    kernel = .5 * cross_z(e[:, None], h[None].conj()).sum(axis=2) * (y[1] - y[0]) * 1e-6
    profiles = []
    for drive, (_, insert) in enumerate(cases[-2:]):
        z = np.linspace(0, insert + 2 * lead, 601)
        a = pair_amplitudes(chain, z)[:, :, drive]
        flux = np.einsum("zm,mnx,zn->zx", a, kernel, a.conj()).real
        np.testing.assert_allclose(flux.sum(axis=1) * (x[1] - x[0]) * 1e6,
                                   _pair_flux(a[:, :, None], total_gram[None])[:, 0, 0], atol=1e-11)
        profiles.append((z, insert, flux))
    maximum = max(flux.max() for _, _, flux in profiles)
    for drive, (ax, (z, insert, flux)) in enumerate(zip(axes, profiles, strict=True)):
        image = ax.pcolormesh(z, x * 1e6, flux.T, shading="auto", cmap="magma", vmin=0, vmax=maximum)
        for edge in (lead, lead + insert):
            ax.axvline(edge, color="#eaeaea", linestyle=":", linewidth=1)
        ax.axhline(0, color="#eaeaea", linestyle=":", linewidth=.8)
        ax.set(title=f"{FAMILIES[drive]} слева · прямой участок {z[-1]:.2f} мкм",
               xlabel="z от конца входного изгиба, мкм", ylim=(-2.2, 2.2))
    axes[0].set_ylabel("x, мкм · слева внизу, справа вверху")
    fig.colorbar(image, ax=axes, label="Продольный поток, интегрированный по y, Вт/мкм")
    fig.suptitle("Как поток смещается между гребнями · поле восстановлено из четырёх 2D-супермод")
    _save(fig, output / "pair-flux-map.png")


def write_propagation_report(output, chain, fields, results, summary, lead, reciprocity):
    basis, x, y = fields.outgoing, fields.x, fields.y
    l_pi = np.pi / abs((chain.beta[::2] - chain.beta[1::2]).real) * 1e6
    shifted = chain.with_equal_inner_leads(lead)
    lengths = np.linspace(0, 2 * max(l_pi) - 2 * lead, 2101)
    powers = _power_scan(shifted, lengths)
    reflections = _power_scan(shifted, lengths, reflections=True)
    share = _right_share(powers)
    solve = lambda length: abs(shifted.through(length)[:, DRIVES])**2
    selected = [(f"{name} 50:50", _first_split(shifted, lengths, share[:, drive], drive))
                for drive, name in enumerate(FAMILIES)]
    selected += [(f"Максимум {name}", _first_peak(lengths, powers[:, 2*drive+1, drive],
                  lambda length, drive=drive: solve(length)[2*drive+1, drive]))
                 for drive, name in enumerate(FAMILIES)]
    markers = [length for _, length in selected]
    errors = [np.max(abs(shifted.through(length, round_trips=flag) -
                        chain.through(length+2*lead, round_trips=flag)))
              for length in (0., *markers, float(lengths[-1])) for flag in (False, True)]
    _plot_length(output, lengths, powers, reflections, l_pi, lead, markers)
    _plot_inside(output, chain, lead, selected, basis, x, y)

    checks = []
    for name, result in results.items():
        reverse = name.startswith("out-")
        input_basis, output_basis = (fields.outgoing, fields.incoming) if reverse else (fields.incoming, fields.outgoing)
        with result.open_arrays() as arrays:
            in_amp, in_power, _ = input_basis.project(arrays["electric"][0], arrays["magnetic"][0])
            out_amp, out_power, residual = output_basis.project(arrays["electric"][1], arrays["magnetic"][1])
            checks.append(dict(case=name, sample_z_um=arrays["z_um"].tolist(),
                reference_z_um=arrays["reference_z_um"].tolist(), input_w=in_power, output_w=out_power,
                output_minus_input_w=out_power - in_power, residual_projection_w=residual,
                saved_amplitude_error=float(max(np.max(abs(in_amp-arrays["input_amplitudes"])),
                                                np.max(abs(out_amp-arrays["amplitudes"])))),
                gui_power_error_w=float(np.max(abs(abs(out_amp)**2-abs(arrays["gui_amplitudes"])**2)))))
    points = []
    halves = half_grams(basis, x)
    for title, length in selected:
        p = solve(length)
        fractions = _right_share(p)
        coordinates = [0, lead, lead+length, length+2*lead]
        flux = _pair_flux(pair_amplitudes(chain, coordinates), halves)
        inside_right = flux[:, 1, :] / flux.sum(axis=1)
        points.append(dict(point=title, insert_um=float(length), between_bends_um=float(length + 2*lead),
                           right_fraction_te=float(fractions[0]), right_fraction_tm=float(fractions[1]),
                           left_te_in_w=p[:, 0].tolist(), left_tm_in_w=p[:, 1].tolist(),
                           straight_sample_z_um=coordinates, right_fraction_inside=inside_right.tolist()))
    scattering = np.block([[chain.wide_reflection, chain.output_transmission],
                           [chain.input_transmission, chain.narrow_reflection]])
    metrics = dict(lead_um=lead, l_pi_um=l_pi.tolist(), max_reference_shift_error=float(max(errors)),
                   max_round_trip_power_delta_w=float(np.max(abs(reflections-powers))),
                   max_reciprocity_amplitude_error=float(np.max(abs(reciprocity))), operating_points=points,
                   max_weighted_scattering_power_gain=_max_power_gain(scattering, fields.incoming.gram, basis.gram),
                   raw_field_checks=checks)
    write_json(output / "audit.json", metrics)
    keys = ("point", "insert_um", "between_bends_um", "right_fraction_te", "right_fraction_tm")
    _csv(output / "operating-points.csv", keys, [[point[key] for key in keys] for point in points])
    _write_report(output, metrics, summary)


def _write_report(output, audit, summary):
    lead = audit["lead_um"]
    te_pi, tm_pi = audit["l_pi_um"]
    points = []
    for item in audit["operating_points"]:
        points.append(
            f"- **{item['point']}** · вставка {item['insert_um']:.2f} мкм, между изгибами "
            f"{item['between_bends_um']:.2f} мкм. Доля справа при входе TE — "
            f"{100 * item['right_fraction_te']:.1f}%, при входе TM — "
            f"{100 * item['right_fraction_tm']:.1f}%."
        )
    operating_points = "\n".join(points)
    inside = "\n".join(
        f"- **{point['point']}** · внутри пары справа при входе TE "
        f"{100 * point['right_fraction_inside'][0][0]:.1f}% сразу после изгиба и "
        f"{100 * point['right_fraction_inside'][-1][0]:.1f}% перед вторым изгибом. "
        f"При входе TM — {100 * point['right_fraction_inside'][0][1]:.1f}% и "
        f"{100 * point['right_fraction_inside'][-1][1]:.1f}% соответственно."
        for point in audit["operating_points"]
    )
    checks = "\n".join(
        f"- **{item['case']}** · входное сечение {item['input_w']:.4f} Вт, выходное "
        f"{item['output_w']:.4f} Вт, разность {item['output_minus_input_w']:+.4f} Вт. "
        f"Остаток проекции на выходе {item['residual_projection_w']:+.4f} Вт, "
        f"максимальное расхождение модовой мощности с COMSOL {item['gui_power_error_w']:.4f} Вт."
        for item in audit["raw_field_checks"]
    )
    reprojection = max(item["saved_amplitude_error"] for item in audit["raw_field_checks"])
    sample_in = next(item for item in audit["raw_field_checks"] if item["case"] == "in-te")
    sample_out = next(item for item in audit["raw_field_checks"] if item["case"] == "out-te")
    mirror_error = summary.get("independent_max_amplitude_error", {}).get("mirror-te")
    mirror = f"Правый TE расходится с зеркальным предсказанием на {mirror_error:.3f} по амплитуде." if mirror_error is not None else ""
    mesh = (f"В контрольном левом TE при смене сетки модовая мощность изменилась максимум на "
            f"{100*summary['mesh_max_power_delta_w']:.2f} п.п., а относительная фаза — "
            f"на {abs(summary['mesh_te_phase_delta_rad']):.4f} рад."
            if "mesh_max_power_delta_w" in summary else "")
    text = fr"""# Как устроена перекачка в BS R150

## От одиночных мод к парным и обратно

При 1550 нм устройство моделируется как два 3D S‑каплера и одна однородная прямая пара. На широких концах используются четыре канала — quasi‑TE и quasi‑TM в левом и правом плечах. Профиль входа берётся из 2D‑моды изолированного плеча и раскладывается по супермодам широкого порта. На выходе широкая пара преобразуется в локализованные профили, ортонормированные по потоку. Поэтому мощности выходных каналов складываются.

В узкой паре базис состоит из TE even, TE odd, TM even и TM odd. Чётность определяется отражением векторных полей \(E,H\). Например, для TE симметричная **векторная** мода имеет противоположные знаки доминирующей компоненты в двух плечах. Названия even/odd далее относятся к векторной чётности.

Первый S‑каплер переводит вход \(u\) в амплитуды супермод \(a(0)=T_\mathrm{{in}}u\). В прямом участке \(a_j(z)=a_j(0)\exp(-i\beta_j z)\), где \(\beta_j=2\pi n_{{\mathrm{{eff}},j}}/\lambda\) получено из 2D‑задачи той же пары с зазором 0,9 мкм. Второй S‑каплер выполняет измеренный обратный перевод в базис локализованных выходных мод. Первый проход описывается \(u_\mathrm{{out}}=T_\mathrm{{out}}D(L)T_\mathrm{{in}}u\). Отдельно проверены повторные отражения при продольной зеркальности переходов. Максимальное изменение мощности отдельного канала на новом скане составило {audit["max_round_trip_power_delta_w"]:.4f} Вт.

Обе матрицы оценены по комплексным полям \(E,H\). Входной переход рассчитан с левыми TE и TM. Правые столбцы восстанавливаются поперечным отражением, отдельный запуск справа проверяет это допущение. Обратный переход возбуждался двумя когерентными супермодами одной поляризации. Разделение по векторной чётности восстанавливает отклики even и odd. Комплексные волны, измеренные в обоих направлениях, учитываются при подгонке. Сохранённая 2D‑пара здесь задаёт фазы прямого участка, а 3D‑данные переходов задают запуск и чтение супермод.

## Какие прямые участки входят в длину

В старой сводке \(L\) измерялось **между концами изгибов**. Для представления каждого каплера с коротким прямым участком оставляем **{lead:g} мкм узкой пары в каждом каплере**. Тогда \(L=\ell+{2*lead:g}\) мкм, где \(\ell\) — длина отдельно добавляемой вставки. Широкие подводы уже входят во внешние матрицы. На новом скане нижняя ось показывает \(\ell\), верхняя — \(L\). При \(\ell=0\) две короткие узкие прямые всё ещё присутствуют.

В сохранённом входном расчёте плоскости съёма находятся на \(z={sample_in["sample_z_um"][0]:.3f}\) и \(z={sample_in["sample_z_um"][1]:.3f}\) мкм. В старой сборке амплитуды перенесены на \(z={sample_in["reference_z_um"][0]:.3f}\) и \(z={sample_in["reference_z_um"][1]:.3f}\) мкм. Для обратного перехода опорные плоскости находятся на \(z={sample_out["reference_z_um"][0]:.3f}\) и \(z={sample_out["reference_z_um"][1]:.3f}\) мкм в его собственной координате. При соглашении \(e^{{+i\omega t}}\) волна вдоль \(+z\) переносится множителем \(e^{{-i\beta\Delta z}}\), волна вдоль \(-z\) — \(e^{{+i\beta\Delta z}}\).

В новой разбивке на узком порте добавляется \(D({lead:g}\,\mu\mathrm{{m}})\) слева к \(T_\mathrm{{in}}\) и справа к \(T_\mathrm{{out}}\). Внутреннее отражение переносится как \(D R D\). Сравнение двух вариантов при одинаковой полной длине дало максимальное расхождение {audit["max_reference_shift_error"]:.2e} по комплексной амплитуде, с отражениями и без. Это проверка подсчёта фазы подводов.

## Передача в зависимости от длины

Для идеального запуска в одно плечо поперечный профиль образует сбалансированную смесь even и odd. Правое плечо получает \(\sin^2(\Delta\beta L/2)\), а при \(L_\pi=\pi/|\mathrm{{Re}}(\Delta\beta)|\) перекачка полная. Для прямой пары \(L_\pi\) равна **{te_pi:.2f} мкм для TE** и **{tm_pi:.2f} мкм для TM**. Полный период возврата в исходное плечо составляет \(2L_\pi\). Переходы добавляют относительные фазы и меняют веса even/odd, поэтому максимум всей связки сдвинут. [Измерение биений супермод](https://opg.optica.org/ol/abstract.cfm?uri=ol-21-15-1189)

![Передача TE и TM по длине](transfer-vs-length.png)

Сплошные кривые сверху нормированы на сумму четырёх направляемых выходных каналов. Это доли между плечами. Снизу показаны исходные мощности относительно поданного 1 Вт. Отмеченные точки найдены по первому проходу. Для максимумов отслеживается канал своей поляризации в правом плече. Для 50:50 используются обе поляризации на каждом плече.

{operating_points}

## Что происходит внутри пары

![Перекачка вдоль прямой пары для трёх выбранных длин](inside-pair.png)

Серые полосы — короткие прямые участки, входящие в S‑каплеры. Между ними находится добавляемая вставка. Вдоль каждой линии меняется относительная фаза even/odd. Собственные моды в однородном участке распространяются независимо, поэтому их модовые мощности почти постоянны. Мощности левого и правого плеча меняются из-за интерференционных членов в потоке Пойнтинга. График построен с возбуждением, полученным из входного 3D-перехода, и для каждого сечения показывает интеграл полного восстановленного \(S_z\) отдельно по \(x<0\) и \(x\ge0\). Это мощность внутри узкой пары до преобразования вторым S‑каплером.

{inside}

![Карта потока от одного гребня к другому](pair-flux-map.png)

Каждая карта показывает \(S_z(x,z)\), интегрированный по вертикальной координате. При запуске TE и TM характерный масштаб перекачки разный. Связь между поляризациями в расчёте появляется в матрицах 3D‑переходов. Диагональное распространение само по себе её не создаёт.

## Что подтверждено и где ограничение

Повторная проекция сохранённых \(E,H\) воспроизвела комплексные амплитуды с максимальной разностью {reprojection:.2e}. Интегралы по двум половинам и карта потока дают тот же суммарный поток, что и матрица перекрытий четырёх мод. Для абсолютных мощностей остаётся существенная невязка. Ниже приведены измеренные сеточные сечения. Остаток проекции и разность полных потоков — разные проверки.

{checks}

Невязка взаимности составляет {audit["max_reciprocity_amplitude_error"]:.3f} по комплексной амплитуде. {mirror} {mesh} В отдельных точках суммарная направляемая мощность превосходит 1 Вт. Это численный дисбаланс, поэтому для решения о геометрии доли и длины предварительны, а абсолютные потери в дБ по этим данным не определяются. [Взаимность в волноводном модовом базисе](https://arxiv.org/abs/1301.2458)

Модель связывает переходы через четыре направляемые моды. При очень короткой вставке в физически соединённой геометрии возможен дополнительный вклад затухающих и излучательных полей. Его можно оценить по нескольким продольным сечениям и одним независимым 3D‑расчётом всей сборки в выбранной точке. Новых 3D‑решений для этой проверки не выполнялось.

Дополнительная проверка пассивности использует матрицу перекрытий потока. Максимальное отношение выходной направляемой мощности ко входной в восстановленной матрице рассеяния равно {audit["max_weighted_scattering_power_gain"]:.3f}. Пассивный переход требует значения не больше единицы.

[Точки на графиках](operating-points.csv) · [Скан передачи](transfer-vs-length.csv) · [Перекачка вдоль пары](inside-pair.csv) · [Диагностика](audit.json)
"""
    (output / "README.md").write_text(text, encoding="utf-8")
