"""Screen operating regimes of the measured R150 cascade."""

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from ...modal_projection import Basis
from ...coupler_chain import half_grams
from .bs_report import _read_chain
from .chain_report import _csv, _save, plt
from .propagation_report import DRIVES, FAMILIES, LEFT, RIGHT, _pair_flux, pair_amplitudes
from .spatial import centerlines


PORTS = ("TE слева", "TE справа", "TM слева", "TM справа")


def fraction_bounds(transfer):
    gram = transfer.conj().swapaxes(-2, -1) @ transfer
    right = transfer[..., [1, 3], :]
    right_gram = right.conj().swapaxes(-2, -1) @ right
    values, vectors = np.linalg.eigh(gram)
    inverse = (vectors / np.sqrt(values)[..., None, :]) @ vectors.conj().swapaxes(-2, -1)
    return np.linalg.eigvalsh(inverse @ right_gram @ inverse)


def _observables(transfer):
    power = abs(transfer)**2
    channel = power / power.sum(axis=-2, keepdims=True)
    return power, channel, channel[..., [1, 3], :].sum(axis=-2)


def _best(z, objective):
    i = int(objective(z).argmin())
    if i == 0 or i == len(z) - 1:
        return float(z[i])
    return float(minimize_scalar(objective, bounds=(z[i-1], z[i+1]), method="bounded").x)


def _first_half(z, evaluate, drive):
    values = _observables(evaluate(z))[2][:, drive]
    i = np.flatnonzero((values[:-1] - .5) * (values[1:] - .5) < 0)[0]
    return brentq(lambda length: _observables(evaluate(length))[2][drive] - .5, z[i], z[i+1])


def _geometry(output, geometry, width, arc_points):
    wide, narrow, _, _, outside, inner = geometry
    _, bend = centerlines(np.array([0]), geometry)
    end = bend[-1]
    full_cap = end + inner
    fig, axes = plt.subplots(len(arc_points), 1, figsize=(12.5, 2.45 * len(arc_points)), layout="constrained")
    for ax, (title, arc) in zip(axes, arc_points, strict=True):
        insert = arc - 2*inner
        total = 2*end+arc
        z = np.linspace(0, total, 1801)
        centers = centerlines(np.minimum(z, total-z), geometry)[0]
        for side, color in ((-1, LEFT), (1, RIGHT)):
            ax.fill_between(z, side*centers-width/2, side*centers+width/2, color=color)
        for start, finish in ((0, outside), (end, full_cap), (total-full_cap, total-end), (total-outside, total)):
            ax.axvspan(start, finish, color=".7", alpha=.28)
        ax.axvspan(full_cap, total-full_cap, color="#eae1ca", alpha=.65)
        ax.set(title=f"{title} · вставка {insert:.2f} мкм · между изгибами {arc:.2f} мкм · общая длина {total:.2f} мкм",
               ylabel="x, мкм", xlabel="Продольная координата, мкм", xlim=(0, total))
        ax.set_yticks([-2, 0, 2])
    fig.suptitle(f"Два зеркальных S-каплера · зазоры {wide:g} → {narrow:g} → {wide:g} мкм\n"
                 "Серый · прямые подводы, бежевый · вставка, поперечный масштаб увеличен")
    _save(fig, output / "geometry.png")


def _regime_plot(output, slug, title, arc, evaluate, halves, chain, lead, kind):
    lengths = np.linspace(max(2 * lead, arc - 12), arc + 12, 501)
    power, channels, right = _observables(evaluate(lengths))
    selected, selected_channels, _ = _observables(evaluate(arc))
    z = np.linspace(0, arc, max(501, int(arc * 9)))
    amplitude = pair_amplitudes(chain, z)
    local = _pair_flux(amplitude, halves)
    fraction = local / local.sum(axis=1, keepdims=True)
    fig, axes = plt.subplots(2, 2, layout="constrained", figsize=(12, 7.7))
    for drive, label in enumerate(FAMILIES):
        ax = axes[0, 0]
        ax.plot(lengths - 2*lead, right[:, drive], color=(LEFT, RIGHT)[drive], label=f"{label} справа")
        ax = axes[0, 1]
        ax.bar(np.arange(4) + (drive-.5)*.33, selected_channels[:, drive], width=.31,
               color=(LEFT, RIGHT)[drive], label=f"Вход {label}")
        ax = axes[1, drive]
        for start, finish in ((0, lead), (arc-lead, arc)):
            ax.axvspan(start, finish, color=".86")
        ax.plot(z, fraction[:, 0, drive], color=LEFT, label="Левое плечо")
        ax.plot(z, fraction[:, 1, drive], color=RIGHT, label="Правое плечо")
        ax.axhline(.5, linestyle=":", color=".65", linewidth=1)
        ax.set(title=f"Перекачка внутри пары · вход {label}", xlabel="Расстояние от конца первого изгиба, мкм",
               ylabel="Доля локального направляемого потока", xlim=(0, arc), ylim=(-.025, 1.025))
        ax.legend(fontsize=8, loc="best")
    ax = axes[0, 0]
    if kind == "bs":
        bounds = fraction_bounds(evaluate(lengths))
        ax.fill_between(lengths - 2*lead, bounds[:, 0], bounds[:, 1], alpha=.18, color=".25",
                        label="Любая когерентная смесь")
    ax.axhline(.5, linestyle=":", color=".55")
    ax.axvline(arc - 2*lead, linestyle="--", color=".35")
    ax.set(title="Доли по плечам около выбранной длины", xlabel="Вставка, мкм",
           ylabel="Доля всех мод справа", ylim=(-.025, 1.025))
    ax.legend(fontsize=8, loc="best")
    axes[0, 1].set(title="Выходные каналы при выбранной длине", xticks=range(4), xticklabels=PORTS,
                   ylabel="Доля выходного направляемого потока", ylim=(0, 1.05))
    axes[0, 1].legend(fontsize=8)
    fig.suptitle(f"{title} · вставка {arc-2*lead:.2f} мкм · между изгибами {arc:.2f} мкм")
    _save(fig, output / f"{slug}.png")
    _csv(output / f"{slug}-inside.csv", ("z_from_bend_um", "input", "left_fraction", "right_fraction",
         "left_w", "right_w", "te_even_w", "te_odd_w", "tm_even_w", "tm_odd_w"),
         ((at, label, *fraction[i, :, drive], *local[i, :, drive], *abs(amplitude[i, :, drive])**2)
          for i, at in enumerate(z) for drive, label in enumerate(FAMILIES)))
    _csv(output / f"{slug}-length.csv", ("insert_um", "between_bends_um", "input", *PORTS, "total_w"),
         ((length-2*lead, length, label, *channels[i, :, drive], power[i, :, drive].sum())
          for i, length in enumerate(lengths) for drive, label in enumerate(FAMILIES)))
    return selected, fraction[-1]


def _scan_plots(output, lengths, evaluate, cases, lead):
    p, channels, right = _observables(evaluate(lengths))
    bounds = fraction_bounds(evaluate(lengths))
    insert = lengths - 2*lead
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), layout="constrained", sharex=True)
    ax = axes[0]
    ax.fill_between(insert, bounds[:, 0], bounds[:, 1], color=".3", alpha=.16, label="Любая когерентная смесь")
    ax.plot(insert, right[:, 0], color=LEFT, label="Отдельный TE")
    ax.plot(insert, right[:, 1], color=RIGHT, label="Отдельный TM")
    ax.axhline(.5, linestyle=":", color=".45")
    ax.set(title="Доля направляемой мощности справа", ylabel="Доля справа", ylim=(-.02, 1.02))
    ax.legend(ncols=3, fontsize=8)
    secondary = ax.secondary_xaxis("top", functions=(lambda x: x + 2 * lead, lambda x: x - 2 * lead))
    secondary.set_xlabel("Расстояние между изгибами, мкм")
    ax = axes[1]
    for label, left_idx, right_idx, color, style in (
        ("PBS · TE налево, TM направо", 0, 3, LEFT, "-"),
        ("PBS · TE направо, TM налево", 1, 2, RIGHT, "-"),
        ("Обе поляризации направо", 1, 3, "#317b58", "--"),
        ("Обе поляризации налево", 0, 2, "#7b669c", "--"),
    ):
        ax.plot(insert, np.minimum(channels[:, left_idx, 0], channels[:, right_idx, 1]),
                color=color, linestyle=style, label=label)
    ax.axhline(.95, linestyle=":", color=".5", label="Ориентир 95%")
    ax.set(title="Худшая из двух долей в целевом канале с сохранением поляризации",
           xlabel="Длина вставки, мкм", ylabel="Минимальная полезная доля", ylim=(-.02, 1.02))
    ax.legend(ncols=3, fontsize=8)
    for axis in axes:
        for _, _, length, _ in cases:
            axis.axvline(length-2*lead, color=".7", linewidth=.7, zorder=-1)
        axis.set_xlim(insert[0], insert[-1])
    _save(fig, output / "design-scan.png")
    _csv(output / "design-scan.csv", ("insert_um", "between_bends_um", "te_right_fraction",
         "tm_right_fraction", "any_input_right_min", "any_input_right_max", "te_total_w", "tm_total_w"),
         ((length-2*lead, length, *right[i], *bounds[i], *p[i].sum(axis=0))
          for i, length in enumerate(lengths)))


def _phase_plot(output, evaluate, cases, lead):
    phases = np.linspace(-np.pi, np.pi, 721)
    weights = np.array([np.ones_like(phases), np.exp(1j*phases)]).T / np.sqrt(2)
    fig, axes = plt.subplots(1, len(cases), figsize=(11.9, 4.2), layout="constrained", sharey=True)
    rows = []
    for ax, (title, arc) in zip(axes, cases, strict=True):
        transfer = evaluate(arc)
        p = abs(weights @ transfer.T)**2
        right = p[:, [1, 3]].sum(axis=1) / p.sum(axis=1)
        low, high = fraction_bounds(transfer)
        ax.axhspan(low, high, color=".35", alpha=.15, label="Любые веса TE/TM")
        ax.plot(phases/np.pi, right, color=RIGHT, label="Равные амплитуды TE/TM")
        ax.axhline(.5, linestyle=":", color=".4")
        ax.set(title=f"{title} · вставка {arc-2*lead:.2f} мкм", xlabel="Фаза TM относительно TE, в долях π",
               ylabel="Доля направляемой мощности справа")
        ax.legend(fontsize=8, loc="best")
        rows.extend((title, arc, phi, value) for phi, value in zip(phases, right, strict=True))
    fig.suptitle("Одинаковая длина, разная поляризация на входе")
    _save(fig, output / "coherent-phase.png")
    _csv(output / "coherent-phase.csv", ("case", "between_bends_um", "relative_phase_rad", "right_fraction"), rows)


def write_design_report(source, output, geometry, width, *, top_view=None):
    wide_lead, lead = geometry[-2:]
    path = source / "matrices.npz"
    chain, _, matrices = _read_chain(path)
    with np.load(path) as arrays:
        x, y = arrays["x_m"], arrays["y_m"]
        basis = Basis(arrays["basis_narrow_e"], arrays["basis_narrow_h"], (x[1]-x[0])*(y[1]-y[0]))
    halves = half_grams(basis, x)
    phase = lambda length: np.exp(-1j*np.asarray(length)[..., None]*1e-6*chain.beta)
    evaluate = lambda length: np.einsum("om,...m,mi->...oi", matrices["T_out"], phase(length),
                                        matrices["T_in"][:, DRIVES])
    np.testing.assert_allclose(evaluate(34), chain.through(34)[:, DRIVES], atol=1e-13)
    lengths = np.linspace(2*lead, 600, 11881)
    short = lengths[lengths <= 2*np.pi / abs((chain.beta[2]-chain.beta[3]).real)*1e6]
    ordinary = lambda length: np.max(abs(_observables(evaluate(length))[2]-.5), axis=-1)
    any_input = lambda length: np.max(abs(fraction_bounds(evaluate(length))-.5), axis=-1)

    def routing(z, te_port, tm_port):
        channels = _observables(evaluate(z))[1]
        return -np.minimum(channels[..., te_port, 0], channels[..., tm_port, 1])

    cases = [
        ("bs-te", "BS 50:50 для TE", _first_half(lengths, evaluate, 0), "bs"),
        ("bs-tm", "BS 50:50 для TM", _first_half(lengths, evaluate, 1), "bs"),
        ("bs-both-basis", "BS для отдельных TE и TM", _best(lengths, ordinary), "bs"),
        ("bs-arbitrary", "Ближайший BS для произвольного входа", _best(lengths, any_input), "bs"),
        ("pbs-te-left", "PBS · TE налево, TM направо", _best(lengths, lambda z: routing(z, 0, 3)), "pbs"),
        ("pbs-te-right-compact", "Компактный PBS · TE направо, TM налево",
         _best(short, lambda z: routing(z, 1, 2)), "pbs"),
        ("pbs-te-right", "PBS · TE направо, TM налево", _best(lengths, lambda z: routing(z, 1, 2)), "pbs"),
        ("route-cross", "Общий выход справа", _best(lengths, lambda z: routing(z, 1, 3)), "route"),
        ("route-bar", "Общий выход слева", _best(lengths, lambda z: routing(z, 0, 2)), "route"),
    ]
    _scan_plots(output, lengths, evaluate, cases, lead)
    _geometry(output, geometry, width, [(title, arc) for i, (_, title, arc, _) in enumerate(cases) if i in (0, 2, 4, 6)])
    _phase_plot(output, evaluate, [(cases[i][1], cases[i][2]) for i in (2, 3)], lead)
    values = []
    for slug, title, arc, kind in cases:
        transfer = evaluate(arc)
        p, channels, right = _observables(transfer)
        _, before_exit = _regime_plot(output, slug, title, arc, evaluate, halves, chain, lead, kind)
        bounds = fraction_bounds(transfer)
        hr = transfer[[1, 3]].conj().T @ transfer[[1, 3]]
        hl = transfer[[0, 2]].conj().T @ transfer[[0, 2]]
        reflected = abs(chain.through(arc, round_trips=True)[:, DRIVES])**2
        values.append(dict(slug=slug, title=title, arc=arc, insert=arc-2*lead, kind=kind,
                           channels=channels, total=p.sum(axis=0), right=right, bounds=bounds,
                           before_exit=before_exit[1], offdiag=abs((hr-hl)[0,1]),
                           reflection_delta=float(np.max(abs(reflected-p)))))
    _csv(output / "candidates.csv", ("mode", "insert_um", "between_bends_um", "input", *PORTS,
         "right_fraction", "right_fraction_before_second_bend", "total_w", "coherent_right_min", "coherent_right_max",
         "title"),
         ((item["slug"], item["insert"], item["arc"], label, *item["channels"][:, drive],
           item["right"][drive], item["before_exit"][drive], item["total"][drive], *item["bounds"], item["title"])
          for item in values for drive, label in enumerate(FAMILIES)))
    _write_report(output, values, geometry, wide_lead, top_view)


def _write_report(output, values, geometry, wide_lead, top_view):
    def top_image(slug, title):
        if top_view is not None and (top_view / f"{slug}.png").is_file():
            return f"\n\n![{title}](../{top_view.name}/{slug}.png)"
        return ""

    lead = geometry[-1]
    bs, universal = values[2:4]
    sections = []
    for item in values:
        title, slug, p = item["title"], item["slug"], item["channels"]
        te, tm = 100 * item["right"]
        inner_te, inner_tm = 100 * item["before_exit"]
        lower, upper = 100 * item["bounds"]
        port_lines = "\n".join(
            f"- Вход **{label}** слева. " + ", ".join(f"{port} {100*value:.1f}%" for port, value in zip(
                PORTS, p[:, drive], strict=True)) + "."
            for drive, label in enumerate(FAMILIES))
        sections.append(f"""### {title}

**Вставка {item['insert']:.2f} мкм, между изгибами {item['arc']:.2f} мкм.**
Поток в правой половине прямой пары перед вторым изгибом составляет {inner_te:.1f}% для входа TE и {inner_tm:.1f}% для входа TM. После преобразования в выходном S‑каплере справа получается {te:.1f}% и {tm:.1f}% соответственно.

{port_lines}

При любых когерентных амплитудах входных TE/TM доля справа лежит в пределах {lower:.1f}–{upper:.1f}%. Максимальная поправка от повторных отражений на этой длине составляет {item['reflection_delta']:.4f} Вт на один выходной канал в расчёте при 1 Вт на входе.

![Передача по длине и перекачка внутри пары для режима {title}]({slug}.png){top_image(slug, f"Карта полей сверху · {title}")}

[Окрестность длины]({slug}-length.csv) · [Численная перекачка вдоль пары]({slug}-inside.csv)""")
    details = "\n\n".join(sections)
    text = fr"""# Что можно получить от BS R150 подбором длины

При фиксированных переходах R150, зазорах 4 и 0,9 мкм и длине волны 1550 нм модель даёт точки **50:50 для отдельного TE или TM**, **практически одинаковое деление двух отдельно поданных поляризаций**, а также **PBS в обеих ориентациях**. В диапазоне до 600 мкм между изгибами **деление 50:50 для произвольной когерентной поляризации с допуском ±5 п.п. не найдено**. Это вывод о данной связке и диапазоне длин.

## Геометрия и критерии

Каждый каплер содержит широкий прямой подвод {wide_lead:g} мкм, две круговые дуги и узкий прямой подвод {lead:g} мкм. Во втором переходе последовательность зеркальна. Переменная проектирования — длина отдельно добавляемой вставки \(\ell\). Полное расстояние между концами изгибов \(L=\ell+{2*lead:g}\) мкм. Фазу считаем один раз на \(L\) через 2D‑индексы пары. Схема показывает центры и ширину гребней в плане. Поперечный масштаб увеличен.

![Геометрия с обоими S-каплерами и прямыми подводами](geometry.png)

Сканирование выполнено по первому проходу \(T_\mathrm{{out}}D(L)T_\mathrm{{in}}\) с сохранёнными комплексными 3D‑матрицами. На каждом графике указана доля от суммы четырёх направляемых выходных мод. Для BS сравнивались суммы по плечам, а для PBS и маршрутизации — **полезный канал**, в котором одновременно верны плечо и исходная поляризация. Для PBS выбиралась длина, которая максимизирует худшую полезную долю из двух входов. Первое решение искалось от минимальных {2*lead:g} до 600 мкм между изгибами. Компактный вариант отдельно ограничен примерно одним полным периодом биений TM, 213 мкм.

![Полный скан BS, PBS и маршрутизации](design-scan.png)

## Почему деление зависит от фазы TE/TM

Пусть \(S_L\) и \(S_R\) — по две выходные строки матрицы устройства для левого и правого плеч. Их столбцы соответствуют входам TE и TM одного левого волновода. Для входа \(a\) мощность в плече равна \(a^\dagger H_j a\), где \(H_j=S_j^\dagger S_j\). При раздельном возбуждении видны только диагональные элементы. При одновременной когерентной подаче \(a=(1,e^{{i\phi}})/\sqrt{{2}}\) появляется перекрёстный член \(\mathrm{{Re}}[e^{{i\phi}}(H_j)_{{12}}]\).

В прямом участке TE- и TM-супермоды распространяются независимо. Члены с относительной фазой возникают на выходе, когда часть входного TE и часть входного TM приходят **в одну и ту же выходную моду** через 3D‑переходы. Например, два комплексных вклада в выходной TE справа когерентно складываются перед возведением в квадрат. Для некогерентного входа с равномерно меняющейся фазой перекрёстный член усредняется. По одним лишь раздельным TE/TM‑кривым этого эффекта не увидеть.

Ровное деление для любого входа требует \(H_R=H_L\). Для отношения \(P_R/(P_R+P_L)\) границы по любым входным амплитудам получаются из обобщённых собственных значений пары \(H_R,\,H_R+H_L\). У точки, где отдельные TE и TM дают примерно по {100*bs["right"][0]:.1f}% справа, перекрёстный элемент \(|(H_R-H_L)_{{12}}|\) достигает {bs["offdiag"]:.3f}. Доля справа для произвольной когерентной поляризации там меняется от **{100*bs["bounds"][0]:.1f}% до {100*bs["bounds"][1]:.1f}%**. Лучший результат по худшему когерентному входу во всём скане — **{100*universal["bounds"][0]:.1f}–{100*universal["bounds"][1]:.1f}%**. Светлая область на графике показывает границы по любым весам и фазам. Красная кривая меняет только фазу при равном весе двух входных мод.

![Зависимость доли в правом плече от фазы и весов TE/TM](coherent-phase.png){top_image("coherent", "Карты полей при когерентной подаче TE и TM с фазами 0 и π")}

В силу численного нарушения пассивности величина перекрёстной связи нуждается в независимой проверке. Для настоящего поляризационно-независимого BS важно проверить не только отношение между плечами, но и полную передачу, поляризацию в каждом плече и фазовый отклик. Здесь рассчитан только режим на 1550 нм при фиксированной геометрии.

## Рабочие точки и графики перекачки

В прямой паре мощность каждой отдельной супермоды почти постоянна. Между плечами перемещается поток, потому что меняется относительная фаза even и odd. Нижние панели каждого графика показывают эти доли вдоль реальной прямой пары. Серые зоны — два коротких подвода. Верхние панели показывают чувствительность к длине и итоговый состав четырёх каналов после второго каплера. В частности, равенство на выходе BS не обязано совпадать с равенством потоков перед вторым изгибом.

{details}

## Насколько можно доверять числам

Эти длины пригодны как кандидаты для проверки. Сохранённая 3D‑модель иногда даёт суммарную направляемую мощность выше входной. Поэтому приведённые проценты — **распределение рассчитанного выходного потока**, а не эффективность относительно входа. Для потерь, гарантированного подавления нежелательного канала и допуска на изготовление нужна проверка сходимости и независимая валидация целой геометрии. Особенно важна проверка короткой вставки, где затухающие поля соседних переходов могут взаимодействовать.

[Таблица всех рабочих точек](candidates.csv) · [Полный скан длины](design-scan.csv) · [Фазовый скан](coherent-phase.csv) · [Предыдущая проверка баланса и опорных плоскостей](../sbend-chain-r150-propagation/README.md)
"""
    (output / "README.md").write_text(text, encoding="utf-8")
