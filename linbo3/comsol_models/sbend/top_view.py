"""Coherently stitch the two solved bends to the four-mode straight section."""

import csv

from matplotlib.colors import TwoSlopeNorm
import numpy as np
from scipy.integrate import trapezoid
from scipy.interpolate import RegularGridInterpolator

from ...modal_projection import cross_z, reflect_x, reflect_z
from .chain_report import _csv, _save, plt
from .spatial import centerlines
from .top_view_export import JOIN_UM, load_top_fields


COHERENT = ("coherent", "Подача TE и TM вместе с фазами 0 и π")


def _reflect(field, transform):
    return np.concatenate(transform(field[:, :3], field[:, 3:]), axis=1)


def _scattering_fields(data):
    library = []
    for name in ("in-te", "in-tm"):
        field = data[name]["fields"]
        library.extend((field, _reflect(field, reflect_x)))
    for name in ("out-te", "out-tm"):
        forward = data[name]["fields"]
        mirrored = _reflect(forward, reflect_x)
        for parity in (1, -1):
            library.append(_reflect(.5*(forward + parity*mirrored), reflect_z)[::-1])
    return library


def _combine(weights, library):
    combined = np.zeros_like(library[0], dtype=np.complex64)
    for weight, field in zip(weights, library, strict=True):
        combined += np.complex64(weight) * field
    return combined


def _sample_basis(fields, x, y):
    basis = fields.outgoing
    forward = np.concatenate((basis.electric, basis.magnetic), axis=1)
    interp = RegularGridInterpolator((fields.y * 1e6, fields.x * 1e6), forward.transpose(2, 3, 0, 1))
    yy, xx = np.meshgrid(y, x, indexing="ij")
    values = interp((yy, xx)).transpose(2, 3, 0, 1).astype(np.complex64)
    return values, _reflect(values, reflect_z)


def _central_fields(chain, drive, arc_length, z, basis):
    a = chain.launched_modes(arc_length, round_trips=True) @ drive
    end = chain.propagation(arc_length) @ a
    back = chain.narrow_reflection @ end
    phase = lambda distance: np.exp(-1j*np.asarray(distance)[..., None]*1e-6*chain.beta).astype(np.complex64)
    forward = phase(z)*a.astype(np.complex64)
    backward = phase(arc_length-z)*back.astype(np.complex64)
    packed = np.einsum("zm,mcyx->zcyx", forward, basis[0], optimize=True)
    packed += np.einsum("zm,mcyx->zcyx", backward, basis[1], optimize=True)
    return packed, end, chain.propagation(arc_length) @ back


def _map(field, y):
    electric, magnetic = field[:, :3], field[:, 3:]
    e2, h2 = (trapezoid(np.sum(abs(vector)**2, axis=1), y*1e-6, axis=1)
              for vector in (electric, magnetic))
    flux = .5 * trapezoid(cross_z(electric, magnetic.conj()).real, y*1e-6, axis=1)*1e-6
    return np.array([e2, h2, flux])


def _seam(before, after, y, x):
    metrics = [float(np.linalg.norm(a-b)/max(np.linalg.norm(a), np.linalg.norm(b)))
               for a, b in ((before[:3], after[:3]), (before[3:], after[3:]))]
    return (*metrics, *(float(trapezoid(_map(field[None], y)[2, 0], x)) for field in (before, after)))


def _mirror_error(left, right):
    estimate = _reflect(left, reflect_x)
    errors = []
    for band in (slice(0, 3), slice(3, 6)):
        a = estimate[:, band].ravel()
        b = right[:, band].ravel()
        scale = np.vdot(a, b) / np.vdot(a, a)
        errors.append(float(np.linalg.norm(b-scale*a)/np.linalg.norm(b)))
    return errors


def _plot(output, slug, title, arc_length, geometry, coordinates, maps, states):
    n = len(states)
    fig, axes = plt.subplots(3, n, figsize=(7.1*n, 8.5), layout="constrained", sharex=True, sharey=True,
                             squeeze=False)
    left_z, center_z, right_z, x = coordinates
    total = left_z[0] + right_z[-1]
    zguide = np.linspace(0, total, 1801)
    ridges, landmarks = centerlines(np.minimum(zguide, total-zguide), geometry)
    for measure, (label, units) in enumerate((
        ("Интенсивность электрического поля", "∫ |E|² dy · дБ к общему максимуму"),
        ("Интенсивность магнитного поля", "∫ |H|² dy · дБ к общему максимуму"),
        ("Продольный поток", "∫ S_z dy · Вт/мкм"),
    )):
        upper = max(float(part[measure].max()) for panels in maps for part in panels)
        negative = min(float(part[measure].min()) for panels in maps for part in panels)
        for i, state in enumerate(states):
            ax = axes[measure, i]
            for z, part in zip((left_z, center_z, right_z), maps[i], strict=True):
                values = part[measure]
                if measure < 2:
                    image = ax.pcolormesh(z, x, 10*np.log10(np.maximum(values/upper, 1e-5)).T,
                                          shading="auto", cmap="magma", vmin=-35, vmax=0, rasterized=True)
                else:
                    image = ax.pcolormesh(z, x, values.T, shading="auto", cmap="coolwarm",
                                          norm=TwoSlopeNorm(vmin=min(negative, -.08*upper), vcenter=0, vmax=upper),
                                          rasterized=True)
            for edge in (center_z[0], center_z[-1]):
                ax.axvline(edge, color="#eaeaea" if measure < 2 else ".3", linewidth=1.2, linestyle="--")
            for edge in (landmarks[-1], total-landmarks[-1]):
                ax.axvline(edge, color=".55", linewidth=.65, linestyle=":")
            for side in (-1, 1):
                for offset in (-.25, .25):
                    ax.plot(zguide, side*ridges+offset, color="white" if measure < 2 else ".25",
                            lw=.6, alpha=.7)
            ax.set(title=f"{state} · {label}", ylim=(-3, 3), xlim=(0, total))
            if i == 0:
                ax.set_ylabel("Поперечная координата x, мкм")
            if measure == 2:
                ax.set_xlabel("Координата вдоль всего устройства, мкм")
        fig.colorbar(image, ax=axes[measure], label=units, pad=.02)
    fig.suptitle(f"{title} · вставка {arc_length-2*geometry[-1]:.2f} мкм · между изгибами {arc_length:.2f} мкм")
    _save(fig, output / f"{slug}.png")


def write_top_view(output, design, results, chain, fields, incident, geometry):
    with (design / "candidates.csv").open(newline="", encoding="utf-8") as file:
        designs = {row["mode"]: (row.get("title") or row["mode"], float(row["between_bends_um"]))
                   for row in csv.DictReader(file)}
    cases = [(slug, title) for slug, (title, _) in designs.items()] + [COHERENT]
    data = {name: load_top_fields(results[name]) for name in ("in-te", "in-tm", "out-te", "out-tm")}
    example = data["in-te"]
    x, y, z = (example[key] for key in ("x_um", "y_um", "z_um"))
    for entry in data.values():
        if not all(np.allclose(entry[key], example[key], rtol=0, atol=1e-9) for key in ("x_um", "y_um", "z_um")):
            raise ValueError("Сетки исходных карт не совпадают после зеркального переноса")
    mirror_error = None
    if "mirror-te" in results:
        try:
            mirror = load_top_fields(results["mirror-te"])
        except FileNotFoundError:
            mirror = None
        if mirror is not None and all(np.array_equal(mirror[key], example[key]) for key in ("x_um", "y_um", "z_um")):
            mirror_error = _mirror_error(example["fields"], mirror["fields"])
    total_bend = z[0] + z[-1]
    _, landmarks = centerlines(np.array([0]), geometry)
    bend_end = landmarks[-1]
    if geometry[-1] <= JOIN_UM:
        raise ValueError("Для выбранной плоскости сшивки необходим узкий прямой подвод длиннее 1,5 мкм")
    seam_local = total_bend-JOIN_UM
    left_mask = z <= seam_local + 1e-9
    if not np.isclose(z[left_mask][-1], seam_local, atol=1e-9, rtol=0):
        raise ValueError("В экспорте отсутствует точная плоскость сшивки")
    inset = seam_local-bend_end
    basis = _sample_basis(fields, x, y)
    library = [field[left_mask].copy() for field in _scattering_fields(data)]
    del data
    launch_gram = chain.launch.conj().T @ fields.incoming.gram @ chain.launch
    rows = []
    for slug, title in cases:
        coherent = slug == "coherent"
        _, arc = designs["bs-both-basis" if coherent else slug]
        central_z = np.linspace(inset, arc-inset, max(2, int(np.ceil((arc-2*inset)/.15))+1))
        total = 2*bend_end+arc
        xz = (z[left_mask], bend_end+central_z, total-z[left_mask][::-1], x)
        modes = (("TE + TM, фаза 0", [1, 0, 1, 0]), ("TE + TM, фаза π", [1, 0, -1, 0])) if coherent else (
                 ("TE слева", [1, 0, 0, 0]), ("TM слева", [0, 0, 1, 0]))
        maps = []
        for label, weights in modes:
            drive = np.asarray(weights, dtype=complex)
            drive /= np.sqrt(np.vdot(drive, launch_gram @ drive).real)
            center, end, left_back = _central_fields(chain, drive, arc, central_z, basis)
            left = _combine(np.linalg.solve(incident, np.r_[chain.launch @ drive, left_back]), library)
            right = _reflect(_combine(np.linalg.solve(incident, np.r_[np.zeros(4), end]), library), reflect_z)[::-1]
            for seam, a, b in (("left", left[-1], center[0]), ("right", center[-1], right[0])):
                rows.append((slug, label, arc, seam, *_seam(a, b, y, x)))
            maps.append(tuple(_map(field, y) for field in (left, center, right)))
        _plot(output, slug, title, arc, geometry, xz, maps, [label for label, _ in modes])
    _csv(output / "seams.csv", ("case", "input", "between_bends_um", "seam", "e_relative_l2", "h_relative_l2",
         "left_flux_w", "right_flux_w"), rows)
    _write_report(output, rows, geometry, mirror_error, cases)


def _write_report(output, rows, geometry, mirror_error, cases):
    maps = "\n\n".join(f"### {title}\n\n![{title}]({slug}.png)" for slug, title in cases)
    worst_e = max(row[4] for row in rows)
    worst_h = max(row[5] for row in rows)
    worst_flux = max(abs(row[7]-row[6]) for row in rows)
    widest = max(rows, key=lambda row: abs(row[7] - row[6]))
    mirror_note = (f"Отдельный правый TE-прогон сравнили с поперечным отражением левого. "
                   f"После выравнивания одной общей комплексной амплитуды разность по всему окну составила "
                   f"{100*mirror_error[0]:.1f}% для E и {100*mirror_error[1]:.1f}% для H. "
                   f"Это независимая оценка ошибки зеркального восстановления." if mirror_error is not None else "")
    text = fr"""# Карты поля сверху для двух S‑каплеров R150

Координата вдоль всего устройства идёт слева направо. По вертикали на рисунках показана поперечная координата. Белые или тёмные контуры показывают границы двух гребней. Каждая строка представляет \(\int |E|^2\,dy\), \(\int |H|^2\,dy\) или \(\int S_z\,dy\). Интегрирование по вертикали охватывает окно от −2,4 до +2,4 мкм. Для карт интенсивности одна шкала в дБ используется для обоих входных состояний на рисунке. Знаковый поток приведён в Вт/мкм.

## Как выполнена сшивка

1. Комплексные векторные поля обоих переходов выгружены через API COMSOL из сохранённых решённых MPH. Новые задачи Frequency Domain не запускались.
2. Поле на входном и выходном S‑каплерах восстановлено линейной комбинацией 3D‑откликов с согласованными фазами. Поперечное отражение разделяет чётные и нечётные компоненты выходного возбуждения. Продольное отражение переводит встречные решения в общую геометрию с правильным преобразованием полярного \(E\) и аксиального \(H\).
3. Прямая пара восстановлена из четырёх комплексных 2D‑профилей с фазой \(e^{{-i\beta_j z}}\) для каждой направленной волны. Восстановлены и проходящая, и отражённая волны. Интенсивность и поток вычисляются после сложения полей.
4. Пунктир отмечает плоскости сшивки внутри однородной пары, на {geometry[-1]-JOIN_UM:.1f} мкм от концов дуг. Тонкие серые линии показывают концы дуг. Короткие подводы входят в длину между изгибами один раз. Фазы не подгонялись по внешнему виду карты и на швах не применялось сглаживание.

## Что показывает проверка швов

На каждом шве сравнивались восстановленное поперечное поле с 2D‑стороны и 3D‑поле в собственной сетке COMSOL, экспортированное на те же координаты. Максимальное относительное различие полей по L² равно **{100*worst_e:.1f}% для E** и **{100*worst_h:.1f}% для H**. Максимальная разность интегрального потока равна **{worst_flux:.3f} Вт** на шве **{widest[3]}**, режим **{widest[0]}**, вход **{widest[1]}**. [Сравнение обеих сторон каждого шва](seams.csv)

Сшивка согласовывает направляемые модовые амплитуды. Полное 3D‑поле содержит дополнительные компоненты, а сетки и измеренные переходные матрицы имеют известную невязку. Видимый разрыв характеризует эти ограничения. Карты показывают характер перекачки, включая интерференцию при одновременной подаче TE и TM. Абсолютную величину потерь по разрыву на шве определять нельзя. [Сводка по вариантам BS/PBS](../sbend-chain-r150-design/README.md)

{mirror_note}

{maps}
"""
    (output / "README.md").write_text(text, encoding="utf-8")
