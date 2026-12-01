"""Time estimates from observed COMSOL milestones and completed runs."""

import re
from statistics import median

import numpy as np


FACTOR = "Matrix factorization"
LINEAR = "Solving linear system"
# Rounded shape of the completed R150 PARDISO logs. Only the relative
# durations are used when estimating on a machine without local history.
_PARDISO_FACTOR = {70: 1730., 75: 2000., 80: 2150., 85: 2360., 90: 2770.}
_PARDISO_FINAL = 2920.
_PARDISO_DONE = 3210.


def append_progress(points, elapsed, percent, phase):
    if not 0 <= percent <= 100:
        return
    if points and points[-1][1:] == [percent, phase]:
        return
    points.append([round(elapsed, 2), percent, phase])


def _phase_points(points):
    """Keep the current monotonic segment, including genuine stage changes."""
    phase = points[-1][2]
    start = len(points) - 1
    while start:
        previous, current = points[start - 1], points[start]
        if previous[2] != phase or previous[1] >= current[1]:
            break
        start -= 1
    return points[start:]


def _pardiso_reference(points, phase, percent):
    knots = list(_PARDISO_FACTOR)
    if phase == FACTOR and not 70 <= percent <= 90:
        return None
    if phase != FACTOR and (phase != LINEAR or percent != 100):
        return None
    factor = [[t, p] for t, p, label in points if label == FACTOR and 70 <= p <= 90][-6:]
    reference = lambda p: float(np.interp(p, knots, list(_PARDISO_FACTOR.values())))
    rates = [(b[0] - a[0]) / (reference(b[1]) - reference(a[1]))
             for a, b in zip(factor, factor[1:])
             if b[1] > a[1] and b[0] > a[0]]
    previous = reference(percent) if phase == FACTOR else _PARDISO_FINAL
    scale = median(rates) if len(rates) >= 3 else points[-1][0] / previous
    return (_PARDISO_DONE - previous) * scale


def estimate(points, elapsed, history, *, solver=None):
    if not points:
        return None
    recent = _phase_points(points)
    last_t, percent, phase = recent[-1]
    gaps = [b[0] - a[0] for a, b in zip(recent, recent[1:]) if b[0] > a[0]]
    candidates = []
    for run in history:
        matching = {p: t for t, p, label in run["points"] if label == phase}
        if not matching or not min(matching) <= percent <= max(matching):
            continue
        grid = sorted(matching)
        reference = lambda p: float(np.interp(p, grid, [matching[n] for n in grid]))
        segment = recent[-6:]
        ratios = [(b[0] - a[0]) / (reference(b[1]) - reference(a[1]))
                  for a, b in zip(segment, segment[1:])
                  if min(matching) <= a[1] < b[1] <= max(matching)
                  and b[0] > a[0] and reference(b[1]) > reference(a[1])]
        scale = median(ratios) if len(ratios) >= 3 else 1.
        candidates.append(max(0., run["duration"] - reference(percent)) * scale)
    portable = None if candidates or solver != "pardiso" else _pardiso_reference(points, phase, percent)
    since_progress = elapsed - last_t
    stale_after = max(180., 3 * median(gaps)) if gaps else 180.
    if percent >= 100 and candidates:
        stale_after = max(stale_after, max(candidates) * 1.5)
    elif percent >= 100 and portable is not None:
        stale_after = max(stale_after, portable * 1.5)
    if since_progress > stale_after:
        return dict(stale=True, phase=phase)
    if candidates:
        spread = max(30., .15 * median(candidates))
        low = min(candidates) - spread - since_progress
        high = max(candidates) + spread - since_progress
        if high <= 0:
            return dict(stale=True, phase=phase)
        return dict(low_s=max(0, round(low)), high_s=max(0, round(high)), scope="solve",
                    source="история и журнал" if len(gaps) >= 3 and percent < 100 else "история")
    if portable is not None:
        return _rough_range(portable, since_progress, "темп текущего PARDISO")
    if phase not in (FACTOR, LINEAR) or not 70 <= percent < (90 if phase == FACTOR else 100):
        return None
    segment = recent[-6:]
    rates = [(b[0] - a[0]) / (b[1] - a[1]) for a, b in zip(segment, segment[1:]) if b[0] > a[0]]
    if len(rates) < 3 or max(rates) > 3 * min(rates):
        return None
    if solver in ("gmres", "mumps") and phase == LINEAR:
        return _rough_range(median(rates) * (100 - percent), since_progress, "темп текущего этапа")
    remaining = (90 if phase == FACTOR else 100) - percent
    return dict(low_s=max(0, round(min(rates) * remaining - since_progress)),
                high_s=max(0, round(max(rates) * remaining - since_progress)),
                scope="milestone", target=percent + remaining, source="темп текущего этапа")


def _rough_range(remaining, since_progress, source):
    if 1.4 * remaining <= since_progress:
        return dict(stale=True)
    return dict(low_s=max(0, round(.6 * remaining - since_progress)),
                high_s=max(0, round(1.4 * remaining - since_progress)), scope="solve", source=source)


def read_queue_timings(lines, initial_case=None):
    """Recover timed milestones from the previous human-readable queue logs."""
    name, points, elapsed = initial_case, [], None
    for line in lines:
        if match := re.match(r"=== ([a-z0-9-]+) ===", line):
            name, points, elapsed = match[1], [], None
        elif match := re.search(r"решатель работает (\d+) с", line):
            elapsed = float(match[1])
        elif match := re.search(r"Current Progress:\s*(\d+)\s*%\s*-\s*(.+)", line):
            if elapsed is not None and match[2].strip() in (FACTOR, LINEAR):
                append_progress(points, elapsed, int(match[1]), match[2].strip())
        elif match := re.match(r"EWFD_SOLVE_FINISHED ([\d.]+) s", line):
            if name and points:
                # The final solve phase can report 100% more than once.
                yield name, dict(points=points, duration=float(match[1]))
            points, elapsed = [], None
