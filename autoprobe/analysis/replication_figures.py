"""Figures for a replicated group, drawn so the sample size cannot be hidden.

One rule, applied everywhere here: **every individual run is plotted.** A bar of
means over five replicates looks exactly like a bar of means over five hundred,
and the difference is the entire question. So each strategy gets its replicate
points, and the mean is drawn as a rule through them rather than as a solid block
that implies more evidence than exists.

Variability is shown as the sample standard deviation, and only when there is
more than one replicate -- with n=1 there is no spread, and drawing a zero-width
band would assert precision the data does not have.

SVG by hand, for the reasons in `analysis.figures`: a figure is evidence, so it
should be reproducible byte for byte and diffable as text.
"""

import statistics
from collections.abc import Sequence
from pathlib import Path

from autoprobe.analysis.aggregate import RunMetrics
from autoprobe.analysis.figures import STRATEGY_INK, _ink, _svg, _text, write_figures

_AXIS = "#9aa3ad"
_MEAN = "#1f2937"

#: Metric key against the label a reader needs, and how to format its ticks.
METRIC_LABELS = {
    "final_coverage": ("final niche coverage", "{:.2f}"),
    "coverage_per_dollar": ("coverage per dollar", "{:.2f}"),
    "validity_rate": ("accepted-family validity rate", "{:.0%}"),
    "subject_errors_per_100_trajectories": ("genuine subject errors / 100 trajectories", "{:.2f}"),
    "reproducible_vulnerabilities_per_dollar": ("reproducible vulnerabilities / $", "{:.2f}"),
    "total_cost_usd": ("total cost (USD)", "${:.2f}"),
}


def _grouped(runs: Sequence[RunMetrics]) -> dict[str, list[RunMetrics]]:
    out: dict[str, list[RunMetrics]] = {}
    for run in runs:
        out.setdefault(run.strategy, []).append(run)
    return {name: sorted(rows, key=lambda r: r.replicate_id) for name, rows in sorted(out.items())}


def dot_plot(runs: Sequence[RunMetrics], metric: str) -> str:
    """Every replicate as a point, with the mean as a rule and +/-1 sd as a bar.

    Deliberately not a bar chart. Five points visible next to each other tell the
    reader how much of any gap is spread, which a bar cannot.
    """
    label, fmt = METRIC_LABELS.get(metric, (metric.replace("_", " "), "{:.2f}"))
    groups = _grouped(runs)
    width, height = 620, 300
    left, right, top, bottom = 200, 40, 40, 46
    plot_w, plot_h = width - left - right, height - top - bottom

    values = [run.value(metric) for run in runs]
    if not values:
        return _svg(width, 80, _text(20, 40, "no runs"), label)
    low, high = min(values), max(values)
    if high == low:
        high = low + (abs(low) or 1.0) * 0.1
    span = high - low
    low, high = low - 0.1 * span, high + 0.1 * span

    def x_of(value: float) -> float:
        return left + plot_w * (value - low) / (high - low)

    parts = [
        _text(20, 22, label),
        _text(width - right, height - 14, fmt.format(high), anchor="end", fill=_AXIS),
        _text(left, height - 14, fmt.format(low), fill=_AXIS),
        f"<line x1='{left}' y1='{top + plot_h}' x2='{left + plot_w}' y2='{top + plot_h}' "
        f"stroke='{_AXIS}' stroke-width='1'/>",
    ]

    row_h = plot_h / max(len(groups), 1)
    for index, (strategy, rows) in enumerate(groups.items()):
        y = top + row_h * (index + 0.5)
        ink = _ink(strategy, STRATEGY_INK)
        series = [row.value(metric) for row in rows]
        mean = statistics.fmean(series)
        parts.append(_text(20, y + 4, f"{strategy}  (n={len(series)})"))

        if len(series) > 1:
            sd = statistics.stdev(series)
            parts.append(
                f"<line x1='{x_of(mean - sd):.1f}' y1='{y:.1f}' x2='{x_of(mean + sd):.1f}' "
                f"y2='{y:.1f}' stroke='{ink}' stroke-width='1' opacity='0.45'/>"
            )
        parts.append(
            f"<line x1='{x_of(mean):.1f}' y1='{y - 11:.1f}' x2='{x_of(mean):.1f}' "
            f"y2='{y + 11:.1f}' stroke='{_MEAN}' stroke-width='2'/>"
        )
        for row in rows:
            parts.append(
                f"<circle cx='{x_of(row.value(metric)):.1f}' cy='{y:.1f}' r='4' "
                f"fill='{ink}' fill-opacity='0.75'><title>replicate "
                f"{row.replicate_id}: {fmt.format(row.value(metric))}</title></circle>"
            )
        parts.append(
            _text(left + plot_w + 4, y + 4, fmt.format(mean), anchor="start", fill=_MEAN)
        )

    parts.append(
        _text(20, height - 14, "points = replicates; bar = mean; line = +/-1 sd", fill=_AXIS)
    )
    return _svg(width, height, "".join(parts), f"{label} by strategy")


def coverage_vs_cost(runs: Sequence[RunMetrics]) -> str:
    """Mean coverage against cumulative spend, with a +/-1 sd band per strategy.

    Answers the question the final numbers cannot: whether a strategy got there
    sooner, or merely got there. Individual runs are drawn faintly behind the
    mean so the band is never mistaken for a confidence interval.
    """
    groups = _grouped(runs)
    width, height = 620, 320
    left, right, top, bottom = 56, 150, 26, 48
    plot_w, plot_h = width - left - right, height - top - bottom

    max_cost = max((max(run.cost_by_turn, default=0.0) for run in runs), default=1.0) or 1.0

    def x_of(cost: float) -> float:
        return left + plot_w * min(cost / max_cost, 1.0)

    def y_of(coverage: float) -> float:
        return top + plot_h - plot_h * min(coverage, 1.0)

    parts = [
        f"<line x1='{left}' y1='{top}' x2='{left}' y2='{top + plot_h}' "
        f"stroke='{_AXIS}' stroke-width='1'/>",
        f"<line x1='{left}' y1='{top + plot_h}' x2='{left + plot_w}' y2='{top + plot_h}' "
        f"stroke='{_AXIS}' stroke-width='1'/>",
        _text(left - 8, top + 4, "1.00", anchor="end", fill=_AXIS),
        _text(left - 8, top + plot_h + 4, "0", anchor="end", fill=_AXIS),
        _text(left, height - 14, "$0", fill=_AXIS),
        _text(left + plot_w, height - 14, f"${max_cost:.2f}", anchor="end", fill=_AXIS),
        _text(20, top - 10, "coverage against cumulative spend"),
    ]

    # A common cost grid, so runs of different lengths can be averaged at all.
    grid = [max_cost * i / 40 for i in range(41)]

    for offset, (strategy, rows) in enumerate(groups.items()):
        ink = _ink(strategy, STRATEGY_INK)
        for row in rows:
            pairs = zip(row.cost_by_turn, row.coverage_by_turn, strict=True)
            points = " ".join(f"{x_of(c):.1f},{y_of(v):.1f}" for c, v in pairs)
            if points:
                parts.append(
                    f"<polyline points='{points}' fill='none' stroke='{ink}' "
                    f"stroke-width='1' opacity='0.22'/>"
                )

        means, uppers, lowers = [], [], []
        for cost in grid:
            at = [_coverage_at(row, cost) for row in rows]
            mean = statistics.fmean(at)
            sd = statistics.stdev(at) if len(at) > 1 else 0.0
            means.append(mean)
            uppers.append(min(mean + sd, 1.0))
            lowers.append(max(mean - sd, 0.0))

        if len(rows) > 1:
            upper = zip(grid, uppers, strict=True)
            lower = zip(reversed(grid), reversed(lowers), strict=True)
            band = " ".join(f"{x_of(c):.1f},{y_of(v):.1f}" for c, v in upper)
            band += " " + " ".join(f"{x_of(c):.1f},{y_of(v):.1f}" for c, v in lower)
            parts.append(f"<polygon points='{band}' fill='{ink}' fill-opacity='0.13'/>")

        line = " ".join(f"{x_of(c):.1f},{y_of(v):.1f}" for c, v in zip(grid, means, strict=True))
        parts.append(
            f"<polyline points='{line}' fill='none' stroke='{ink}' stroke-width='2'/>"
        )
        label_y = top + 14 + offset * 18
        parts.append(
            f"<rect x='{left + plot_w + 8}' y='{label_y - 8}' width='10' height='10' fill='{ink}'/>"
        )
        parts.append(_text(left + plot_w + 24, label_y + 1, f"{strategy} (n={len(rows)})"))

    parts.append(_text(20, height - 14, "thin lines = individual replicates", fill=_AXIS))
    return _svg(width, height, "".join(parts), "Coverage against cumulative spend")


def _coverage_at(run: RunMetrics, cost: float) -> float:
    """Coverage this run had reached by the time it had spent ``cost``.

    A step function held forward: a run that finished cheaply keeps its final
    coverage across the rest of the axis rather than dropping out of the mean,
    which would make an early finisher look like a late failure.
    """
    reached = 0.0
    for spent, coverage in zip(run.cost_by_turn, run.coverage_by_turn, strict=True):
        if spent <= cost:
            reached = coverage
        else:
            break
    return reached


def build_replication_figures(runs: Sequence[RunMetrics]) -> dict[str, str]:
    """Every figure the group supports, named for the file it becomes."""
    figures = {"coverage_vs_cost": coverage_vs_cost(runs)}
    for metric in (
        "final_coverage",
        "coverage_per_dollar",
        "validity_rate",
        "subject_errors_per_100_trajectories",
        "total_cost_usd",
    ):
        figures[metric] = dot_plot(runs, metric)
    return figures


def write_replication_figures(runs: Sequence[RunMetrics], directory: str | Path) -> dict[str, Path]:
    return write_figures(directory, build_replication_figures(runs))


__all__ = [
    "METRIC_LABELS",
    "build_replication_figures",
    "coverage_vs_cost",
    "dot_plot",
    "write_replication_figures",
]
