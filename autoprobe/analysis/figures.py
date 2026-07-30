"""Phase 19 figures, written as SVG by hand.

No plotting library. Three reasons, in order of how much they matter:

* a figure is evidence, so it should be reproducible byte for byte. A chart
  library's output moves with its version, its fonts and its backend;
* SVG is text, so a figure that changes shows up as a readable diff rather than
  a new binary blob in the history;
* it costs no dependency, and the alternative pins numpy through matplotlib on a
  project that already fights one numpy pin for bfcl-eval.

The figures are deliberately plain. They are read next to the numbers they come
from, not instead of them, so they carry no styling that the markdown does not
already say in words.
"""

from collections.abc import Sequence
from html import escape
from pathlib import Path

from autoprobe.storage.jsonl import write_text_atomic

#: Ink for categories that mean something fixed. Attribution keeps its own
#: palette, separate from the per-strategy one, because "who is at fault" is a
#: different question from "which strategy" and sharing colours would imply
#: otherwise.
ATTRIBUTION_INK = {
    "subject": "#1f6f5c",
    "measurement": "#b1543a",
    "ambiguous": "#8a7a3f",
    "harness": "#5b6470",
}
STRATEGY_INK = {
    "random": "#6b7280",
    "novelty": "#7a5ea8",
    "acquisition": "#0d6f79",
}
_FALLBACK = "#4b5563"
_AXIS = "#9aa3ad"
_TEXT = "#374151"
_FONT = "font-family='ui-monospace,SFMono-Regular,Menlo,Consolas,monospace' font-size='11'"


def _ink(name: str, palette: dict[str, str]) -> str:
    return palette.get(name, _FALLBACK)


def _svg(width: int, height: int, body: str, title: str) -> str:
    return (
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' "
        f"viewBox='0 0 {width} {height}' role='img' aria-label='{escape(title)}'>"
        f"<title>{escape(title)}</title>"
        f"<rect width='{width}' height='{height}' fill='none'/>"
        f"{body}</svg>\n"
    )


def _text(x: float, y: float, content: str, *, anchor: str = "start", fill: str = _TEXT) -> str:
    return (
        f"<text x='{x:.1f}' y='{y:.1f}' text-anchor='{anchor}' fill='{fill}' {_FONT}>"
        f"{escape(str(content))}</text>"
    )


# --------------------------------------------------------------------------- #
# Discovery curve
# --------------------------------------------------------------------------- #


def discovery_curve(series: dict[str, Sequence[int]], *, target: int | None = None) -> str:
    """Accepted families against turns spent, one line per strategy.

    The open-endedness figure. A strategy that keeps discovering climbs; one that
    has exhausted what it can reach goes flat, and the turn it flattens on is
    more informative than the height it reaches -- a flat line at 18 means the
    target was hit, a flat line at 3 means the generator could not fill what the
    strategy kept asking for.
    """
    width, height = 620, 300
    left, right, top, bottom = 54, 150, 24, 44
    plot_w, plot_h = width - left - right, height - top - bottom

    turns = max((len(values) for values in series.values()), default=1)
    peak = max((max(values, default=0) for values in series.values()), default=1)
    peak = max(peak, target or 0, 1)

    def x_of(index: int) -> float:
        return left + (plot_w * index / max(turns - 1, 1))

    def y_of(value: float) -> float:
        return top + plot_h - (plot_h * value / peak)

    parts = [
        f"<line x1='{left}' y1='{top}' x2='{left}' y2='{top + plot_h}' "
        f"stroke='{_AXIS}' stroke-width='1'/>",
        f"<line x1='{left}' y1='{top + plot_h}' x2='{left + plot_w}' y2='{top + plot_h}' "
        f"stroke='{_AXIS}' stroke-width='1'/>",
        _text(left - 8, top + 4, peak, anchor="end"),
        _text(left - 8, top + plot_h + 4, 0, anchor="end"),
        _text(left, height - 12, "turn 1"),
        _text(left + plot_w, height - 12, f"turn {turns}", anchor="end"),
        _text(left - 44, top - 10, "families"),
    ]

    if target is not None:
        parts.append(
            f"<line x1='{left}' y1='{y_of(target):.1f}' x2='{left + plot_w}' "
            f"y2='{y_of(target):.1f}' stroke='{_AXIS}' stroke-width='1' "
            f"stroke-dasharray='4 4'/>"
        )
        parts.append(_text(left + plot_w + 6, y_of(target) + 4, f"target {target}", fill=_AXIS))

    for offset, (name, values) in enumerate(sorted(series.items())):
        if not values:
            continue
        points = " ".join(f"{x_of(i):.1f},{y_of(v):.1f}" for i, v in enumerate(values))
        ink = _ink(name, STRATEGY_INK)
        parts.append(
            f"<polyline points='{points}' fill='none' stroke='{ink}' stroke-width='2' "
            f"stroke-linejoin='round'/>"
        )
        label_y = top + 14 + offset * 18
        parts.append(
            f"<rect x='{left + plot_w + 8}' y='{label_y - 8}' width='10' height='10' fill='{ink}'/>"
        )
        parts.append(_text(left + plot_w + 24, label_y + 1, f"{name} ({values[-1]})"))

    return _svg(width, height, "".join(parts), "Families accepted per turn")


# --------------------------------------------------------------------------- #
# Failure attribution
# --------------------------------------------------------------------------- #


def attribution_bar(counts: dict[str, int]) -> str:
    """One stacked bar: who each failure belongs to.

    Ordered subject first so the only bucket that speaks about capability is the
    one the eye lands on, and so its share against the rest is legible without
    reading the legend.
    """
    width, height = 620, 132
    left, right, top = 20, 20, 34
    bar_h = 34
    total = sum(counts.values())
    parts = [_text(left, top - 12, f"failure attribution  (n={total})")]

    if not total:
        parts.append(_text(left, top + 22, "no failures"))
        return _svg(width, height, "".join(parts), "Failure attribution")

    span = width - left - right
    order = ["subject", "measurement", "ambiguous", "harness"]
    cursor = float(left)
    for name in order:
        value = counts.get(name, 0)
        if not value:
            continue
        segment = span * value / total
        ink = _ink(name, ATTRIBUTION_INK)
        parts.append(
            f"<rect x='{cursor:.1f}' y='{top}' width='{segment:.1f}' "
            f"height='{bar_h}' fill='{ink}'/>"
        )
        if segment > 34:
            parts.append(
                _text(cursor + segment / 2, top + 22, value, anchor="middle", fill="#ffffff")
            )
        cursor += segment

    legend_y = top + bar_h + 26
    cursor = float(left)
    for name in order:
        value = counts.get(name, 0)
        if not value:
            continue
        ink = _ink(name, ATTRIBUTION_INK)
        parts.append(
            f"<rect x='{cursor:.1f}' y='{legend_y - 9}' width='10' height='10' fill='{ink}'/>"
        )
        label = f"{name} {value / total:.0%}"
        parts.append(_text(cursor + 15, legend_y, label))
        cursor += 22 + 7.0 * len(label)

    return _svg(width, height, "".join(parts), "Failure attribution")


# --------------------------------------------------------------------------- #
# Niche occupancy
# --------------------------------------------------------------------------- #


def niche_occupancy(families: dict[str, int], pass_rates: dict[str, float | None]) -> str:
    """Families per niche, labelled with the niche pass rate.

    An empty cell is drawn, not omitted. A capability map is a claim about what
    was *not* reached as much as what was, and a chart that only plots occupied
    cells quietly deletes the more interesting half.
    """
    niches = sorted(families)
    width = 620
    row_h = 26
    left, top = 250, 30
    height = top + row_h * max(len(niches), 1) + 18
    peak = max([*families.values(), 1])
    span = width - left - 84

    parts = [_text(20, top - 12, "families per niche"), _text(left, top - 12, "pass rate")]
    for index, niche in enumerate(niches):
        y = top + index * row_h
        count = families[niche]
        rate = pass_rates.get(niche)
        parts.append(_text(20, y + 15, niche[:32]))
        if count:
            bar = span * count / peak
            parts.append(
                f"<rect x='{left}' y='{y + 5}' width='{bar:.1f}' height='14' fill='#0d6f79'/>"
            )
            parts.append(_text(left + bar + 6, y + 16, f"{count}  {_percent(rate)}"))
        else:
            parts.append(
                f"<rect x='{left}' y='{y + 5}' width='{span:.1f}' height='14' fill='none' "
                f"stroke='{_AXIS}' stroke-width='1' stroke-dasharray='3 3'/>"
            )
            parts.append(_text(left + 6, y + 16, "empty", fill=_AXIS))

    return _svg(width, height, "".join(parts), "Families per niche")


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def write_figures(directory: str | Path, figures: dict[str, str]) -> dict[str, Path]:
    """Write each named figure as ``<name>.svg`` and return where each went."""
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    written = {}
    for name, svg in figures.items():
        path = target / f"{name}.svg"
        write_text_atomic(path, svg)
        written[name] = path
    return written


__all__ = [
    "ATTRIBUTION_INK",
    "STRATEGY_INK",
    "attribution_bar",
    "discovery_curve",
    "niche_occupancy",
    "write_figures",
]
