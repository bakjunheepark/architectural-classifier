"""The look shared by every figure: colours by the job they do, quiet axes, a title that states the subject.

Colours come from one validated palette. Identity (cohort, model family) uses its first three
hues, which stay distinguishable under colour-blindness in any pairing. Magnitude uses one blue
ramp. Emphasis is one hue against grey. Text is always in the ink colours, never a data colour.
"""

from __future__ import annotations

import math
import textwrap
from pathlib import Path

import matplotlib
from matplotlib import patheffects
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator, PercentFormatter

INK, SECONDARY_INK = "#191919", "#666666"
GRID, AXIS, SURFACE = "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
LIGHT_BLUE = "#9dc8f7"  # the lighter step of the blue ramp, for the "before" end of a before-and-after pair
MUTED = "#c2c2c2"  # marks that give context and are not the point
COHORT_COLOURS = {"canon25": BLUE, "added20": ORANGE}
COHORT_NAMES = {"canon25": "25 canon styles", "added20": "20 added styles"}
FAMILY_COLOURS = {"resnet": BLUE, "efficientnet": ORANGE, "dinov2": AQUA}
FAMILY_NAMES = {"resnet": "ResNet", "efficientnet": "EfficientNetV2", "dinov2": "DINOv2"}
MAGNITUDE = LinearSegmentedColormap.from_list(
    "magnitude", [SURFACE, "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)
FONTS = ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]
SMALL, BODY, TITLE = 7.5, 8.5, 11.0
SUBTITLE_LINE = 0.17  # inches from one line of a subtitle to the next
DPI = 200
matplotlib.rcParams.update({"font.family": "sans-serif", "font.sans-serif": FONTS})
HALO = [
    patheffects.withStroke(linewidth=2.2, foreground=SURFACE)
]  # keeps a label readable where it crosses a mark or a line


def new_figure(width: float, height: float, rows: int = 1, columns: int = 1, **grid) -> tuple[Figure, list]:
    """A figure whose axes are laid out automatically; `save` adds the title above them. Returns (figure, flat list of axes)."""
    figure = Figure(figsize=(width, height), facecolor=SURFACE)
    figure.set_layout_engine("constrained")
    _set_height(figure, height)
    axes = figure.subplots(rows, columns, squeeze=False, **grid).ravel().tolist()
    for ax in axes:
        quiet(ax)
    return figure, axes


def _set_height(figure: Figure, height: float, subtitle_lines: int = 1) -> None:
    """Give the figure this height in inches, keeping room at the top for the title and the subtitle's lines."""
    figure.set_figheight(height)
    figure.get_layout_engine().set(rect=(0, 0, 1, 1 - (0.45 + SUBTITLE_LINE * subtitle_lines) / height))


def make_square(figure: Figure, ax) -> None:
    """Change the figure's height until the axes are as tall as they are wide, so that a matrix has square cells.

    The layout cannot do this itself: it sizes the labels around axes of a fixed shape wrongly.
    """
    for _ in range(2):  # the second pass settles what depends on the height, such as a colour bar
        figure.draw_without_rendering()
        box = ax.get_window_extent()
        _set_height(figure, figure.get_figheight() + (box.width - box.height) / figure.dpi)


def quiet(ax, grid: str = "x") -> None:
    """Hairline grid on one axis, no frame, small grey tick labels."""
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0, labelsize=SMALL, labelcolor=SECONDARY_INK, pad=3)
    ax.grid(False)
    if grid:
        ax.grid(True, axis=grid, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.xaxis.label.set(color=SECONDARY_INK, fontsize=SMALL)
    ax.yaxis.label.set(color=SECONDARY_INK, fontsize=SMALL)
    ax.tick_params(which="minor", length=0)


def panel_title(ax, text: str) -> None:
    """A small heading above one panel of a figure with several."""
    ax.set_title(text, loc="left", fontsize=BODY, color=INK)


def percent_axis(ax, low: float = 0.0, high: float = 1.0, axis: str = "x") -> None:
    """Limits and whole-percent ticks for a share. A narrow range gets finer steps, so no tick label is a rounded value."""
    step = next(step for step in (0.01, 0.02, 0.05, 0.1, 0.2, 0.25) if (high - low) / step <= 8)
    which = ax.xaxis if axis == "x" else ax.yaxis
    (ax.set_xlim if axis == "x" else ax.set_ylim)(low, high)
    which.set_major_locator(MultipleLocator(step))
    which.set_major_formatter(PercentFormatter(1, decimals=0))


def baseline(ax, at: float = 0.0, axis: str = "x") -> None:
    """The line bars grow from."""
    (ax.axvline if axis == "x" else ax.axhline)(at, color=AXIS, linewidth=0.8, zorder=1)


def legend(target, handles=None, below: bool = False) -> None:
    """The legend in one row where it can never cover a mark: above an axes at its left, or (below) under every panel of a figure."""
    placing = (
        {"loc": "outside lower center"}
        if below
        else {"loc": "lower left", "bbox_to_anchor": (0.0, 1.0), "borderaxespad": 0.3}
    )
    look = {
        "frameon": False,
        "fontsize": SMALL,
        "labelcolor": SECONDARY_INK,
        "ncols": 4,
        "columnspacing": 1.4,
        "handlelength": 1.2,
        "handleheight": 0.8,
        "handletextpad": 0.6,
    }
    target.legend(handles=handles, **look, **placing)


def p_value(value: float) -> str:
    """A p-value as it is written: three digits, and "under 0.001" below that, where a permutation test cannot tell values apart."""
    return "p < 0.001" if value < 0.001 else f"p = {value:.3f}"


def percent(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None or math.isnan(value) else f"{100 * value:.{digits}f}%"


def points(value: float | None) -> str:
    """A change between two shares, in percentage points with its sign."""
    return "n/a" if value is None or math.isnan(value) else f"{100 * value:+.1f} pts"


def save(figure: Figure, path: Path, title: str, subtitle: str = "") -> Path:
    """Write the figure as PNG with its title and subtitle at the top left.

    A long subtitle is wrapped, and each further line makes the figure taller: the plot keeps the
    size it was laid out with.
    """
    lines = textwrap.wrap(subtitle, width=int(figure.get_figwidth() * 16)) if subtitle else []
    _set_height(figure, figure.get_figheight() + SUBTITLE_LINE * max(0, len(lines) - 1), max(1, len(lines)))
    height = figure.get_figheight()
    figure.text(0.012, 1 - 0.17 / height, title, fontsize=TITLE, color=INK, fontweight="bold", va="top")
    if lines:
        spacing = SUBTITLE_LINE * 72 / BODY
        figure.text(
            0.012,
            1 - 0.40 / height,
            "\n".join(lines),
            fontsize=BODY,
            color=SECONDARY_INK,
            va="top",
            linespacing=spacing,
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=DPI, facecolor=SURFACE)
    return path
