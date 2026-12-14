"""The figures. Each function draws one table that the report has already written as CSV, and saves a PNG.

No number is computed here: a figure and its table always agree, and the table is the way to read
exact values.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, MaxNLocator, NullFormatter, PercentFormatter

from asu.evals.hybrids import MEASURES
from asu.report.style import (
    AXIS,
    BLUE,
    COHORT_COLOURS,
    COHORT_NAMES,
    FAMILY_COLOURS,
    FAMILY_NAMES,
    HALO,
    LIGHT_BLUE,
    MAGNITUDE,
    MUTED,
    ORANGE,
    SECONDARY_INK,
    SMALL,
    SURFACE,
    baseline,
    legend,
    make_square,
    new_figure,
    p_value,
    percent,
    percent_axis,
    quiet,
    save,
)

MEASURE_NAMES = {
    "all_found": "Every style found", "any_found": "At least one style found", "share_found": "Share of styles found",
    "jaccard": "Overlap of guesses and styles", "rank_score": "Rank score of the styles",
    "probability_on_true_styles": "Probability on the true styles",
}  # fmt: skip
REFERENCE_NAMES = {
    "published": "Published links (canon styles only)", "region": "Same world region", "hybrids": "Mixed in one building",
}  # fmt: skip
PERCENT = PercentFormatter(1, decimals=0)
PHOTO_COUNTS = [
    5,
    10,
    25,
    50,
    100,
    200,
    400,
    800,
    1600,
    3200,
]  # ticks for an axis that counts photos on a log scale


def _rows(ax, labels: list[str]) -> np.ndarray:
    """Lay out one row per label, first label at the top. Returns the row positions."""
    positions = np.arange(len(labels))[::-1]
    ax.set_yticks(positions, labels)
    ax.set_ylim(-0.7, len(labels) - 0.3)
    return positions


def _note(ax, x: float, y: float, text: str, **options) -> None:
    """Small grey text beside a mark, with a white edge so it stays readable where it crosses a line."""
    placing = {
        "xytext": options.pop("offset", (4, 0)),
        "va": "center",
        "fontsize": SMALL,
        "color": SECONDARY_INK,
    } | options
    ax.annotate(text, (x, y), textcoords="offset points", path_effects=HALO, **placing)


def _name_points(ax, notes: list[tuple[float, float, str]], marks) -> None:
    """Name some points of a scatter, the most important first.

    A name goes on the side of its mark (right, left, above or below, in that order of preference)
    where it stays on the page and covers the fewest other marks. A name that would cover another
    name on every side is left out: the table beside the figure has them all. Call this after the
    scales and limits are set. `marks` is every point drawn, as (x, y) pairs.
    """
    figure = ax.figure
    figure.draw_without_rendering()  # gives the axes their final place, so distances on the page are real
    scale = figure.dpi / 72
    gap, tall, mark = 6 * scale, 1.25 * SMALL * scale, 4 * scale
    dots = [
        (x - mark, y - mark, x + mark, y + mark)
        for x, y in (ax.transData.transform(point) for point in marks)
    ]
    names: list[tuple] = []

    def covered(box: tuple, own: tuple) -> int:
        """How much a name in this box would cover: other marks count once; other names, the tick labels and the page's edge a hundred times."""
        left, bottom, right, top = box
        hits = [
            sum(
                other != own and left < other[2] and other[0] < right and bottom < other[3] and other[1] < top
                for other in boxes
            )
            for boxes in (dots, names)
        ]
        outside = left < ax.bbox.x0 or right > figure.bbox.x1 or bottom < ax.bbox.y0 or top > ax.bbox.y1
        return hits[0] + 100 * (hits[1] + outside)

    for x, y, text in notes:
        across, up = ax.transData.transform((x, y))
        wide = 0.55 * SMALL * scale * len(text)
        sides = [
            ((across + gap, up - tall / 2, across + gap + wide, up + tall / 2), (6, 0), "left", "center"),
            ((across - gap - wide, up - tall / 2, across - gap, up + tall / 2), (-6, 0), "right", "center"),
            ((across - wide / 2, up + gap, across + wide / 2, up + gap + tall), (0, 6), "center", "bottom"),
            ((across - wide / 2, up - gap - tall, across + wide / 2, up - gap), (0, -6), "center", "top"),
        ]
        own = (across - mark, up - mark, across + mark, up + mark)
        box, offset, ha, va = min(sides, key=lambda side: covered(side[0], own))
        if covered(box, own) < 100:
            names.append(box)
            _note(ax, x, y, text, offset=offset, ha=ha, va=va)


def _dot(colour: str, label: str, marker: str = "o", filled: bool = True) -> Line2D:
    face = colour if filled else SURFACE
    return Line2D(
        [], [], marker=marker, linestyle="", color=colour, markerfacecolor=face, markersize=5, label=label
    )


def _bar(colour: str, label: str) -> Patch:
    return Patch(facecolor=colour, edgecolor="none", label=label)


def _interval(ax, low: float | None, value: float, high: float | None, y: float, colour: str = BLUE) -> None:
    """A value as a dot on the line of its interval."""
    if not pd.isna(low) and not pd.isna(high):
        ax.plot([low, high], [y, y], color=colour, linewidth=2, solid_capstyle="round")
    ax.plot(value, y, "o", color=colour, markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5)


def _whole_steps(low: float, high: float) -> tuple[float, float]:
    """Limits for a share that start and end on a multiple of 5%, with room beside the values."""
    return max(0.0, np.floor(low * 20 - 1) / 20), min(1.0, np.ceil(high * 20 + 1) / 20)


def training_curves(history: list[dict], path: Path, name: str) -> Path:
    frame = pd.DataFrame(history)
    figure, axes = new_figure(7.5, 3.5, 1, 2)
    for ax, column, label in zip(axes, ("loss", "accuracy"), ("Loss", "Accuracy")):
        quiet(ax, grid="y")
        for split, colour, series in (("train", BLUE, "training"), ("val", ORANGE, "validation")):
            ax.plot(
                frame["epoch"],
                frame[f"{split}_{column}"],
                color=colour,
                linewidth=2,
                solid_capstyle="round",
                label=series,
            )
            ax.plot(
                frame["epoch"].iloc[-1],
                frame[f"{split}_{column}"].iloc[-1],
                "o",
                color=colour,
                markersize=6,
                markeredgecolor=SURFACE,
                markeredgewidth=1.5,
            )
        for first_epoch in frame.groupby("phase", sort=False)["epoch"].min().iloc[1:]:
            ax.axvline(first_epoch - 0.5, color=AXIS, linewidth=0.6)
        ax.set_ylabel(label)
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if column == "accuracy":
            ax.yaxis.set_major_formatter(PERCENT)
    legend(axes[0])
    return save(
        figure,
        path,
        f"Training of {name}",
        "A vertical line marks where another group of layers starts to train.",
    )


def model_comparison(table: pd.DataFrame, path: Path, split: str) -> Path:
    """Top-1 accuracy per model with its interval; recipes not trained yet are listed without a mark."""
    measured = table[table["status"] == "measured"]
    rows = pd.concat([measured, table[table["status"] != "measured"]])
    figure, (ax,) = new_figure(7.5, 1.4 + 0.27 * len(rows))
    positions = _rows(ax, rows["run"].tolist())
    for y, row in zip(positions, rows.itertuples()):
        if row.status != "measured":
            ax.annotate(
                row.status,
                (0, y),
                xycoords=("axes fraction", "data"),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=SMALL,
                color=SECONDARY_INK,
                style="italic",
            )
            continue
        _interval(ax, row.top1_low, row.top1, row.top1_high, y, FAMILY_COLOURS.get(row.family, MUTED))
        _note(ax, row.top1 if pd.isna(row.top1_high) else row.top1_high, y, percent(row.top1), offset=(7, 0))
    values = (
        measured[["top1", "top1_low", "top1_high"]] if len(measured) else pd.DataFrame({"top1": [0.0, 1.0]})
    )
    percent_axis(ax, *_whole_steps(values.min().min(), values.max().max()))
    ax.set_xlabel("Top-1 accuracy")
    families = [family for family in FAMILY_COLOURS if family in set(measured["family"])]
    if len(families) > 1:
        legend(ax, [_dot(FAMILY_COLOURS[family], FAMILY_NAMES[family]) for family in families])
    return save(
        figure,
        path,
        "Models compared",
        f"Top-1 accuracy on the {split} split. Lines are 95% intervals from resampling buildings.",
    )


def recall_by_style(styles: pd.DataFrame, path: Path, name: str, split: str) -> Path:
    """Recall per style, best first, coloured by cohort."""
    figure, (ax,) = new_figure(7.5, 1.2 + 0.19 * len(styles))
    positions = _rows(ax, styles["name"].tolist())
    ax.barh(
        positions,
        styles["recall"],
        height=0.62,
        color=[COHORT_COLOURS.get(cohort, MUTED) for cohort in styles["cohort"]],
        zorder=2,
    )
    for y, row in zip(positions, styles.itertuples()):
        _note(ax, row.recall, y, f"{100 * row.recall:.0f}%  ({row.images})")
    baseline(ax)
    ax.set_xlim(0, 1.12)
    ax.xaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1]))
    ax.xaxis.set_major_formatter(PERCENT)
    ax.set_xlabel("Share of the style's photos named correctly (photos measured in brackets)")
    cohorts = [cohort for cohort in COHORT_COLOURS if cohort in set(styles["cohort"])]
    if len(cohorts) > 1:
        legend(ax, [_bar(COHORT_COLOURS[cohort], COHORT_NAMES[cohort]) for cohort in cohorts])
    return save(figure, path, "Recall per style", f"{name}, {split} split.")


def recall_against_training(styles: pd.DataFrame, path: Path, name: str, split: str) -> Path:
    """Recall against the number of training photos; a triangle marks a style where one site is half the photos or more."""
    figure, (ax,) = new_figure(7.5, 4.8)
    quiet(ax, grid="both")
    styles = styles.assign(
        train_images=styles["train_images"].clip(lower=1)
    )  # a log scale has no place for zero
    one_site = styles["largest_site_share"] >= 0.5
    for cohort, colour in COHORT_COLOURS.items():
        for marker, part in (
            ("o", styles[(styles["cohort"] == cohort) & ~one_site]),
            ("^", styles[(styles["cohort"] == cohort) & one_site]),
        ):
            ax.scatter(
                part["train_images"],
                part["recall"],
                s=42,
                marker=marker,
                color=colour,
                edgecolor=SURFACE,
                linewidth=1.2,
                zorder=3,
            )
    ax.set_xscale("log")
    first = max([tick for tick in PHOTO_COUNTS if tick <= styles["train_images"].min()], default=1)
    last = min(
        [tick for tick in PHOTO_COUNTS if tick >= styles["train_images"].max()],
        default=styles["train_images"].max(),
    )
    ax.set_xlim(first / 1.12, last * 1.12)  # the axis starts and ends on a labelled tick
    ax.xaxis.set_major_locator(FixedLocator(PHOTO_COUNTS))
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:.0f}")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(-0.05, 1.05)
    ax.yaxis.set_major_formatter(PERCENT)
    ax.set_xlabel("Training photos of the style")
    ax.set_ylabel("Recall")
    handles = [
        _dot(colour, COHORT_NAMES[cohort])
        for cohort, colour in COHORT_COLOURS.items()
        if cohort in set(styles["cohort"])
    ]
    handles += [
        _dot(SECONDARY_INK, "one site is under half the photos"),
        _dot(SECONDARY_INK, "one site is half the photos or more", "^"),
    ]
    legend(ax, handles)
    worth_naming = styles[one_site | (styles["recall"] < 0.5)].nsmallest(12, "recall")
    _name_points(
        ax,
        [(row.train_images, row.recall, row.name) for row in worth_naming.itertuples()],
        styles[["train_images", "recall"]].to_numpy(),
    )
    return save(figure, path, "Recall against training photos", f"{name}, {split} split. One mark per style.")


def slices(table: pd.DataFrame, path: Path, name: str, split: str) -> Path:
    """Top-1 accuracy on parts of the split, each with its interval."""
    figure, (ax,) = new_figure(7.5, 1.3 + 0.27 * len(table))
    positions = _rows(ax, [f"{row.slice}  ({row.images})" for row in table.itertuples()])
    for y, row in zip(positions, table.itertuples()):
        _interval(ax, row.low, row.top1, row.high, y)
        _note(ax, row.high, y, percent(row.top1), offset=(7, 0))
    percent_axis(ax, *_whole_steps(table["low"].min(), table["high"].max()))
    ax.set_xlabel("Top-1 accuracy (photos in brackets)")
    return save(
        figure,
        path,
        "Accuracy on parts of the data",
        f"{name}, {split} split. Lines are 95% intervals from resampling buildings.",
    )


def confusion_heatmap(
    confusion: np.ndarray, names: list[str], order: list[int], path: Path, name: str, scope: str
) -> Path:
    """Where each style's errors go: the share of the style given to each other style. Correct guesses are left grey."""
    rates = confusion / np.maximum(confusion.sum(axis=1, keepdims=True), 1e-12)
    rates = np.ma.masked_where(np.eye(len(names), dtype=bool), rates)[np.ix_(order, order)]
    figure, (ax,) = new_figure(8.0, 8.2)
    quiet(ax, grid="")
    image = ax.imshow(
        rates,
        cmap=MAGNITUDE.with_extremes(bad="#efefef"),
        vmin=0,
        vmax=max(float(rates.max()), 0.05),
        aspect="auto",
    )
    labels = [names[n] for n in order]
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=5.5)
    ax.set_yticks(range(len(labels)), labels, fontsize=5.5)
    ax.set_xticks(np.arange(-0.5, len(labels)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels)), minor=True)
    ax.grid(True, which="minor", color=SURFACE, linewidth=0.5)
    ax.set_xlabel("Guessed style")
    ax.set_ylabel("True style")
    bar = figure.colorbar(image, ax=ax, shrink=0.45, aspect=30, pad=0.015, format=PERCENT)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=SMALL, labelcolor=SECONDARY_INK)
    bar.set_label("Share of the true style's buildings", fontsize=SMALL, color=SECONDARY_INK)
    make_square(figure, ax)
    return save(
        figure,
        path,
        "Where the errors go",
        f"{name}, {scope}. Every building counts once. Styles that are confused with each other sit side by side.",
    )


def largest_confusions(pairs: pd.DataFrame, names: dict[str, str], path: Path, name: str, scope: str) -> Path:
    """The most confused pairs of styles; blue where a reference treats the two as related."""
    figure, (ax,) = new_figure(7.5, 1.5 + 0.24 * len(pairs))
    positions = _rows(
        ax,
        [
            f"{names.get(row.style_a, row.style_a)} and {names.get(row.style_b, row.style_b)}"
            for row in pairs.itertuples()
        ],
    )
    related = pairs["related_by"] != ""
    ax.barh(positions, pairs["errors"], height=0.62, color=np.where(related, BLUE, MUTED), zorder=2)
    digits = 0 if (pairs["errors"] % 1 == 0).all() else 1  # whole numbers when the matrix counts photos
    for y, row in zip(positions, pairs.itertuples()):
        _note(
            ax,
            row.errors,
            y,
            f"{row.errors:.{digits}f}"
            + (f"   {row.related_by.replace('|', ', ').replace('_', ' ')}" if row.related_by else ""),
        )
    baseline(ax)
    ax.set_xlim(0, pairs["errors"].max() * 1.5 if len(pairs) else 1)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.set_xlabel("Buildings of one style named as the other")
    legend(
        ax,
        [
            _bar(BLUE, "an outside reference relates the two (named after the count)"),
            _bar(MUTED, "no reference does"),
        ],
    )
    return save(
        figure, path, "The most confused pairs of styles", f"{name}, {scope}. Every building counts once."
    )


def related_errors(table: pd.DataFrame, path: Path, name: str, scope: str) -> Path:
    """Per reference: the share of errors that land on a related style, against the share expected by chance."""
    table = table.dropna(subset=["share_on_related"])
    figure, (ax,) = new_figure(7.5, 1.7 + 0.34 * len(table))
    positions = _rows(
        ax,
        [
            f"{REFERENCE_NAMES.get(row.reference, row.reference)}  ({row.related_pairs} pairs)"
            for row in table.itertuples()
        ],
    )
    for y, row in zip(positions, table.itertuples()):
        ax.plot([row.by_chance, row.share_on_related], [y, y], color=MUTED, linewidth=2, zorder=2)
        ax.plot(
            row.by_chance,
            y,
            "o",
            color=LIGHT_BLUE,
            markersize=7,
            markeredgecolor=SURFACE,
            markeredgewidth=1.5,
            zorder=3,
        )
        ax.plot(
            row.share_on_related,
            y,
            "o",
            color=BLUE,
            markersize=7,
            markeredgecolor=SURFACE,
            markeredgewidth=1.5,
            zorder=3,
        )
        against_chance = "" if pd.isna(row.times_chance) else f", {row.times_chance:.1f} times chance"
        _note(
            ax,
            max(row.share_on_related, row.by_chance),
            y,
            f"{percent(row.share_on_related)}{against_chance}, {p_value(row.p_value)}",
            offset=(8, 0),
        )
    highest = table[["share_on_related", "by_chance"]].max().max() if len(table) else 0.5
    percent_axis(ax, 0.0, min(1.0, np.ceil(highest * 20 + 5) / 20))
    ax.set_xlabel("Share of all errors that land on a related style")
    legend(ax, [_dot(LIGHT_BLUE, "by chance"), _dot(BLUE, "observed")])
    subtitle = f"{name}, {scope}. One row per outside reference; every building counts once. Chance: the reference's links attached to the styles at random, within each cohort."
    return save(figure, path, "Do errors land on related styles?", subtitle)


def style_tree(
    linkage: np.ndarray, names: list[str], cohorts: list[str], path: Path, name: str, scope: str
) -> Path:
    """The styles as the model groups them: the further left two styles join, the more it confuses them."""
    from scipy.cluster.hierarchy import dendrogram

    figure, (ax,) = new_figure(7.5, 1.3 + 0.19 * len(names))
    quiet(ax, grid="")
    tree = dendrogram(
        linkage,
        orientation="right",
        labels=names,
        ax=ax,
        link_color_func=lambda _: SECONDARY_INK,
        leaf_font_size=SMALL,
    )
    for collection in ax.collections:
        collection.set_linewidth(0.8)
    heights = 5 + 10 * np.arange(len(names))
    ax.scatter(
        np.zeros(len(names)),
        heights,
        s=22,
        color=[COHORT_COLOURS.get(cohorts[leaf], MUTED) for leaf in tree["leaves"]],
        zorder=3,
        clip_on=False,
    )
    ax.tick_params(axis="y", labelsize=SMALL, labelcolor=SECONDARY_INK, pad=6)
    ax.set_xticks([])
    ax.set_xlabel("Two styles that join further to the left give each other more probability")
    present = [cohort for cohort in COHORT_COLOURS if cohort in set(cohorts)]
    if len(present) > 1:
        legend(ax, [_dot(COHORT_COLOURS[cohort], COHORT_NAMES[cohort]) for cohort in present])
    return save(
        figure, path, "Styles as the model groups them", f"{name}, {scope}. Every building counts once."
    )


def hybrid_summary(hybrids: dict, path: Path, name: str) -> Path:
    """Mixed-style recovery: every measure over all buildings, with its interval."""
    figure, (ax,) = new_figure(7.5, 3.2)
    everything = hybrids["all"]
    positions = _rows(ax, [MEASURE_NAMES[measure] for measure in MEASURES])
    for y, measure in zip(positions, MEASURES):
        low, high = everything.get("intervals", {}).get(measure, [everything[measure]] * 2)
        _interval(ax, low, everything[measure], high, y)
        _note(ax, high, y, percent(everything[measure], 0), offset=(7, 0))
    ax.set_xlim(0, 1.1)
    ax.xaxis.set_major_locator(FixedLocator([0, 0.5, 1]))
    ax.xaxis.set_major_formatter(PERCENT)
    subtitle = f"{name}, {everything['buildings']} buildings. A building's top guesses (as many as it has styles) against the styles its sources name."
    return save(figure, path, "Can it see mixed styles?", subtitle)


def hybrid_ranks(buildings: pd.DataFrame, path: Path, name: str) -> Path:
    """Per building, the rank the model gave each of its true styles. A filled mark is within the top guesses."""
    buildings = (
        buildings.assign(mean_rank=buildings["rank_of_true"].map(np.mean))
        .sort_values("mean_rank")
        .reset_index(drop=True)
    )
    half = (len(buildings) + 1) // 2
    figure, axes = new_figure(7.5, 1.5 + 0.165 * half, 1, 2)
    for ax, part in zip(axes, (buildings.iloc[:half], buildings.iloc[half:])):
        labels = [
            row.building if len(row.building) <= 34 else row.building[:32] + "..."
            for row in part.itertuples()
        ]
        positions = _rows(
            ax, labels + [""] * (half - len(part))
        )  # both columns on the same rows, also when the second is one short
        for y, row in zip(positions, part.itertuples()):
            ax.plot(
                [min(row.rank_of_true), max(row.rank_of_true)], [y, y], color=MUTED, linewidth=1, zorder=2
            )
            for rank in row.rank_of_true:
                found = rank <= len(row.styles)
                ax.plot(
                    rank,
                    y,
                    "o",
                    markersize=5,
                    color=BLUE if found else SECONDARY_INK,
                    markerfacecolor=BLUE if found else SURFACE,
                    markeredgewidth=1,
                    zorder=3,
                )
        ax.set_xscale("log")
        ax.set_xlim(0.8, 50)
        ax.xaxis.set_major_locator(FixedLocator([1, 2, 3, 5, 10, 20, 45]))
        ax.xaxis.set_major_formatter(lambda value, _: f"{value:.0f}")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis="y", labelsize=6)
        ax.set_xlabel("Rank the model gave each true style")
    legend(axes[0], [_dot(BLUE, "within the top guesses"), _dot(SECONDARY_INK, "missed", filled=False)])
    return save(
        figure,
        path,
        "Mixed-style buildings, one by one",
        f"{name}. Best recovered first; a building has as many top guesses as it has styles.",
    )


def calibration_curve(calibration: dict, path: Path, name: str, split: str) -> Path:
    """How often the model is right at each level of stated confidence."""
    bins = pd.DataFrame(calibration["bins"])
    figure, (ax,) = new_figure(4.6, 4.5)
    quiet(ax, grid="both")
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, zorder=2)
    ax.plot(
        bins["confidence"],
        bins["accuracy"],
        color=BLUE,
        linewidth=2,
        marker="o",
        markersize=6,
        markeredgecolor=SURFACE,
        markeredgewidth=1.5,
        zorder=3,
    )
    _note(ax, 0.62, 0.62, "perfectly calibrated", offset=(8, -9))
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_aspect("equal")
    ax.xaxis.set_major_formatter(PERCENT)
    ax.yaxis.set_major_formatter(PERCENT)
    ax.set_xlabel("Probability of the top guess")
    ax.set_ylabel("Share of those guesses that are right")
    return save(
        figure,
        path,
        "Confidence against accuracy",
        f"{name}, {split} split. Calibration error {percent(calibration['expected_calibration_error'])}.",
    )
