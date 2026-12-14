"""Question 1: are the 20 added styles learned as well as the 25 canon styles?

The comparison has a catch that no analysis here removes: every added style comes from one
collection and every canon style from another, so a gap between the cohorts can come from how the
photos were collected as much as from the styles. What can be checked is whether a gap is
explained by things that are measured: how many training photos a style has, and how much of the
style is one site.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from asu.evals.intervals import SEED, percentile_interval
from asu.evals.metrics import right_and_guess


def training_profile(manifest: pd.DataFrame) -> pd.DataFrame:
    """Per style, what the model was given: photos, buildings, and the share of photos that show the largest site."""
    train = manifest[manifest["split"] == "train"]
    per_scene = train.groupby(["style", "scene_group"]).size()
    return pd.DataFrame(
        {
            "train_images": train.groupby("style").size(),
            "train_buildings": per_scene.groupby("style").size(),
            "largest_site_share": (per_scene.groupby("style").max() / per_scene.groupby("style").sum()).round(
                4
            ),
        }
    ).rename_axis("style")


def style_table(
    manifest: pd.DataFrame,
    rows: pd.DataFrame,
    probabilities: np.ndarray,
    classes: list[str],
    styles: pd.DataFrame,
) -> pd.DataFrame:
    """One row per style: what it was trained on and how it scored on `rows`, sorted by recall."""
    _, guessed, right = right_and_guess(rows, probabilities, classes)
    frame = pd.DataFrame(
        {"style": rows["style"].to_numpy(), "right": right, "scene_group": rows["scene_group"].to_numpy()}
    )
    guesses = pd.Series(np.array(classes)[guessed]).value_counts()
    hits = frame.groupby("style")["right"].sum()
    scored = pd.DataFrame(
        {
            "images": frame.groupby("style").size(),
            "buildings": frame.groupby("style")["scene_group"].nunique(),
            "recall": frame.groupby("style")["right"].mean(),
            "precision": hits / guesses.reindex(hits.index).fillna(0).replace(0, np.nan),
        }
    )
    scored["precision"] = scored["precision"].fillna(0.0)
    both = scored["recall"] + scored["precision"]
    scored["f1"] = (2 * scored["recall"] * scored["precision"] / both.replace(0, np.nan)).fillna(0.0)
    about = styles.set_index("key")[[column for column in ("name", "cohort", "region") if column in styles]]
    table = (
        about.join(training_profile(manifest)).join(scored, how="inner").rename_axis("style").reset_index()
    )
    return table.sort_values("recall", ascending=False).round(4).reset_index(drop=True)


def adjusted_gap(table: pd.DataFrame, draws: int = 2000, seed: int = SEED) -> dict:
    """The cohort gap in per-style recall once training size and site concentration are accounted for.

    Fits recall = a + b * log10(training photos) + c * largest-site share + d * (style is one of
    the added 20) over the styles, by least squares. d is the gap between two styles with the same
    number of training photos and the same concentration; its interval resamples styles.
    """
    table = table.dropna(subset=["recall", "train_images", "largest_site_share"])
    added = (table["cohort"] == "added20").to_numpy(dtype=float)
    design = np.column_stack(
        [np.ones(len(table)), np.log10(table["train_images"]), table["largest_site_share"], added]
    )
    recall = table["recall"].to_numpy(dtype=float)

    def fit(pick: np.ndarray) -> np.ndarray:
        if added[pick].min() == added[pick].max():
            return np.full(
                design.shape[1], np.nan
            )  # a resample of the styles that holds one cohort has no gap to fit
        return np.linalg.lstsq(design[pick], recall[pick], rcond=None)[0]

    if len(table) < 5 or added.min() == added.max():
        return {"styles": len(table), "adjusted_gap": None}  # one cohort only, or too few styles to fit
    everything = np.arange(len(table))
    coefficients = fit(everything)
    rng = np.random.default_rng(seed)
    low, high = percentile_interval(
        np.array([fit(rng.choice(everything, len(everything)))[3] for _ in range(draws)])
    )
    raw = float(recall[added == 1].mean() - recall[added == 0].mean())
    return {
        "styles": len(table),
        "raw_gap_in_mean_recall": round(raw, 4),
        "adjusted_gap": round(float(coefficients[3]), 4),
        "adjusted_gap_interval": [round(low, 4), round(high, 4)],
        "per_tenfold_more_training_photos": round(float(coefficients[1]), 4),
        "per_unit_of_largest_site_share": round(float(coefficients[2]), 4),
    }


def cohort_table(table: pd.DataFrame) -> pd.DataFrame:
    """Per cohort: styles, photos and buildings measured, and recall averaged over its styles."""
    grouped = table.groupby("cohort")
    return pd.DataFrame(
        {
            "styles": grouped.size(),
            "images": grouped["images"].sum(),
            "buildings": grouped["buildings"].sum(),
            "median_train_images": grouped["train_images"].median(),
            "mean_recall": grouped["recall"].mean().round(4),
            "lowest_recall": grouped["recall"].min().round(4),
            "styles_under_half": grouped["recall"].agg(lambda recall: int((recall < 0.5).sum())),
        }
    ).reset_index()
