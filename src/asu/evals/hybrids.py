"""Mixed-style recovery: do a building's top guesses cover every style its sources name?

A building's probabilities are the mean over its photos. Its top k guesses (k = the number of true
styles) are compared with the k styles the sources name.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from asu.evals.intervals import DRAWS, SEED, percentile_interval

MEASURES = ["all_found", "any_found", "share_found", "probability_on_true_styles", "rank_score", "jaccard"]
# Styles whose buildings are also reported apart: Colonial is mostly Spanish and Portuguese colonial building in
# training, while several mixed-style buildings carry it for British, Dutch or German colonial work. Those buildings
# get their own line, so the mismatch is not hidden in the average.
REPORTED_APART = ("colonial",)


def hybrid_building_metrics(probabilities: np.ndarray, truth: list[int]) -> dict:
    """One building: probabilities (already averaged over its photos) against its k true styles.

    `rank_score` is the mean of 1 / rank over the true styles, divided by the most it can be
    (the true styles being the top k guesses), so that it runs from near 0 to 1 whatever k is.
    """
    k = len(truth)
    ranked = np.argsort(-probabilities)
    top_k = set(ranked[:k].tolist())
    hits = len(top_k & set(truth))
    rank_of = {int(style): position + 1 for position, style in enumerate(ranked)}
    return {
        "top_k": [int(n) for n in ranked[:k]],
        "all_found": hits == k,
        "any_found": hits > 0,
        "share_found": hits / k,
        "probability_on_true_styles": float(np.mean([probabilities[n] for n in truth])),
        "rank_score": float(np.mean([1 / rank_of[n] for n in truth]) / np.mean(1 / np.arange(1, k + 1))),
        "jaccard": hits / len(top_k | set(truth)),
    }


def hybrid_table(
    hybrids: pd.DataFrame, probability_of: dict[str, np.ndarray], classes: list[str], trained: set[str]
) -> pd.DataFrame:
    """One row per building that has photos scored and whose styles the model has classes for.

    hybrids has building, styles (list) and images (list of paths);
    probability_of maps an image path to its class probabilities. `trained` is the set of styles
    that had training images: a building with a style outside it is flagged, because the model
    cannot name a style it never saw.
    """
    index = {key: n for n, key in enumerate(classes)}
    rows = []
    for building in hybrids.itertuples():
        photos = [probability_of[path] for path in building.images if path in probability_of]
        if not photos or not set(building.styles) <= set(index):
            continue
        mean = np.mean(photos, axis=0)
        result = hybrid_building_metrics(mean, [index[style] for style in building.styles])
        rows.append(
            {
                "building": building.building, "styles": list(building.styles),
                "guessed": [classes[n] for n in result.pop("top_k")],
                "top5": [[classes[n], round(float(mean[n]), 4)] for n in np.argsort(-mean)[:5]],
                "rank_of_true": [int((mean > mean[index[style]]).sum()) + 1 for style in building.styles],
                "all_styles_trained": set(building.styles) <= trained, **result,
            }
        )  # fmt: skip
    return pd.DataFrame(rows)


def _summary(part: pd.DataFrame, intervals: bool = False) -> dict:
    if not len(part):
        return {"buildings": 0}
    summary = {"buildings": len(part)} | {name: round(float(part[name].mean()), 4) for name in MEASURES}
    if intervals:  # buildings are the unit here, so they are resampled directly
        draws = np.random.default_rng(SEED).integers(0, len(part), size=(DRAWS, len(part)))
        values = part[MEASURES].to_numpy(dtype=float)
        summary["intervals"] = {
            name: [round(bound, 4) for bound in percentile_interval(values[draws, n].mean(axis=1))]
            for n, name in enumerate(MEASURES)
        }
    return summary


def style_recovery(table: pd.DataFrame) -> dict:
    """Per style: in how many buildings it is one of the true styles, and in what share of them it was guessed."""
    found: dict[str, list[bool]] = {}
    for row in table.itertuples():
        for style in row.styles:
            found.setdefault(style, []).append(style in row.guessed)
    return {
        style: {"buildings": len(hits), "found": round(float(np.mean(hits)), 4)}
        for style, hits in sorted(found.items())
    }


def hybrid_metrics(
    hybrids: pd.DataFrame, probability_of: dict[str, np.ndarray], classes: list[str], trained: set[str]
) -> dict:
    """Mixed-style recovery over the mixed-style buildings: overall, by number of styles and by style."""
    table = hybrid_table(hybrids, probability_of, classes, trained)
    if not len(table):
        return {
            "all": {"buildings": 0},
            "styles_all_trained": {"buildings": 0},
            "by_number_of_styles": {},
            "by_style": {},
            "apart": {},
            "buildings": [],
        }
    return {
        "all": _summary(table, intervals=True),
        "styles_all_trained": _summary(table[table["all_styles_trained"]]),
        "by_number_of_styles": {
            int(k): _summary(part) for k, part in table.groupby(table["styles"].map(len))
        },
        "by_style": style_recovery(table),
        "apart": {
            style: {"with": _summary(table[has]), "without": _summary(table[~has])}
            for style in REPORTED_APART
            for has in [table["styles"].map(lambda styles, style=style: style in styles)]
        },
        "buildings": table.to_dict("records"),
    }
