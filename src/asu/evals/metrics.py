"""Single-style accuracy from several angles.

Besides the usual per-image figures: accuracy per building (every building counts once, however
often it was photographed), per cohort, per level of label evidence, on black-and-white photos, and
how well the stated confidence matches how often the model is right.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from asu.evals.intervals import difference_interval, macro_interval, mean_interval

BLACK_AND_WHITE_BELOW = 15.0  # mean saturation (0-255) under which a photo counts as black-and-white
LABEL_TIERS = {
    "sourced": "sourced",
    "agrees": "wikidata",
    "compatible": "wikidata",
    "wikidata": "wikidata",
    "": "folder only",
}


def right_and_guess(
    rows: pd.DataFrame, probabilities: np.ndarray, classes: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(label index, guessed index, whether the guess is right) per image."""
    labels = rows["style"].map({key: n for n, key in enumerate(classes)}).to_numpy()
    guessed = probabilities.argmax(axis=1)
    return labels, guessed, guessed == labels


def calibration(probabilities: np.ndarray, right: np.ndarray, bins: int = 10) -> dict:
    """Expected calibration error, and per confidence bin how sure the model was against how often it was right."""
    confidence = probabilities.max(axis=1)
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(confidence, edges[1:-1]), 0, bins - 1)
    table, error = [], 0.0
    for n in range(bins):
        inside = which == n
        if inside.any():
            sure, correct = float(confidence[inside].mean()), float(right[inside].mean())
            error += inside.mean() * abs(sure - correct)
            table.append(
                {
                    "from": round(float(edges[n]), 2),
                    "images": int(inside.sum()),
                    "confidence": round(sure, 4),
                    "accuracy": round(correct, 4),
                }
            )
    return {
        "expected_calibration_error": round(float(error), 4),
        "mean_confidence": round(float(confidence.mean()), 4),
        "bins": table,
    }


def style_metrics(
    rows: pd.DataFrame, probabilities: np.ndarray, classes: list[str], intervals: bool = True
) -> dict:
    """Accuracy on single-style images.

    rows needs style, cohort, scene_group and label_check (and saturation, if black-and-white
    photos are to be reported apart), in the same order as probabilities. Intervals are 95%, from
    resampling buildings.
    """
    labels, guessed, right = right_and_guess(rows, probabilities, classes)
    in_top3 = (np.argsort(-probabilities, axis=1)[:, :3] == labels[:, None]).any(axis=1)
    frame = rows.assign(right=right, predicted=[classes[n] for n in guessed]).reset_index(drop=True)

    per_style = {}
    for style, group in frame.groupby("style"):
        predicted_as = (frame["predicted"] == style).sum()
        # ties go to the first style in alphabetical order, so the result is the same on every machine
        wrong = (
            group.loc[~group["right"], "predicted"]
            .value_counts()
            .sort_index()
            .sort_values(ascending=False, kind="stable")
        )
        recall = float(group["right"].mean())
        precision = float((group["right"]).sum() / predicted_as) if predicted_as else 0.0
        per_style[style] = {
            "images": len(group),
            "buildings": int(group["scene_group"].nunique()),
            "recall": round(recall, 4),
            "precision": round(precision, 4),
            "f1": round(2 * recall * precision / (recall + precision), 4) if recall + precision else 0.0,
            "most_confused_with": wrong.index[0] if len(wrong) else "",
        }
    confusions = (
        frame[~frame["right"]]
        .groupby(["style", "predicted"])
        .size()
        .sort_values(ascending=False, kind="stable")
        .head(20)
    )  # ties by name
    confirmed = frame[frame["label_check"].isin(["agrees", "sourced"])]
    tier = frame["label_check"].map(LABEL_TIERS).fillna("folder only")
    results = {
        "images": len(frame),
        "top1": round(float(right.mean()), 4),
        "top3": round(float(in_top3.mean()), 4),
        "mean_recall_over_styles": round(float(np.mean([s["recall"] for s in per_style.values()])), 4),
        "mean_f1_over_styles": round(float(np.mean([s["f1"] for s in per_style.values()])), 4),
        "top1_per_building": round(float(frame.groupby(["style", "scene_group"])["right"].mean().mean()), 4),
        "buildings": int(frame.groupby(["style", "scene_group"]).ngroups),
        "top1_by_cohort": {
            cohort: round(float(group["right"].mean()), 4) for cohort, group in frame.groupby("cohort")
        },
        "top1_on_confirmed_labels": round(float(confirmed["right"].mean()), 4) if len(confirmed) else None,
        "images_with_confirmed_labels": len(confirmed),
        "top1_by_label_evidence": {
            name: {"images": len(group), "top1": round(float(group["right"].mean()), 4)}
            for name, group in frame.groupby(tier)
        },
        "calibration": calibration(probabilities, right),
        "by_style": per_style,
        "largest_confusions": [
            {
                "true": true,
                "predicted": guess,
                "images": int(count),
                "share_of_true": round(count / per_style[true]["images"], 3),
            }
            for (true, guess), count in confusions.items()
        ],
    }
    if "saturation" in frame:
        grey = frame["saturation"] < BLACK_AND_WHITE_BELOW
        results["top1_by_colour"] = {
            name: {
                "images": int(part.sum()),
                "top1": round(float(frame.loc[part, "right"].mean()), 4) if part.any() else None,
            }
            for name, part in (("black_and_white", grey), ("colour", ~grey))
        }
    if intervals and len(frame):
        buildings = frame["scene_group"].to_numpy()
        results["intervals"] = {
            "top1": _rounded(mean_interval(right, buildings)),
            "top3": _rounded(mean_interval(in_top3, buildings)),
            "mean_recall_over_styles": _rounded(macro_interval(right, frame["style"], buildings)),
        }
        cohorts = sorted(frame["cohort"].unique())
        if cohorts == ["added20", "canon25"]:
            results["cohort_gap"] = dict(
                zip(
                    ("added20_minus_canon25", "low", "high"),
                    _rounded(difference_interval(right, frame["cohort"] == "added20", buildings)),
                )
            )
    return results


def _rounded(values: tuple[float, ...]) -> list[float]:
    return [round(float(value), 4) for value in values]
