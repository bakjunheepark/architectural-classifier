"""Models side by side: one table over every run, and a paired test between two of them."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from asu.evals.evaluate import check_data
from asu.evals.intervals import paired_interval, sign_test
from asu.evals.metrics import right_and_guess
from asu.evals.predictions import load_scored


def finished_runs(runs_dir: Path) -> list[Path]:
    """Run folders that have a record of what was trained, by name."""
    return sorted(path.parent for path in runs_dir.glob("*/run.json")) if runs_dir.exists() else []


def run_row(run_dir: Path, split: str = "val") -> dict:
    """One line of the comparison table: what the run is, and its headline numbers on a split if measured."""
    record = json.loads((run_dir / "run.json").read_text())
    settings = record.get("settings", {})
    row = {
        "run": run_dir.name, "recipe": record["recipe"], "family": record.get("family", ""), "status": "trained",
        "parameters_millions": round(record.get("parameters", 0) / 1e6, 1), "image_size": settings.get("image_size"),
        "cohort": record.get("cohort") or "", "seed": record.get("seed"), "data": record.get("data", ""),
        "train_images": record.get("train_images"), "minutes": round(record["seconds"] / 60, 1) if record.get("seconds") else None,
    }  # fmt: skip
    metrics_path = run_dir / f"metrics_{split}.json"
    if not metrics_path.exists():
        return row | {"status": "trained, not measured"}
    metrics = json.loads(metrics_path.read_text())
    styles, hybrids = metrics["styles"], metrics.get("hybrids", {}).get("all", {})
    low, high = styles.get("intervals", {}).get("top1", [None, None])
    row |= {
        "status": "measured", "split": split, "images": styles["images"],
        "top1": styles["top1"], "top1_low": low, "top1_high": high, "top3": styles["top3"],
        "mean_recall_over_styles": styles["mean_recall_over_styles"], "mean_f1_over_styles": styles["mean_f1_over_styles"],
        "top1_per_building": styles["top1_per_building"],
        "top1_canon25": styles["top1_by_cohort"].get("canon25"), "top1_added20": styles["top1_by_cohort"].get("added20"),
        "calibration_error": styles.get("calibration", {}).get("expected_calibration_error"),
        "hybrid_buildings": hybrids.get("buildings"), "hybrid_all_found": hybrids.get("all_found"),
        "hybrid_any_found": hybrids.get("any_found"), "hybrid_jaccard": hybrids.get("jaccard"),
    }  # fmt: skip
    return row


def comparison_table(
    run_dirs: list[Path], split: str = "val", planned: dict[str, str] | None = None
) -> pd.DataFrame:
    """Every run, best first. `planned` (recipe name -> family) adds a "not trained" line for each recipe without a run."""
    rows = [run_row(run_dir, split) for run_dir in run_dirs]
    have = {row["recipe"] for row in rows if not row["cohort"]}
    rows += [
        {"run": name, "recipe": name, "family": family, "status": "not trained"}
        for name, family in (planned or {}).items()
        if name not in have
    ]
    table = pd.DataFrame(rows)
    if "top1" not in table:
        table["top1"] = np.nan
    return table.sort_values("top1", ascending=False, na_position="last", kind="stable").reset_index(
        drop=True
    )


def paired_difference(run_a: Path, run_b: Path, manifest: pd.DataFrame, split: str = "val") -> dict:
    """Is run_a more accurate than run_b on the images both were scored on?

    The interval resamples buildings; the p-value is the exact sign test over the buildings on
    which one of the two is right more often than the other.
    """
    for run_dir in (run_a, run_b):
        check_data(json.loads((run_dir / "run.json").read_text()), manifest)
    rows_a, scores_a, classes_a = load_scored(run_a, manifest, split)
    rows_b, scores_b, classes_b = load_scored(run_b, manifest, split)
    place_b = {image_id: n for n, image_id in enumerate(rows_b["image_id"])}
    in_both = rows_a["image_id"].isin(place_b).to_numpy()
    shared = rows_a[in_both].reset_index(drop=True)
    _, _, right_a = right_and_guess(shared, scores_a[in_both], classes_a)
    _, _, right_b = right_and_guess(
        shared, scores_b[[place_b[image_id] for image_id in shared["image_id"]]], classes_b
    )
    buildings = shared["scene_group"].to_numpy()
    difference, low, high = paired_interval(right_a, right_b, buildings)
    a_better, b_better, p_value = sign_test(right_a, right_b, buildings)
    return {
        "a": run_a.name, "b": run_b.name, "split": split, "images": len(shared),
        "top1_a": round(float(right_a.mean()), 4), "top1_b": round(float(right_b.mean()), 4),
        "a_minus_b": round(difference, 4), "low": round(low, 4), "high": round(high, 4),
        "buildings_a_better": a_better, "buildings_b_better": b_better, "p_value": round(p_value, 5),
    }  # fmt: skip
