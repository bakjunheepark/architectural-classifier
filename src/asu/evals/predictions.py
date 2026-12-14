"""Prediction tables: one row per image, one probability column per style.

A run folder holds them under predictions/:
    val.parquet, test.parquet     the manifest split
    hybrids.parquet               the photos of the mixed-style buildings, keyed by path
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ID = "id"


def predictions_path(run_dir: Path, name: str) -> Path:
    return run_dir / "predictions" / f"{name}.parquet"


def write_predictions(path: Path, ids: list[str], probabilities: np.ndarray, classes: list[str]) -> None:
    if probabilities.shape != (len(ids), len(classes)):
        raise ValueError(
            f"{probabilities.shape} probabilities for {len(ids)} images and {len(classes)} styles"
        )
    table = pd.DataFrame(probabilities.astype(np.float32), columns=classes)
    table.insert(0, ID, list(ids))
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)


def read_predictions(path: Path) -> tuple[list[str], np.ndarray, list[str]]:
    """(ids, probabilities, classes) as written by write_predictions."""
    table = pd.read_parquet(path)
    classes = [column for column in table.columns if column != ID]
    return table[ID].tolist(), table[classes].to_numpy(dtype=np.float32), classes


def clear_results(run_dir: Path) -> None:
    """Remove what was scored and measured with a run folder's earlier model: it says nothing about a new one."""
    shutil.rmtree(run_dir / "predictions", ignore_errors=True)
    for path in run_dir.glob("metrics_*.json"):
        path.unlink()


def load_scored(
    run_dir: Path, manifest: pd.DataFrame, name: str = "val"
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """A run's predictions with the manifest row of each image, in the same order.

    Raises when an image is missing from the manifest or is no longer used: then the predictions
    were made on another version of the data and must not be mixed with this one.
    """
    ids, probabilities, classes = read_predictions(predictions_path(run_dir, name))
    rows = manifest.set_index("image_id").reindex(ids)
    stale = rows["split"].isna() | (rows["split"] == "")
    if stale.any():
        raise ValueError(
            f"{run_dir.name}: {int(stale.sum())} predicted images are not in a split of this manifest, "
            f"e.g. {rows.index[stale][:3].tolist()}. The run was measured on another version of the data."
        )
    return rows.rename_axis("image_id").reset_index(), probabilities, classes
