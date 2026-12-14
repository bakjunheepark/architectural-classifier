"""Score a trained run and measure it.

Scoring runs the network and writes prediction tables (asu.evals.predictions); it needs the
weights and, for anything but a tiny model, a GPU. Measuring reads those tables and writes
metrics_<split>.json; it needs neither, so the numbers can be recomputed whenever a metric changes.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from asu.data.fingerprint import split_fingerprint
from asu.evals.hybrids import hybrid_metrics
from asu.evals.metrics import style_metrics
from asu.evals.predictions import load_scored, predictions_path, read_predictions, write_predictions

SPLITS = ("val", "test")


def read_run(run_dir: Path) -> dict:
    """run.json: what was trained, on what data, with what."""
    path = run_dir / "run.json"
    if not path.exists():
        raise FileNotFoundError(f"{run_dir} has no run.json: it is not a finished run")
    return json.loads(path.read_text())


def check_data(record: dict, manifest: pd.DataFrame) -> None:
    """Raise unless the manifest has the split the run was trained on."""
    if record["data"] != split_fingerprint(manifest):
        raise ValueError(
            f"{record['run']} was trained on data {record['data']}, and this manifest is {split_fingerprint(manifest)}: "
            "an image it trained on may now be in val or test. Use the manifest it was trained on."
        )


def rows_to_score(manifest: pd.DataFrame, split: str, classes: list[str]) -> pd.DataFrame:
    """The images of a split that a run can be asked about: those of its own classes."""
    rows = manifest[manifest["style"].isin(classes)]
    return rows[rows["split"] == split].reset_index(drop=True)


def load_run(run_dir: Path, device: str):
    """(network with the saved weights, class names, recipe)."""
    import torch

    from asu.train.models import build_model
    from asu.train.recipes import Phase, Recipe

    saved = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True)
    fields = dict(saved["recipe"])
    fields["phases"] = tuple(Phase(**phase) for phase in fields["phases"])
    recipe = Recipe(**fields)
    model, _ = build_model(
        recipe.model, len(saved["classes"]), pretrained=False, image_size=recipe.image_size
    )
    model.load_state_dict(saved["state"])
    return model.to(device).eval(), saved["classes"], recipe


def predict(
    model,
    images,
    device: str,
    batch_size: int = 64,
    workers: int = 8,
    flip: bool = False,
    progress: bool = True,
) -> np.ndarray:
    """Class probabilities per image. With flip, the mean over the image and its mirror image."""
    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    outputs = []
    with torch.no_grad():
        for batch, _ in tqdm(
            DataLoader(images, batch_size, num_workers=workers),
            desc="predict",
            leave=False,
            disable=not progress,
        ):
            batch = batch.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                probabilities = model(batch).float().softmax(dim=1)
                if flip:
                    probabilities = (probabilities + model(batch.flip(dims=[3])).float().softmax(dim=1)) / 2
            outputs.append(probabilities.cpu().numpy())
    return np.concatenate(outputs) if outputs else np.zeros((0, 0))


def scorer(run_dir: Path, data_dir: Path, device: str | None = None, workers: int = 8, progress: bool = True):
    """(function from a table with a `path` column to class probabilities, class names) for a trained run."""
    from asu.train.data import StyleImages, make_transforms
    from asu.train.loop import pick_device
    from asu.train.models import input_statistics

    device = pick_device(device)
    model, classes, recipe = load_run(run_dir, device)
    _, transform = make_transforms(
        recipe.image_size, recipe.augment, recipe.resize, *input_statistics(recipe.model)
    )

    def scores(table: pd.DataFrame) -> np.ndarray:
        images = StyleImages(table[["path"]], data_dir, classes, transform)
        return predict(model, images, device, recipe.batch_size, workers, recipe.flip_at_test, progress)

    return scores, classes


def score_run(
    run_dir: Path,
    manifest: pd.DataFrame,
    data_dir: Path,
    split: str = "val",
    hybrids: pd.DataFrame | None = None,
    device: str | None = None,
    workers: int = 8,
    progress: bool = True,
) -> None:
    """Run the network over a split and over the photos of the mixed-style buildings; save the probabilities."""
    record = read_run(run_dir)
    check_data(record, manifest)
    scores, classes = scorer(run_dir, data_dir, device, workers, progress)
    rows = rows_to_score(manifest, split, classes)
    write_predictions(predictions_path(run_dir, split), rows["image_id"].tolist(), scores(rows), classes)
    if hybrids is not None and len(hybrids):
        photos = pd.DataFrame({"path": sorted({path for images in hybrids["images"] for path in images})})
        write_predictions(
            predictions_path(run_dir, "hybrids"), photos["path"].tolist(), scores(photos), classes
        )


def measure_run(
    run_dir: Path, manifest: pd.DataFrame, split: str = "val", hybrids: pd.DataFrame | None = None
) -> dict:
    """Metrics from a run's saved predictions, written to metrics_<split>.json. No network is run.

    Use split "val" while choosing models and settings, and "test" once for the reported result.
    """
    record = read_run(run_dir)
    check_data(record, manifest)
    rows, probabilities, classes = load_scored(run_dir, manifest, split)
    results = {
        "run": run_dir.name, "split": split, "data": split_fingerprint(manifest),
        "styles": style_metrics(rows, probabilities, classes),
    }  # fmt: skip
    if hybrids is not None and len(hybrids) and predictions_path(run_dir, "hybrids").exists():
        paths, scores, _ = read_predictions(predictions_path(run_dir, "hybrids"))
        results["hybrids"] = hybrid_metrics(
            hybrids, dict(zip(paths, scores)), classes, set(record["styles_trained"])
        )
    (run_dir / f"metrics_{split}.json").write_text(json.dumps(results, indent=1, ensure_ascii=False))
    return results


def evaluate_run(
    run_dir: Path,
    manifest: pd.DataFrame,
    data_dir: Path,
    split: str = "val",
    hybrids: pd.DataFrame | None = None,
    device: str | None = None,
    workers: int = 8,
    progress: bool = True,
) -> dict:
    """Score a run, then measure it."""
    score_run(run_dir, manifest, data_dir, split, hybrids, device, workers, progress)
    return measure_run(run_dir, manifest, split, hybrids)
