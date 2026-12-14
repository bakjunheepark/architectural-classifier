"""A small made-up dataset and made-up runs, so every analysis can be tested without a network or a GPU."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from asu.data.fingerprint import split_fingerprint
from asu.evals.predictions import predictions_path, write_predictions

STYLES = pd.DataFrame(
    {
        "key": ["gothic", "baroque", "tudor", "khmer", "mughal", "ottoman"],
        "name": ["Gothic", "Baroque", "Tudor", "Khmer", "Mughal", "Ottoman"],
        "cohort": ["canon25"] * 3 + ["added20"] * 3,
        "region": ["Europe"] * 3 + ["Asia"] * 3,
    }
)
CLASSES = STYLES["key"].tolist()
LOOKS_LIKE = {
    "gothic": "tudor",
    "tudor": "gothic",
    "khmer": "mughal",
    "mughal": "khmer",
    "baroque": "gothic",
    "ottoman": "mughal",
}
RELATIONSHIPS = pd.DataFrame({"style_a": ["gothic"], "relation": ["precedes"], "style_b": ["tudor"]})
HYBRIDS = pd.DataFrame(
    {
        "building": ["Tudor Gothic hall", "Mughal Khmer shrine", "Baroque Ottoman mosque"],
        "styles": [["gothic", "tudor"], ["khmer", "mughal"], ["baroque", "ottoman"]],
        "images": [[f"mixed/{n}_1.jpg", f"mixed/{n}_2.jpg"] for n in range(3)],
    }
)
PHOTOS = pd.DataFrame(
    {
        "building": [building for building in HYBRIDS["building"] for _ in range(2)],
        "path": [path for images in HYBRIDS["images"] for path in images],
        "creator": ["A. Photographer", "", "B. Builder", "C. Camera", "D. Dome", "E. Eaves"],
        "license": ["CC BY-SA 4.0", "CC0", "CC BY 2.0", "Public domain", "CC BY 4.0", "CC BY-SA 3.0"],
    }
)


def make_manifest(per_style: int = 40) -> pd.DataFrame:
    """Two photos per building; of a style's buildings 60% train, 15% val and 25% test. Half of the Khmer photos are black-and-white."""
    rows = []
    for style in STYLES.itertuples():
        for n in range(per_style):
            building = n // 2
            share = building / (per_style // 2)
            split = "train" if share < 0.6 else "val" if share < 0.75 else "test"
            added = style.cohort == "added20"
            rows.append(
                {
                    "image_id": f"{style.key}/{n}", "path": f"{style.key}/{n}.jpg", "style": style.key, "cohort": style.cohort,
                    "source": "added_collection" if added else "canon_collection", "split": split, "scene_group": len(rows) // 2,
                    "label_check": ["", "sourced", "agrees", "wikidata"][n % 4],
                    "saturation": 5.0 if style.key == "khmer" and n % 2 else 60.0 + n,
                    "creator": f"Photographer {n}", "license": "CC BY-SA 4.0",
                }
            )  # fmt: skip
    return pd.DataFrame(rows)


def make_scores(rows: pd.DataFrame, classes: list[str], accuracy: float, seed: int = 0) -> np.ndarray:
    """Probabilities that are right for about `accuracy` of the rows; a wrong guess is usually the look-alike style."""
    rng = np.random.default_rng(seed)
    index = {key: n for n, key in enumerate(classes)}
    scores = np.full((len(rows), len(classes)), 0.15 / max(len(classes) - 2, 1))
    for n, style in enumerate(rows["style"]):
        near = (
            LOOKS_LIKE[style] if LOOKS_LIKE[style] in index else next(key for key in classes if key != style)
        )
        others = [key for key in classes if key not in (style, near)]
        wrong = near if rng.random() < 0.8 or not others else rng.choice(others)
        first, second = (style, near) if rng.random() < accuracy else (wrong, style)
        scores[n, index[first]], scores[n, index[second]] = 0.6, 0.25
    return scores / scores.sum(axis=1, keepdims=True)


def make_run(
    folder: Path,
    manifest: pd.DataFrame,
    accuracy: float = 0.8,
    seed: int = 0,
    classes: list[str] = CLASSES,
    splits: tuple[str, ...] = ("val",),
    hybrids: bool = True,
    **record,
) -> Path:
    """A run folder as training and scoring would leave it, minus the weights."""
    folder.mkdir(parents=True, exist_ok=True)
    kept = manifest[manifest["style"].isin(classes)]
    for split in splits:
        rows = kept[kept["split"] == split]
        write_predictions(
            predictions_path(folder, split),
            rows["image_id"].tolist(),
            make_scores(rows, classes, accuracy, seed),
            classes,
        )
    if hybrids:
        paths = [path for images in HYBRIDS["images"] for path in images]
        truth = pd.DataFrame(
            {"style": [style for styles in HYBRIDS["styles"] for style in styles if style in classes]}
        )
        if len(truth) == len(paths):
            write_predictions(
                predictions_path(folder, "hybrids"),
                paths,
                make_scores(truth, classes, accuracy, seed),
                classes,
            )
    about = {
        "run": folder.name, "recipe": "smoke", "family": "resnet", "settings": {"about": "A made-up run.", "image_size": 64},
        "parameters": 11_000_000, "seed": 13, "cohort": None, "data": split_fingerprint(manifest),
        "train_images": int((kept["split"] == "train").sum()), "val_images": int((kept["split"] == "val").sum()),
        "styles_trained": sorted(classes), "classes": classes, "seconds": 90.0, "pretrained": True, "limit_per_style": None,
    }  # fmt: skip
    (folder / "run.json").write_text(json.dumps(about | record))
    return folder


@pytest.fixture
def manifest() -> pd.DataFrame:
    return make_manifest()
