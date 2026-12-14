"""Images and labels for training, read from the manifest."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def training_rows(manifest: pd.DataFrame, classes: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train rows, val rows), limited to the styles in `classes`. The test split is never returned."""
    rows = manifest[manifest["style"].isin(classes)]
    return rows[rows["split"] == "train"], rows[rows["split"] == "val"]


def make_transforms(image_size: int, augment: str = "basic", resize: str = "squash", mean=MEAN, std=STD):
    """(training transform, evaluation transform).

    mean and std scale the colour channels; they must be the ones the network's pretrained weights
    were trained with (asu.train.models.input_statistics).

    resize "squash" stretches the picture to a square, which distorts proportions; "crop" keeps
    proportions and cuts a square out. augment "basic" is a small shift, mirror, rotation and colour
    change; "strong" also varies the framing and sometimes removes colour, so that black-and-white
    photos, which are concentrated in a few styles, cannot give the style away.
    """
    from torchvision import transforms as T

    normalize = [T.ToTensor(), T.Normalize(mean, std)]
    if resize == "squash":
        evaluate = [T.Resize((image_size, image_size))]
        framing = [T.Resize((image_size + 32, image_size + 32)), T.RandomCrop(image_size)]
    elif resize == "crop":
        evaluate = [T.Resize(round(image_size * 1.1)), T.CenterCrop(image_size)]
        framing = [T.RandomResizedCrop(image_size, scale=(0.45, 1.0), ratio=(3 / 4, 4 / 3))]
    else:
        raise KeyError(f"Unknown resize {resize!r}")
    if augment == "basic":
        changes = [
            T.RandomHorizontalFlip(),
            T.RandomRotation(10),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        ]
    elif augment == "strong":
        changes = [T.RandomHorizontalFlip(), T.ColorJitter(0.3, 0.3, 0.3, 0.02), T.RandomGrayscale(p=0.15)]
    else:
        raise KeyError(f"Unknown augment {augment!r}")
    return T.Compose(framing + changes + normalize), T.Compose(evaluate + normalize)


class StyleImages(Dataset):
    """Images with their style index. `rows` needs columns path and style; paths are relative to data_dir."""

    def __init__(self, rows: pd.DataFrame, data_dir: Path, classes: list[str], transform=None) -> None:
        index = {key: n for n, key in enumerate(classes)}
        self.paths = [data_dir / path for path in rows["path"]]
        self.labels = [index[style] for style in rows["style"]] if "style" in rows else [-1] * len(rows)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.paths[item]) as image:
            image = image.convert("RGB")
            return (self.transform(image) if self.transform else image), self.labels[item]


def sampling_weights(rows: pd.DataFrame, balance: str = "none") -> np.ndarray | None:
    """How often to draw each training image, or None to draw all equally.

    "building": an image's weight falls with the square root of how many pictures its scene has
    in that style, so Angkor Wat's 220 pictures count about as much as 15 separate temples, not 220.
    """
    if balance == "none":
        return None
    if balance != "building":
        raise KeyError(f"Unknown balance {balance!r}")
    per_scene = rows.groupby(["style", "scene_group"])["style"].transform("size").to_numpy(dtype=float)
    weights = 1.0 / np.sqrt(per_scene)
    return weights / weights.mean()
