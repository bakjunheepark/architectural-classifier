"""The training loop: phases of gradual unfreezing, each with its own optimiser and one-cycle schedule."""

from __future__ import annotations

import json
import platform
import random
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from asu.data.fingerprint import split_fingerprint
from asu.data.styles import class_names
from asu.evals.predictions import clear_results
from asu.train.data import StyleImages, make_transforms, sampling_weights, training_rows
from asu.train.models import build_model, count_parameters, input_statistics, optimizer_groups, set_trainable
from asu.train.recipes import Recipe


def pick_device(name: str | None = None) -> str:
    if name:
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def versions() -> dict:
    """The software a run was made with, for its record."""
    found = {"python": platform.python_version()}
    for package in ("torch", "torchvision", "timm", "numpy", "architectural-style-classifier"):
        try:
            found[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    return found


def run_epoch(
    model, loader, criterion, device: str, optimizer=None, scheduler=None, progress: bool = True, frozen=()
) -> tuple[float, float]:
    """One pass over the loader. Trains when an optimiser is given, otherwise only measures. Returns (loss, accuracy).

    `frozen` modules stay in evaluation mode while the rest trains (see set_trainable).
    """
    training = optimizer is not None
    model.train(training)
    for module in frozen:
        module.eval()
    total_loss, right, seen = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, labels in tqdm(
            loader, desc="train" if training else "val", leave=False, disable=not progress
        ):
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                outputs = model(images)
                loss = criterion(outputs.float(), labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            total_loss += loss.item() * len(labels)
            right += (outputs.argmax(dim=1) == labels).sum().item()
            seen += len(labels)
    return total_loss / max(seen, 1), right / max(seen, 1)


def train(
    recipe: Recipe,
    manifest: pd.DataFrame,
    styles: pd.DataFrame,
    data_dir: Path,
    out_dir: Path,
    device: str | None = None,
    workers: int = 8,
    pretrained: bool = True,
    limit_per_style: int | None = None,
    seed: int = 13,
    progress: bool = True,
    cohort: str | None = None,
) -> dict:
    """Train on the manifest's train split, choose the best epoch on val, and save it to out_dir.

    The test split is not touched here. Writes model.pt (weights, class names and the recipe),
    history.json (loss and accuracy per epoch) and run.json (what was trained, on what, with what).

    cohort limits the classes to one cohort's styles.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = pick_device(device)
    classes = class_names(styles, cohort)
    rows = dict(zip(("train", "val"), training_rows(manifest, classes)))
    if limit_per_style:
        rows = {name: part.groupby("style").head(limit_per_style) for name, part in rows.items()}
    train_transform, eval_transform = make_transforms(
        recipe.image_size, recipe.augment, recipe.resize, *input_statistics(recipe.model)
    )
    train_images = StyleImages(rows["train"], data_dir, classes, train_transform)
    val_images = StyleImages(rows["val"], data_dir, classes, eval_transform)
    weights = sampling_weights(rows["train"], recipe.balance)
    sampler = (
        WeightedRandomSampler(torch.as_tensor(weights), len(weights), replacement=True)
        if weights is not None
        else None
    )
    loader_options = {
        "num_workers": workers,
        "pin_memory": device == "cuda",
        "persistent_workers": workers > 0,
    }
    batch_size = min(recipe.batch_size, len(train_images))
    train_loader = DataLoader(
        train_images,
        batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        drop_last=len(train_images) > batch_size,
        **loader_options,
    )
    val_loader = DataLoader(val_images, batch_size, shuffle=False, **loader_options)

    model, groups = build_model(
        recipe.model, len(classes), pretrained=pretrained, image_size=recipe.image_size
    )
    model.to(device)
    train_loss = nn.CrossEntropyLoss(label_smoothing=recipe.label_smoothing)
    plain_loss = nn.CrossEntropyLoss()

    out_dir.mkdir(parents=True, exist_ok=True)
    clear_results(
        out_dir
    )  # a folder trained into again must not keep the earlier model's predictions and numbers
    history, best, best_score, best_state, epoch, began = [], None, None, None, 0, time.monotonic()
    for phase in recipe.phases:
        frozen = set_trainable(model, groups, phase.groups)
        parameter_groups = optimizer_groups(model, groups, phase.lr, recipe.lr_decay)
        optimizer = torch.optim.AdamW(parameter_groups, weight_decay=recipe.weight_decay)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=[group["lr"] for group in parameter_groups],
            epochs=phase.epochs,
            steps_per_epoch=len(train_loader),
        )
        for _ in range(phase.epochs):
            epoch += 1
            started = time.monotonic()
            loss, accuracy = run_epoch(
                model, train_loader, train_loss, device, optimizer, scheduler, progress, frozen
            )
            val_loss, val_accuracy = run_epoch(model, val_loader, plain_loss, device, progress=progress)
            record = {
                "epoch": epoch, "phase": phase.name, "train_loss": round(loss, 4), "train_accuracy": round(accuracy, 4),
                "val_loss": round(val_loss, 4), "val_accuracy": round(val_accuracy, 4), "seconds": round(time.monotonic() - started, 1),
            }  # fmt: skip
            history.append(record)
            (out_dir / "history.json").write_text(json.dumps(history, indent=1))
            print(json.dumps(record), flush=True)
            score = (
                val_accuracy,
                -val_loss,
            )  # the best val accuracy, and of equally accurate epochs the one with the lower loss
            if best_score is None or score > best_score:
                best, best_score = record, score
                best_state = {
                    name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()
                }

    torch.save(
        {"state": best_state, "classes": classes, "recipe": recipe.to_dict(), "best": best},
        out_dir / "model.pt",
    )
    summary = {
        "run": out_dir.name, "recipe": recipe.name, "family": recipe.family, "settings": recipe.to_dict(),
        "parameters": count_parameters(model), "device": device, "seed": seed, "cohort": cohort,
        "epoch_kept": "best on val", "data": split_fingerprint(manifest),
        "train_images": len(train_images), "val_images": len(val_images),
        "styles_trained": sorted(rows["train"]["style"].unique()), "classes": classes, "best": best,
        "seconds": round(time.monotonic() - began, 1), "pretrained": pretrained, "limit_per_style": limit_per_style,
        "versions": versions(),
    }  # fmt: skip
    (out_dir / "run.json").write_text(json.dumps(summary, indent=1))
    return summary
