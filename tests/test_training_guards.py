"""What a training run must not get wrong without saying so: frozen layers that drift, pictures scaled for
another network, a model chosen by a rounding accident, results left over from an earlier model, and runs
scored or compared on a version of the data they were not trained on."""

from __future__ import annotations

import inspect
import json
from dataclasses import replace

import pandas as pd
import pytest
from conftest import STYLES, make_manifest, make_run

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from PIL import Image
from torch import nn

from asu.evals.compare import paired_difference
from asu.evals.evaluate import measure_run, read_run, scorer
from asu.evals.predictions import predictions_path
from asu.train import loop
from asu.train.data import make_transforms
from asu.train.loop import run_epoch, train
from asu.train.models import build_model, input_statistics, set_trainable
from asu.train.recipes import Phase, get_recipe

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
MACHINE = {"device": "cpu", "workers": 0, "pretrained": False, "progress": False}


def _batches(count: int = 3, size: int = 8, seed: int = 0) -> list:
    """A few batches of pictures whose mean and spread are far from what an untrained network's layers hold."""
    generator = torch.Generator().manual_seed(seed)
    return [
        (
            torch.randn(size, 3, 64, 64, generator=generator) * 3 + 2,
            torch.randint(0, 3, (size,), generator=generator),
        )
        for _ in range(count)
    ]


def _statistics(model: nn.Module) -> dict:
    return {
        name: module.running_mean.clone()
        for name, module in model.named_modules()
        if isinstance(module, nn.BatchNorm2d)
    }


def _scripted(monkeypatch, on_val: list[tuple[float, float]]) -> list[int]:
    """Replace the pass over the data, so a run needs no pictures and its epochs come out as written.

    A training pass writes the epoch's number into the head's bias; a measuring pass returns the next
    (loss, accuracy) of `on_val`. Returns a list that fills with how many modules each training pass was told to keep frozen.
    """
    script, frozen_counts = iter(on_val), []

    def one_pass(model, loader, criterion, device, optimizer=None, scheduler=None, progress=True, frozen=()):
        if optimizer is None:
            return next(script)
        frozen_counts.append(len(frozen))
        with torch.no_grad():
            model.fc.bias.fill_(float(len(frozen_counts)))
        return 1.0, 0.5

    monkeypatch.setattr(loop, "run_epoch", one_pass)
    return frozen_counts


def _four_epochs():
    return replace(get_recipe("smoke"), phases=(Phase("head", 1, 1, 1e-3), Phase("all layers", 3, 5, 1e-4)))


# --- frozen layers -------------------------------------------------------------------------------


def test_frozen_layers_keep_their_statistics_while_the_layers_above_them_train():
    model, groups = build_model("resnet18", num_classes=3, pretrained=False)
    frozen = set_trainable(model, groups, 2)  # the head and the last stage train
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad], lr=1e-3
    )
    before = _statistics(model)
    run_epoch(model, _batches(), nn.CrossEntropyLoss(), "cpu", optimizer, progress=False, frozen=frozen)
    after = _statistics(model)
    moved = {name for name in before if not torch.equal(before[name], after[name])}
    assert moved and all(
        name.startswith("layer4") for name in moved
    )  # only the stage being trained follows the new pictures
    assert (
        model.fc.training and model.layer4.training and not model.layer3.training and not model.bn1.training
    )

    run_epoch(
        model, _batches(), nn.CrossEntropyLoss(), "cpu", progress=False
    )  # measuring: nothing trains and nothing drifts
    assert not model.training and all(
        torch.equal(after[name], value) for name, value in _statistics(model).items()
    )

    run_epoch(
        model, _batches(), nn.CrossEntropyLoss(), "cpu", optimizer, progress=False
    )  # without the list they drift: what it is for
    assert any(
        not torch.equal(after[name], value)
        for name, value in _statistics(model).items()
        if not name.startswith("layer4")
    )


@pytest.mark.parametrize("name", ["resnet50", "efficientnet_v2_s", "efficientnet_v2_l", "dinov2_vits14"])
def test_a_layer_trains_exactly_when_its_weights_do(name):
    if name.startswith("dinov2"):
        pytest.importorskip("timm")
    model, groups = build_model(name, num_classes=3, pretrained=False, image_size=224)
    for count in range(1, len(groups) + 1):
        frozen = set_trainable(model, groups, count)
        model.train()
        for module in frozen:
            module.eval()
        modules = dict(model.named_modules())
        for module_name, module in modules.items():
            if list(module.children()):
                continue  # only a single layer behaves differently when it trains
            # a layer without weights (dropout, stochastic depth) goes by the block it is part of
            owner = module if list(module.parameters()) else modules[module_name.rpartition(".")[0]]
            learns = {parameter.requires_grad for parameter in owner.parameters()}
            if len(learns) == 1:  # all of its weights are trained, or all are frozen
                assert module.training == learns.pop(), f"{name}, {count} groups trained: {module_name}"
    assert not set_trainable(model, groups, len(groups))  # every layer trains: none is kept frozen


def test_the_loop_tells_each_phase_which_layers_stay_frozen(tmp_path, monkeypatch):
    frozen_counts = _scripted(monkeypatch, [(1.0, 0.5)] * 4)
    train(_four_epochs(), make_manifest(per_style=20), STYLES, tmp_path, tmp_path / "run", **MACHINE)
    assert frozen_counts == [
        6,
        0,
        0,
        0,
    ]  # head alone: the four stages and the stem's two layers are frozen; then none


# --- the pictures a network is fed ---------------------------------------------------------------


def test_each_network_is_fed_pictures_scaled_the_way_its_weights_expect():
    assert input_statistics("efficientnet_v2_l") == ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    for name in ("resnet18", "resnet50", "efficientnet_v2_s", "efficientnet_v2_m"):
        assert input_statistics(name) == IMAGENET
    with pytest.raises(KeyError, match="Known"):
        input_statistics("alexnet")
    white = Image.new("RGB", (80, 60), (255, 255, 255))
    _, evaluate = make_transforms(32, "basic", "squash", *input_statistics("efficientnet_v2_l"))
    assert torch.allclose(evaluate(white), torch.ones(3, 32, 32))
    _, evaluate = make_transforms(32)
    assert evaluate(white)[:, 0, 0].tolist() == pytest.approx(
        [(1 - mean) / std for mean, std in zip(*IMAGENET)], rel=1e-5
    )


def test_the_vision_transformers_are_fed_pictures_scaled_the_way_their_weights_expect():
    pytest.importorskip("timm")
    for name in ("dinov2_vits14", "dinov2_vitb14", "dinov2_vitl14"):
        assert input_statistics(name) == IMAGENET


def test_training_and_scoring_scale_pictures_with_the_network_s_own_statistics(tmp_path, monkeypatch):
    odd, seen = ((0.1, 0.2, 0.3), (0.4, 0.5, 0.6)), []

    def watched(*args, **kwargs):
        asked = inspect.signature(make_transforms).bind(*args, **kwargs)
        asked.apply_defaults()
        seen.append((tuple(asked.arguments["mean"]), tuple(asked.arguments["std"])))
        return make_transforms(*args, **kwargs)

    monkeypatch.setattr(loop, "input_statistics", lambda name: odd)
    monkeypatch.setattr("asu.train.models.input_statistics", lambda name: odd)
    monkeypatch.setattr(loop, "make_transforms", watched)
    monkeypatch.setattr("asu.train.data.make_transforms", watched)
    _scripted(monkeypatch, [(1.0, 0.5)] * 2)
    train(get_recipe("smoke"), make_manifest(per_style=20), STYLES, tmp_path, tmp_path / "run", **MACHINE)
    assert seen == [odd]
    scorer(tmp_path / "run", tmp_path, device="cpu", workers=0, progress=False)
    assert seen == [odd, odd]


# --- which epoch is kept, and what an earlier model leaves behind ----------------------------------


@pytest.mark.parametrize(
    ("on_val", "kept"),
    [
        (
            [(1.0, 0.5), (0.8, 0.5), (0.9, 0.5), (0.7, 0.4)],
            2,
        ),  # three equally accurate epochs: the one with the lowest loss
        (
            [(0.8, 0.5), (0.9, 0.5), (1.0, 0.5), (1.1, 0.5)],
            1,
        ),  # a later epoch that is no better does not replace an earlier one
        (
            [(0.5, 0.50), (2.0, 0.51), (0.4, 0.50), (0.3, 0.50)],
            2,
        ),  # accuracy first: a lower loss does not make up for it
    ],
)
def test_the_most_accurate_epoch_is_kept_and_of_equals_the_one_with_the_lower_loss(
    tmp_path, monkeypatch, on_val, kept
):
    _scripted(monkeypatch, on_val)
    summary = train(
        _four_epochs(), make_manifest(per_style=20), STYLES, tmp_path, tmp_path / "run", **MACHINE
    )
    saved = torch.load(tmp_path / "run" / "model.pt", map_location="cpu", weights_only=True)
    assert (
        summary["best"]["epoch"]
        == kept
        == saved["best"]["epoch"]
        == read_run(tmp_path / "run")["best"]["epoch"]
    )
    assert (
        saved["state"]["fc.bias"].tolist() == [float(kept)] * 6
    )  # the weights saved are that epoch's, not the last one's
    assert len(json.loads((tmp_path / "run" / "history.json").read_text())) == 4


def test_training_into_a_folder_again_removes_what_its_earlier_model_scored(tmp_path, monkeypatch):
    manifest, run = make_manifest(per_style=20), tmp_path / "run"
    make_run(run, manifest)
    (run / "metrics_val.json").write_text("{}")
    (run / "notes.txt").write_text("kept")
    assert predictions_path(run, "val").exists()
    _scripted(monkeypatch, [(1.0, 0.5)] * 2)
    train(get_recipe("smoke"), manifest, STYLES, tmp_path, run, **MACHINE)
    assert not (run / "predictions").exists() and not list(run.glob("metrics_*.json"))
    assert (
        (run / "notes.txt").read_text() == "kept"
        and (run / "model.pt").exists()
        and read_run(run)["recipe"] == "smoke"
    )


# --- another version of the data ------------------------------------------------------------------


def _write_images(folder, manifest: pd.DataFrame) -> None:
    for n, path in enumerate(manifest.loc[manifest["split"] != "", "path"]):
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (48, 36), (n % 256, 90, 160)).save(folder / path)


def test_a_run_is_not_measured_or_compared_on_another_version_of_the_split(tmp_path, manifest):
    first, second = (
        make_run(tmp_path / "first", manifest),
        make_run(tmp_path / "second", manifest, accuracy=0.6, seed=1),
    )
    assert (
        measure_run(first, manifest)["styles"]["images"] == 36
        and paired_difference(first, second, manifest)["images"] == 36
    )

    moved = manifest.copy()  # one val photo and one train photo change places
    a_val, a_train = moved.index[moved["split"] == "val"][0], moved.index[moved["split"] == "train"][0]
    moved.loc[[a_val, a_train], "split"] = ["train", "val"]
    with pytest.raises(ValueError, match="first was trained on data"):
        measure_run(first, moved)
    with pytest.raises(ValueError, match="first was trained on data"):
        paired_difference(first, second, moved)
    later = make_run(tmp_path / "later", moved)
    with pytest.raises(
        ValueError, match="later was trained on data"
    ):  # either run from another version stops the comparison
        paired_difference(first, later, manifest)
