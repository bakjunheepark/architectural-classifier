"""Training: recipes, layer groups, the data a run sees, and tiny end-to-end runs."""

from __future__ import annotations

import json
from dataclasses import fields

import numpy as np
import pandas as pd
import pytest
from conftest import CLASSES, HYBRIDS, STYLES, make_manifest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from PIL import Image

from asu.data.fingerprint import split_fingerprint
from asu.data.styles import class_names
from asu.evals.evaluate import evaluate_run, read_run, score_run
from asu.evals.predictions import load_scored, read_predictions
from asu.train.data import StyleImages, make_transforms, sampling_weights, training_rows
from asu.train.loop import train
from asu.train.models import (
    MODELS,
    build_model,
    efficientnet_groups,
    group_of,
    optimizer_groups,
    set_trainable,
    vit_groups,
)
from asu.train.recipes import FAMILIES, MAIN, RECIPES, Recipe, get_recipe, run_name, shortened

COLOURS = dict(
    zip(
        CLASSES, [(200, 40, 40), (40, 200, 40), (40, 40, 200), (200, 200, 40), (200, 40, 200), (40, 200, 200)]
    )
)

# --- recipes -------------------------------------------------------------------------------------


def test_the_efficientnet_recipe_unfreezes_one_group_per_phase():
    recipe = get_recipe("efficientnetv2_l_gradual")
    assert [phase.groups for phase in recipe.phases] == [1, 2, 3, 4, 5, 5]
    assert [phase.epochs for phase in recipe.phases] == [2] * 6 and recipe.epochs == 12
    assert [phase.lr for phase in recipe.phases] == pytest.approx(
        [2e-3, 5e-5, 1.625e-4, 2.75e-4, 3.875e-4, 5e-4]
    )  # the body starts at its first rate and ends at its last
    assert (recipe.image_size, recipe.batch_size, recipe.weight_decay, recipe.lr_decay) == (299, 64, 0.1, 0.5)


def test_every_recipe_is_complete_and_uses_a_network_that_can_be_built():
    assert [RECIPES[name].family for name in MAIN] == list(FAMILIES)  # one recipe per family is compared
    for name, recipe in RECIPES.items():
        assert recipe.name == name and recipe.about.endswith(".") and recipe.model in MODELS
        assert recipe.family in (*FAMILIES, "test") and recipe.epochs == sum(
            phase.epochs for phase in recipe.phases
        )
        assert recipe.phases[0].groups == 1  # the head is always trained first, alone
        assert (
            Recipe(**{**recipe.to_dict(), "phases": recipe.phases}) == recipe
        )  # what run.json stores rebuilds the recipe
    assert MAIN == ("resnet50_two_stage", "efficientnetv2_l_gradual", "dinov2_vitl_finetune") and set(
        RECIPES
    ) == {*MAIN, "smoke"}
    with pytest.raises(KeyError, match="Known"):
        get_recipe("alexnet")


def _changed(recipe: Recipe, base: Recipe) -> set[str]:
    return {
        field.name for field in fields(Recipe) if getattr(recipe, field.name) != getattr(base, field.name)
    } - {"name", "about"}


def test_a_shortened_recipe_keeps_everything_but_its_length_and_batch():
    recipe = get_recipe("dinov2_vitl_finetune")
    short = shortened(recipe)
    assert [phase.epochs for phase in short.phases] == [1, 1] and short.batch_size == 8
    assert [(phase.name, phase.groups, phase.lr) for phase in short.phases] == [
        (phase.name, phase.groups, phase.lr) for phase in recipe.phases
    ]
    assert _changed(short, recipe) == {"phases", "batch_size"}
    assert shortened(get_recipe("smoke")).batch_size == 8
    assert (
        shortened(recipe, image_size=224).image_size == 224
        and shortened(recipe, image_size=999).image_size == 448
    )


def test_a_run_is_named_after_what_sets_it_apart():
    assert run_name("resnet50_two_stage") == "resnet50_two_stage"
    assert run_name("resnet50_two_stage", cohort="canon25") == "resnet50_two_stage.canon25"
    assert run_name("dinov2_vitl_finetune", seed=14) == "dinov2_vitl_finetune.seed14"
    assert run_name("resnet50_two_stage", "canon25", 7) == "resnet50_two_stage.canon25.seed7"
    assert (
        run_name("resnet50_two_stage", limit=10) == "resnet50_two_stage.limit10"
    )  # a capped run never lands in the full run's folder


# --- networks ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name", ["resnet18", "resnet50", "efficientnet_v2_s", "efficientnet_v2_m", "efficientnet_v2_l"]
)
def test_every_parameter_belongs_to_a_layer_group(name):
    model, groups = build_model(name, num_classes=7, pretrained=False)
    seen = {group_of(parameter_name, groups) for parameter_name, _ in model.named_parameters()}
    assert seen == set(range(len(groups))) and len(groups) == 5  # no parameter left out, and no empty group
    assert group_of(next(reversed(dict(model.named_parameters()))), groups) == 0  # the classifier is the head
    assert model(torch.zeros(1, 3, 64, 64)).shape == (1, 7)


def test_layer_groups_run_from_the_head_back_to_the_first_layers():
    assert efficientnet_groups(8) == [
        ["classifier"],
        ["features.6", "features.7"],
        ["features.4", "features.5"],
        ["features.2", "features.3"],
        ["features.0", "features.1"],
    ]
    for depth in (12, 24):
        groups = vit_groups(depth)
        blocks = [prefix for group in groups for prefix in group if prefix.startswith("blocks.")]
        assert len(groups) == 7 and len(blocks) == depth == len(set(blocks))
        assert (
            group_of(f"blocks.{depth - 1}.attn.qkv.weight", groups) == 1
            and group_of("blocks.0.attn.qkv.weight", groups) == 6
        )
        assert group_of("head.weight", groups) == 0 and group_of("pos_embed", groups) == 6


def test_the_vision_transformer_groups_cover_its_parameter_names():
    timm = pytest.importorskip("timm")
    names = [
        name
        for name, _ in timm.create_model(
            "vit_tiny_patch16_224", pretrained=False, num_classes=3, depth=24
        ).named_parameters()
    ]
    groups = vit_groups(24)
    assert {group_of(name, groups) for name in names} == set(range(len(groups)))
    assert (
        group_of("blocks.2.attn.qkv.weight", groups) == 6
        and group_of("blocks.20.attn.qkv.weight", groups) == 1
    )


def test_gradual_unfreezing_trains_the_head_first_and_lowers_the_rate_further_back():
    model, groups = build_model("resnet18", num_classes=3, pretrained=False)
    set_trainable(model, groups, 1)
    assert {name.split(".")[0] for name, p in model.named_parameters() if p.requires_grad} == {"fc"}
    set_trainable(model, groups, 3)
    assert {name.split(".")[0] for name, p in model.named_parameters() if p.requires_grad} == {
        "fc",
        "layer4",
        "layer3",
    }
    rates = [group["lr"] for group in optimizer_groups(model, groups, lr=1e-3, lr_decay=0.5)]
    assert rates == pytest.approx([1e-3, 5e-4, 2.5e-4])
    with pytest.raises(KeyError, match="Known"):
        build_model("alexnet", 3, pretrained=False)


# --- the data a run sees -------------------------------------------------------------------------


def test_transforms_give_a_square_picture_of_the_asked_size():
    picture = Image.new("RGB", (300, 180), (120, 90, 60))
    for augment, resize in (("basic", "squash"), ("strong", "crop")):
        for transform in make_transforms(64, augment, resize):
            assert tuple(transform(picture).shape) == (3, 64, 64)


def test_building_balance_stops_a_landmark_from_dominating():
    rows = pd.DataFrame({"style": ["a"] * 101, "scene_group": [0] * 100 + [1]})
    weights = sampling_weights(rows, "building")
    assert weights[-1] / weights[0] == pytest.approx(
        10.0
    )  # the landmark's 100 pictures together weigh as much as 10 buildings
    assert sampling_weights(rows, "none") is None


def test_a_run_trains_on_the_train_split_and_is_chosen_on_val(manifest):
    train_rows, val_rows = training_rows(manifest, CLASSES)
    assert (
        (len(train_rows), len(val_rows)) == (144, 36)
        and set(train_rows["split"]) == {"train"}
        and set(val_rows["split"]) == {"val"}
    )
    assert "test" not in set(train_rows["split"]) | set(val_rows["split"])
    assert not set(train_rows["scene_group"]) & set(val_rows["scene_group"])  # no building on both sides
    canon = class_names(STYLES, "canon25")
    assert canon == ["gothic", "baroque", "tudor"] and class_names(STYLES) == CLASSES
    assert set(training_rows(manifest, canon)[0]["cohort"]) == {"canon25"}


def _write_images(folder, manifest: pd.DataFrame) -> None:
    """A noisy picture in its style's own colour for every used image, and two photos per mixed-style building."""
    rng = np.random.default_rng(0)
    used = manifest[manifest["split"] != ""]
    mixed = [
        (path, style)
        for images, styles in zip(HYBRIDS["images"], HYBRIDS["styles"])
        for path, style in zip(images, styles)
    ]
    for path, style in [*zip(used["path"], used["style"]), *mixed]:
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        pixels = np.clip(np.array(COLOURS[style]) + rng.integers(-25, 25, size=(72, 96, 3)), 0, 255)
        Image.fromarray(pixels.astype(np.uint8)).save(folder / path)


def test_images_come_with_their_style_index_or_without_a_label(tmp_path):
    manifest = make_manifest(per_style=4)
    _write_images(tmp_path, manifest)
    rows = manifest[manifest["split"] == "train"]
    plain = StyleImages(rows, tmp_path, CLASSES)
    picture, label = plain[0]
    assert label == 0 and len(plain) == len(rows) and picture.mode == "RGB"
    assert (
        StyleImages(rows[["path"]], tmp_path, CLASSES)[0][1] == -1
    )  # photos without a label, such as the mixed-style ones


# --- end to end ----------------------------------------------------------------------------------


def test_a_tiny_run_trains_is_scored_and_is_measured(tmp_path):
    manifest = make_manifest(per_style=20)
    _write_images(tmp_path, manifest)
    run = tmp_path / "runs" / "smoke"
    summary = train(
        get_recipe("smoke"),
        manifest,
        STYLES,
        tmp_path,
        run,
        device="cpu",
        workers=0,
        pretrained=False,
        progress=False,
    )
    assert (summary["train_images"], summary["val_images"]) == (72, 24) and summary[
        "styles_trained"
    ] == sorted(CLASSES)
    assert (summary["run"], summary["recipe"], summary["family"], summary["epoch_kept"]) == (
        "smoke",
        "smoke",
        "test",
        "best on val",
    )
    assert (
        summary["data"] == split_fingerprint(manifest)
        and summary["settings"]["image_size"] == 64
        and "torch" in summary["versions"]
    )
    assert [record["phase"] for record in json.loads((run / "history.json").read_text())] == [
        "head",
        "all layers",
    ]
    assert (run / "model.pt").exists() and read_run(run)["best"]["epoch"] in (1, 2)

    results = evaluate_run(run, manifest, tmp_path, "val", HYBRIDS, device="cpu", workers=0, progress=False)
    assert results["styles"]["images"] == 24 and 0.0 <= results["styles"]["top1"] <= 1.0
    assert results["hybrids"]["all"]["buildings"] == 3
    assert not (run / "predictions" / "test.parquet").exists()
    rows, scores, classes = load_scored(run, manifest, "val")
    assert (
        classes == CLASSES
        and np.allclose(scores.sum(axis=1), 1.0, atol=1e-4)
        and set(rows["split"]) == {"val"}
    )
    ids, _, _ = read_predictions(run / "predictions" / "hybrids.parquet")
    assert ids == sorted(path for images in HYBRIDS["images"] for path in images)
    assert json.loads((run / "metrics_val.json").read_text())["split"] == "val"

    moved = manifest.assign(split=manifest["split"].replace({"val": "train"}))
    with pytest.raises(ValueError, match="trained on data"):
        score_run(run, moved, tmp_path, device="cpu", workers=0, progress=False)


def test_the_command_line_trains_scores_and_guards_the_test_split(tmp_path, capsys, monkeypatch):
    from asu.cli import main

    monkeypatch.setattr("asu.data.styles.load_styles", lambda: STYLES)
    monkeypatch.chdir(tmp_path)
    manifest = make_manifest(per_style=20)
    _write_images(tmp_path, manifest)
    manifest.to_parquet(tmp_path / "manifest.parquet")
    data = ["--manifest", str(tmp_path / "manifest.parquet"), "--data-dir", str(tmp_path)]
    machine = ["--device", "cpu", "--workers", "0"]
    book = ["--ledger", str(tmp_path / "results" / "test_ledger.csv")]

    run = tmp_path / "runs" / "dry_smoke"
    main(["train", "--recipe", "smoke", "--dry-run", "--out", str(run), *data, *machine])
    assert "Dry run of smoke finished" in capsys.readouterr().out
    main(["evaluate", "--run", str(run), "--no-hybrids", *data, *machine, *book])
    printed = capsys.readouterr().out
    assert "dry_smoke on the val split: 24 photos of 12 buildings" in printed
    assert json.loads((run / "metrics_val.json").read_text())["styles"]["images"] == 24

    main(["evaluate", "--run", str(run), "--no-hybrids", "--split", "test", *data, *machine, *book])
    assert "Recorded this use of the test split" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="already scored on the test split"):
        main(["evaluate", "--run", str(run), "--no-hybrids", "--split", "test", *data, *machine, *book])
    main(
        [
            "evaluate",
            "--run",
            str(run),
            "--no-hybrids",
            "--split",
            "test",
            "--again",
            "checking the guard",
            *data,
            *machine,
            *book,
        ]
    )
    assert pd.read_csv(book[1])["note"].fillna("").tolist() == ["", "checking the guard"]
    capsys.readouterr()
    main(
        ["evaluate", "--run", str(run), "--no-hybrids", "--split", "test", "--saved", *data, *book]
    )  # no network, no new use
    assert (
        "Measured again from saved predictions" in capsys.readouterr().out and len(pd.read_csv(book[1])) == 2
    )

    with pytest.raises(SystemExit):
        main(["train", "--recipe", "smoke", "--image-size", "32", *data, *machine])
    main(["recipes", "--names"])
    assert capsys.readouterr().out.split() == list(RECIPES)


# --- the cloud entry point -----------------------------------------------------------------------


def test_the_cloud_entry_point_loads_and_uploads_only_what_a_run_reads():
    pytest.importorskip("modal")
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "modal_app", Path(__file__).parents[1] / "cloud" / "modal_app.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("train_run", "measure_run", "upload", "train", "measure"):
        assert hasattr(module, name)
    manifest = pd.DataFrame({"path": ["a/1.jpg", "a/2.jpg", "a/3.jpg"], "split": ["train", "", "test"]})
    hybrids = pd.DataFrame({"images": [["h/1.jpg", "h/2.jpg"]]})
    assert module.images_to_upload(manifest, hybrids) == ["a/1.jpg", "a/3.jpg", "h/1.jpg", "h/2.jpg"]
    assert (
        module.train_hours("dinov2_vitl_finetune") == 3.0 and module.train_hours("resnet50_two_stage") == 1.5
    )
