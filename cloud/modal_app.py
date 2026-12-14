"""Train and measure on rented GPUs with Modal. Nothing here runs until you call `modal run`.

Once:
    uv sync --extra vision --extra cloud
    modal setup
    modal run cloud/modal_app.py::upload        # copies the images the manifest uses into a Modal volume

One recipe (`asu recipes` lists them):
    modal run cloud/modal_app.py::train --recipe efficientnetv2_l_gradual
    modal run cloud/modal_app.py::measure --run efficientnetv2_l_gradual                   # val and the mixed-style buildings
    modal run cloud/modal_app.py::measure --run efficientnetv2_l_gradual --split test     # once, for the reported result
    modal run cloud/modal_app.py::train --recipe dinov2_vitl_finetune --cohort canon25     # one cohort's styles only

Bring a run back and rebuild the results:
    modal volume get asu-runs efficientnetv2_l_gradual outputs/runs/
    asu report --runs outputs/runs --split test

The same code runs locally with `asu train` and `asu evaluate`; this file only moves it onto a GPU.
Set ASU_MODAL_GPU to choose another GPU type (default L40S, 48 GB, enough for the 448-pixel recipe).
Every call has a time limit (3 hours for a DINOv2 run, 1.5 for the others, 1 for scoring), so a job
that hangs stops there.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
GPU = os.environ.get("ASU_MODAL_GPU", "L40S")
DATA, RUNS, WEIGHTS = "/data", "/runs", "/weights"
CPU, MEMORY_MB = 8, 32768
TRAIN_HOURS = {"dinov2": 3.0}  # time limits by recipe family; a run not finished by then is stopped
TRAIN_HOURS_OTHERWISE, MEASURE_HOURS = 1.5, 1.0
REQUIREMENTS = [
    "torch>=2.4", "torchvision>=0.19", "timm>=1.0.9", "numpy>=2.0", "pandas>=2.2", "pyarrow>=16",
    "pillow>=10", "scipy>=1.13", "tqdm>=4.66",
]  # fmt: skip

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(REQUIREMENTS)
    .env({"ASU_DATA_DIR": DATA, "HF_HOME": f"{WEIGHTS}/huggingface", "TORCH_HOME": f"{WEIGHTS}/torch"})
    .add_local_dir(REPO / "src", "/repo/src", copy=True)
    .add_local_file(REPO / "pyproject.toml", "/repo/pyproject.toml", copy=True)
    .add_local_file(REPO / "README.md", "/repo/README.md", copy=True)
    .run_commands("pip install --no-deps -e /repo")
    .add_local_dir(REPO / "metadata", "/repo/metadata")  # last: the tables change more often than the code
)

app = modal.App("architectural-style-classifier")
data_volume = modal.Volume.from_name("asu-data", create_if_missing=True)
runs_volume = modal.Volume.from_name("asu-runs", create_if_missing=True)
weights_volume = modal.Volume.from_name(
    "asu-weights", create_if_missing=True
)  # downloaded pretrained weights
VOLUMES = {DATA: data_volume, RUNS: runs_volume, WEIGHTS: weights_volume}


@app.function(
    image=image,
    gpu=GPU,
    volumes=VOLUMES,
    cpu=CPU,
    memory=MEMORY_MB,
    timeout=int(TRAIN_HOURS_OTHERWISE * 3600),
)
def train_run(
    recipe: str, seed: int = 13, limit_per_style: int | None = None, cohort: str | None = None
) -> dict:
    from asu.data.manifest import load_manifest
    from asu.data.styles import load_styles
    from asu.train.loop import train
    from asu.train.recipes import get_recipe, run_name

    name = run_name(recipe, cohort, seed if seed != 13 else None, limit_per_style)
    summary = train(
        get_recipe(recipe), load_manifest(), load_styles(), Path(DATA), Path(RUNS) / name,
        workers=8, limit_per_style=limit_per_style, seed=seed, progress=False, cohort=cohort,
    )  # fmt: skip
    runs_volume.commit()
    weights_volume.commit()
    return summary


@app.function(
    image=image, gpu=GPU, volumes=VOLUMES, cpu=CPU, memory=MEMORY_MB, timeout=int(MEASURE_HOURS * 3600)
)
def measure_run(run: str, split: str = "val") -> dict:
    from asu.data.hybrids import load_hybrids
    from asu.data.manifest import load_manifest
    from asu.evals.evaluate import evaluate_run

    runs_volume.reload()
    results = evaluate_run(
        Path(RUNS) / run,
        load_manifest(),
        Path(DATA),
        split=split,
        hybrids=load_hybrids(),
        workers=8,
        progress=False,
    )
    runs_volume.commit()
    return results


def train_hours(recipe: str) -> float:
    from asu.train.recipes import get_recipe

    return TRAIN_HOURS.get(get_recipe(recipe).family, TRAIN_HOURS_OTHERWISE)


def trainer(recipe: str):
    """train_run with the time limit of the recipe's family."""
    return train_run.with_options(timeout=int(train_hours(recipe) * 3600))


def images_to_upload(manifest, hybrids) -> list[str]:
    """Paths, relative to the data directory, of every image a run reads: the three splits and the hybrid photos."""
    used = manifest.loc[manifest["split"] != "", "path"].tolist()
    return sorted(set(used) | {path for images in hybrids["images"] for path in images})


@app.local_entrypoint()
def upload(data_dir: str = ""):
    """Copy the images a run reads into the data volume. Safe to repeat: files already there are skipped."""
    from asu.data.hybrids import load_hybrids
    from asu.data.manifest import load_manifest
    from asu.paths import default_data_dir

    root = Path(data_dir) if data_dir else default_data_dir()
    wanted = images_to_upload(load_manifest(), load_hybrids())
    there = {entry.path.lstrip("/") for entry in data_volume.listdir("/", recursive=True)}
    todo = [path for path in wanted if path not in there]
    missing = [path for path in todo if not (root / path).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images are not in {root}, e.g. {missing[:3]}.")
    with data_volume.batch_upload() as batch:
        for path in todo:
            batch.put_file(root / path, path)
    print(f"{len(wanted)} images wanted, {len(wanted) - len(todo)} already there, {len(todo)} uploaded")


def _headline(results: dict) -> dict:
    styles = results["styles"]
    numbers = {
        key: styles[key] for key in ("images", "top1", "top3", "mean_recall_over_styles", "top1_per_building")
    }
    return (
        {"run": results["run"], "split": results["split"]}
        | numbers
        | {"hybrids": results.get("hybrids", {}).get("all")}
    )


@app.local_entrypoint()
def train(recipe: str, seed: int = 13, limit_per_style: int = 0, cohort: str = ""):
    print(json.dumps(trainer(recipe).remote(recipe, seed, limit_per_style or None, cohort or None), indent=1))


@app.local_entrypoint()
def measure(run: str, split: str = "val", again: str = ""):
    """again: the reason for scoring the test split a second time."""
    from asu.data.fingerprint import split_fingerprint
    from asu.data.manifest import load_manifest
    from asu.evals.ledger import check_use, record_use

    if (
        split == "test"
    ):  # the ledger is in this repository, so it is checked and written here, before the GPU scores anything
        data = split_fingerprint(load_manifest())
        check_use(run, data, again)
        record_use(run, data, again)
    print(json.dumps(_headline(measure_run.remote(run, split)), indent=1))
