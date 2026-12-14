"""The committed results belong to the frozen split and recompute from their own saved predictions.

These read only tracked files (metadata/ and results/), so they need no images and no GPU. The accuracies are
recomputed here with plain numpy, apart from the code in asu.evals that wrote them.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from asu.data.fingerprint import split_fingerprint
from asu.data.hybrids import load_hybrid_photos, load_hybrids
from asu.data.manifest import load_manifest
from asu.evals.ledger import recorded_uses
from asu.evals.predictions import predictions_path, read_predictions
from asu.paths import RESULTS_DIR, TEST_LEDGER_CSV

RUNS = sorted(path.parent for path in (RESULTS_DIR / "runs").glob("*/run.json"))
SCORED = [(run, split) for run in RUNS for split in ("val", "test") if predictions_path(run, split).exists()]


@pytest.fixture(scope="module")
def manifest() -> pd.DataFrame:
    return load_manifest()


def _record(run: Path) -> dict:
    return json.loads((run / "run.json").read_text())


def test_every_published_run_was_made_on_the_frozen_split(manifest):
    assert RUNS, "results/runs holds no run"
    version = split_fingerprint(manifest)
    assert {run.name: _record(run)["data"] for run in RUNS} == {run.name: version for run in RUNS}
    for run in RUNS:
        for metrics in run.glob("metrics_*.json"):
            assert json.loads(metrics.read_text())["data"] == version, metrics


@pytest.mark.parametrize(("run", "split"), SCORED, ids=[f"{run.name}-{split}" for run, split in SCORED])
def test_predictions_cover_exactly_the_split_and_give_the_reported_accuracy(run, split, manifest):
    ids, probabilities, classes = read_predictions(predictions_path(run, split))
    assert classes == _record(run)["styles_trained"]

    expected = manifest[(manifest["split"] == split) & manifest["style"].isin(classes)]
    assert len(ids) == len(set(ids)) == len(expected)
    assert set(ids) == set(expected["image_id"]), "the predictions are not of the split's images"

    assert np.isfinite(probabilities).all() and (probabilities >= 0).all()
    assert np.allclose(probabilities.sum(axis=1), 1, atol=1e-3)

    truth = (
        manifest.set_index("image_id")
        .loc[ids, "style"]
        .map({style: n for n, style in enumerate(classes)})
        .to_numpy()
    )
    top1 = float(np.mean(probabilities.argmax(axis=1) == truth))
    top3 = float(np.mean((np.argsort(-probabilities, axis=1)[:, :3] == truth[:, None]).any(axis=1)))
    reported = json.loads((run / f"metrics_{split}.json").read_text())["styles"]
    assert reported["images"] == len(ids)
    assert reported["top1"] == pytest.approx(top1, abs=1e-4)
    assert reported["top3"] == pytest.approx(top3, abs=1e-4)


def test_each_published_test_score_is_the_runs_only_scoring_of_this_split(manifest):
    version = split_fingerprint(manifest)
    uses = recorded_uses(TEST_LEDGER_CSV)
    on_this_split = uses[uses["data"] == version]
    tested = sorted(run.name for run in RUNS if (run / "metrics_test.json").exists())
    assert tested, "no run has been scored on the test split"
    assert sorted(on_this_split["run"]) == tested, (
        "every test scoring of this split, and only those, is published once"
    )


def test_mixed_style_predictions_are_of_the_held_out_photos_only(manifest):
    paths = set(load_hybrid_photos().merge(load_hybrids()[["building"]], on="building")["path"])
    used = set(manifest.loc[manifest["split"] != "", "path"])
    assert paths and not paths & used
    for run in RUNS:
        ids, probabilities, _ = read_predictions(predictions_path(run, "hybrids"))
        assert paths <= set(ids), f"{run.name}: a mixed-style photo in use has no prediction"
        assert not set(ids) & used, (
            f"{run.name}: a scored mixed-style photo is also a training, val or test image"
        )
        assert np.allclose(probabilities.sum(axis=1), 1, atol=1e-3)
