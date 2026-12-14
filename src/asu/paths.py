"""Where things live. Images stay outside the repository; only their record is tracked."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
METADATA_DIR = REPO_ROOT / "metadata"
RUNS_DIR = REPO_ROOT / "outputs" / "runs"  # not tracked: run folders with their weights
RESULTS_DIR = REPO_ROOT / "results"  # tracked: tables, figures and the light files of each run
TEST_LEDGER_CSV = RESULTS_DIR / "test_ledger.csv"  # every time the test split was scored

MANIFEST_PARQUET = METADATA_DIR / "manifest.parquet"  # every image in use
STYLES_CSV = METADATA_DIR / "styles.csv"
RELATIONSHIPS_CSV = METADATA_DIR / "relationships.csv"
HYBRIDS_CSV = METADATA_DIR / "hybrids.csv"  # the mixed-style test buildings and their styles
HYBRID_PHOTOS_CSV = METADATA_DIR / "hybrid_photos.csv"  # their photos, with credit


def default_data_dir() -> Path:
    """Folder that holds the images. Override with ASU_DATA_DIR or --data-dir."""
    env = os.environ.get("ASU_DATA_DIR")
    return Path(env) if env else REPO_ROOT.parent / "data"
