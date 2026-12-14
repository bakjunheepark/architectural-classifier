"""The manifest: one row per image in use, and the single source of truth for what is trained and tested on.

Columns: image_id, path (relative to the data directory), style, cohort, source (the collection the
image came from), split (train, val or test), scene_group (the building group the split never
divides), building and site (Wikidata record and site group, where known), label_check and
label_source (what documents the style label), saturation, and the credit of the image: title,
creator, source_url, license and license_class.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from asu.paths import MANIFEST_PARQUET


def load_manifest(path: Path = MANIFEST_PARQUET) -> pd.DataFrame:
    return pd.read_parquet(path)
