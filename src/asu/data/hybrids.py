"""Mixed-style buildings: buildings that sources describe as combining two or three styles.

They are never trained on. They test whether a model's top guesses cover every style a building mixes.

    hybrids.csv         one row per building: its styles and the sources that state them
    hybrid_photos.csv   two photos per building, each with author, licence and source page
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from asu.data.styles import load_styles
from asu.paths import HYBRID_PHOTOS_CSV, HYBRIDS_CSV


def load_hybrid_photos(path: Path = HYBRID_PHOTOS_CSV) -> pd.DataFrame:
    """One row per photo: building, path (relative to the data directory), credit and licence."""
    return pd.read_csv(path, dtype=str).fillna("")


def load_hybrids(path: Path = HYBRIDS_CSV, photos_path: Path = HYBRID_PHOTOS_CSV) -> pd.DataFrame:
    """One row per building. `styles` and `images` are lists; `images` are paths relative to the data directory."""
    hybrids = pd.read_csv(path, dtype=str).fillna("")
    hybrids["styles"] = hybrids["styles"].str.split("|")
    files = load_hybrid_photos(photos_path).groupby("building")["path"].agg(list).to_dict()
    hybrids["images"] = [files.get(building, []) for building in hybrids["building"]]
    known = set(load_styles()["key"])
    for row in hybrids.itertuples():
        if set(row.styles) - known:
            raise ValueError(f"{row.building}: unknown styles {sorted(set(row.styles) - known)}")
        if len(set(row.styles)) < 2:
            raise ValueError(f"{row.building}: a mixed-style building needs at least two different styles")
    if hybrids["building"].duplicated().any():
        raise ValueError("hybrids.csv lists a building twice")
    return hybrids
