"""A short code that identifies a version of the split, so results from different versions are never mixed."""

from __future__ import annotations

import hashlib

import pandas as pd


def split_fingerprint(manifest: pd.DataFrame) -> str:
    """A short code for which image is in which split under which style.

    Two manifests with the same code give comparable results. Changes that leave the split and the
    labels alone, such as a new source for a label, do not change it.
    """
    used = manifest.loc[manifest["split"] != "", ["image_id", "split", "style"]].sort_values("image_id")
    lines = "\n".join(",".join(row) for row in used.itertuples(index=False, name=None))
    return hashlib.sha256(lines.encode()).hexdigest()[:12]
