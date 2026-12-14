"""The 45 styles: keys, names, the cohort each belongs to and its world region."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from asu.paths import RELATIONSHIPS_CSV, STYLES_CSV

COHORTS = ("canon25", "added20")


def load_styles(path: Path = STYLES_CSV) -> pd.DataFrame:
    """One row per style, sorted by key. The row order is the class index used everywhere."""
    styles = pd.read_csv(path).sort_values("key").reset_index(drop=True)
    if styles["key"].duplicated().any():
        raise ValueError("styles.csv lists a style twice")
    unknown = set(styles["cohort"]) - set(COHORTS)
    if unknown:
        raise ValueError(f"styles.csv has unknown cohorts: {sorted(unknown)}")
    return styles


def class_names(styles: pd.DataFrame, cohort: str | None = None) -> list[str]:
    """Style keys in class order. With a cohort ("canon25" or "added20") only that cohort's styles are classes."""
    if cohort is None:
        return styles["key"].tolist()
    if cohort not in set(styles["cohort"]):
        raise KeyError(f"Unknown cohort {cohort!r}. Known: {sorted(set(styles['cohort']))}")
    return styles.loc[styles["cohort"] == cohort, "key"].tolist()


def load_relationships(path: Path = RELATIONSHIPS_CSV) -> pd.DataFrame:
    """Links between styles published by Xu et al. (2014): style_a, relation, style_b."""
    return pd.read_csv(path)
