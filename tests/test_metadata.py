"""The tracked records agree with each other and obey the rules the README states."""

from __future__ import annotations

import pandas as pd
import pytest

from asu.data.fingerprint import split_fingerprint
from asu.data.hybrids import load_hybrid_photos, load_hybrids
from asu.data.manifest import load_manifest
from asu.data.styles import load_relationships, load_styles

LICENCE_FAMILIES = {"cc0", "public_domain", "cc_by", "cc_by_sa"}
COMMONS_FILE = "https://commons.wikimedia.org/wiki/File:"


@pytest.fixture(scope="module")
def manifest() -> pd.DataFrame:
    return load_manifest()


def test_styles_are_45_in_two_cohorts():
    styles = load_styles()
    assert len(styles) == 45
    assert styles["cohort"].value_counts().to_dict() == {"canon25": 25, "added20": 20}
    assert styles["key"].is_monotonic_increasing and (styles[["name", "region"]] != "").all().all()


def test_relationships_use_known_styles():
    links = load_relationships()
    assert len(links) == 14
    assert set(links["style_a"]) | set(links["style_b"]) <= set(load_styles()["key"])


def test_the_manifest_is_the_frozen_split(manifest):
    assert len(manifest) == 8839 and manifest["image_id"].is_unique
    assert split_fingerprint(manifest) == "8bcd626d841c"
    assert manifest["split"].value_counts().to_dict() == {"train": 6215, "test": 1755, "val": 869}
    per_split = manifest.groupby(["style", "split"]).size().unstack(fill_value=0)
    assert len(per_split) == 45 and (per_split[["train", "val", "test"]] > 0).all().all()
    assert set(manifest["style"]) == set(load_styles()["key"])


def test_every_image_has_an_open_licence_and_a_source_page_on_record(manifest):
    assert set(manifest["license_class"]) == LICENCE_FAMILIES
    assert (manifest[["license", "title", "creator", "label_source"]] != "").all().all()
    assert manifest["source_url"].str.startswith("https://commons.wikimedia.org/wiki/").all()


def test_no_building_is_on_two_sides_of_the_split_within_a_style(manifest):
    assert (manifest.groupby("scene_group")["split"].nunique() == 1).all()
    for column in ("building", "site"):
        known = manifest[manifest[column] != ""]
        assert (known.groupby([column, "style"])["split"].nunique() == 1).all(), column


def test_sites_filed_under_two_styles_are_the_ones_the_readme_counts(manifest):
    """Photos of one site filed under different styles are not tied together, so a few sites are on two sides."""
    known = manifest[manifest["site"] != ""]
    sides = known.groupby("site")["split"].nunique()
    across = known[known["site"].isin(sides[sides > 1].index)]
    assert (int((sides > 1).sum()), int((across["split"] == "test").sum())) == (34, 72)


def test_mixed_style_buildings_have_two_credited_photos_and_are_not_in_the_manifest(manifest):
    hybrids, photos = load_hybrids(), load_hybrid_photos()
    assert len(hybrids) == 79 and hybrids["building"].is_unique
    assert hybrids["styles"].map(len).between(2, 3).all()
    assert (hybrids["images"].map(len) == 2).all() and len(photos) == 158 and photos["path"].is_unique
    assert set(photos["building"]) == set(hybrids["building"])
    assert photos["source_url"].str.startswith(COMMONS_FILE).all()
    assert (photos[["creator", "license"]] != "").all().all()
    assert set(photos.loc[photos["license_url"] == "", "license"]) <= {
        "Public domain"
    }  # every other licence has its link
    assert hybrids["sources"].str.startswith("http").all()
    assert not set(photos["path"]) & set(manifest["path"])
    recorded = set(hybrids.loc[hybrids["wikidata"] != "", "wikidata"])
    assert not recorded & set(manifest["building"])
