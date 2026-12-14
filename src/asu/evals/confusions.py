"""Question 2: when the model is wrong, does it choose a style that people also treat as related?

"Related" needs a reference that does not come from the model. Three are used, each a set of
style pairs, and each has a weakness that is stated with the result:

    published   links in a published table of style relationships (metadata/relationships.csv);
                these cover the canon styles only
    region      styles of the same world region (metadata/styles.csv), a coarse stand-in
    hybrids     pairs that sources describe as mixed in one building (the mixed-style test set)

The test asks whether the share of errors that land on a related style is larger than it would be
if the same relationship graph were attached to the styles at random, each style staying in its
cohort.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from asu.evals.metrics import right_and_guess

REFERENCES = ("published", "region", "hybrids")
NEEDS = {
    "published": "relationships",
    "region": "styles",
    "hybrids": "hybrids",
}  # the table each reference is read from


def building_votes(rows: pd.DataFrame) -> np.ndarray:
    """A weight per photo that gives every building one vote, shared equally among its photos.

    One site can be most of a style's photos (all of them, for a few styles). Counted per photo,
    that one site decides where "the style's" errors go; counted per building it is one case.
    """
    return 1.0 / rows.groupby(["style", "scene_group"])["style"].transform("size").to_numpy(dtype=np.float64)


def confusion_matrix(
    rows: pd.DataFrame, probabilities: np.ndarray, classes: list[str], per_building: bool = False
) -> np.ndarray:
    """The true style in rows and the guessed style in columns: counts of photos, or of buildings (see building_votes)."""
    labels, guessed, _ = right_and_guess(rows, probabilities, classes)
    matrix = np.zeros((len(classes), len(classes)), dtype=np.float64 if per_building else np.int64)
    np.add.at(matrix, (labels, guessed), building_votes(rows) if per_building else 1)
    return matrix


def _count(value: float) -> int | float:
    """A count as it is reported: whole when it counts photos, to two decimals when it counts shared votes."""
    return int(value) if float(value).is_integer() else round(float(value), 2)


def _pairs_to_matrix(pairs, classes: list[str]) -> np.ndarray:
    index = {key: n for n, key in enumerate(classes)}
    related = np.zeros((len(classes), len(classes)), dtype=bool)
    for a, b in pairs:
        if a in index and b in index and a != b:
            related[index[a], index[b]] = related[index[b], index[a]] = True
    return related


def related_pairs(
    reference: str,
    classes: list[str],
    relationships: pd.DataFrame | None = None,
    styles: pd.DataFrame | None = None,
    hybrids: pd.DataFrame | None = None,
) -> np.ndarray:
    """A symmetric yes/no matrix over classes: which pairs of styles the reference treats as related."""
    if reference == "published":
        return _pairs_to_matrix(zip(relationships["style_a"], relationships["style_b"]), classes)
    if reference == "region":
        region = styles.set_index("key")["region"].reindex(classes).to_numpy()
        return (region[:, None] == region[None, :]) & ~np.eye(len(classes), dtype=bool)
    if reference == "hybrids":
        return _pairs_to_matrix(
            [(a, b) for names in hybrids["styles"] for a in names for b in names if a < b], classes
        )
    raise KeyError(f"Unknown reference {reference!r}. Known: {list(REFERENCES)}")


def _errors(confusion: np.ndarray) -> np.ndarray:
    errors = confusion.astype(np.float64).copy()
    np.fill_diagonal(errors, 0)
    return errors


def share_of_errors_inside(confusion: np.ndarray, blocks) -> float | None:
    """Share of errors whose guessed style is in the same block (cohort) as the true style."""
    errors, labels = _errors(confusion), np.asarray(blocks)
    return (
        float((errors * (labels[:, None] == labels[None, :])).sum() / errors.sum()) if errors.sum() else None
    )


def related_error_share(
    confusion: np.ndarray, related: np.ndarray, blocks=None, draws: int = 10000, seed: int = 13
) -> dict:
    """Share of errors that land on a related style, against chance.

    Chance is what the same errors give when the relationship graph is attached to the styles at
    random: `by_chance` is the mean share over `draws` such relabellings, and `p_value` the share
    of them that reach the observed share (a Mantel-style permutation test).

    With `blocks` (a label per style: its cohort) a style only trades places with styles of its
    own block. Errors seldom cross from one cohort to the other and the references' links seldom
    do either, so trading places across cohorts would count "stays in its cohort" as "lands on a
    related style".
    """
    errors = _errors(confusion)
    total = errors.sum()
    if total == 0 or not related.any():
        return {
            "errors": _count(total),
            "related_pairs": int(related.sum() // 2),
            "share_on_related": None,
            "p_value": None,
        }
    observed = float((errors * related).sum() / total)
    n = len(errors)
    labels = np.zeros(n, dtype=int) if blocks is None else pd.factorize(np.asarray(blocks))[0]
    members = [np.flatnonzero(labels == label) for label in np.unique(labels)]
    rng = np.random.default_rng(seed)
    shares = np.empty(draws)
    for draw in range(draws):
        order = np.arange(n)
        for member in members:
            order[member] = rng.permutation(member)
        shares[draw] = (errors * related[np.ix_(order, order)]).sum() / total
    chance = float(shares.mean())
    return {
        "errors": _count(total),
        "related_pairs": int(related.sum() // 2),
        "errors_on_related": _count((errors * related).sum()),
        "share_on_related": round(observed, 4),
        "by_chance": round(chance, 4),
        "times_chance": round(observed / chance, 2) if chance else None,
        "p_value": round((int((shares >= observed - 1e-12).sum()) + 1) / (draws + 1), 5),
    }


def relatedness_table(confusion: np.ndarray, classes: list[str], blocks=None, **sources) -> pd.DataFrame:
    """related_error_share for every reference whose source table was given (see related_pairs)."""
    rows = [
        {"reference": reference}
        | related_error_share(confusion, related_pairs(reference, classes, **sources), blocks)
        for reference in REFERENCES
        if sources.get(NEEDS[reference]) is not None
    ]
    return pd.DataFrame(rows)


def top_confusions(
    confusion: np.ndarray, classes: list[str], references: dict[str, np.ndarray], top: int = 25
) -> pd.DataFrame:
    """The most frequent errors, each marked with the references that treat the two styles as related.

    A pair is counted in both directions together (Ottoman taken for Safavid plus Safavid taken for
    Ottoman), since relatedness has no direction. `share_of_the_two_styles` is that count over
    everything the matrix holds of the two styles.
    """
    errors = _errors(confusion)
    both = errors + errors.T
    per_style = confusion.sum(axis=1)
    pairs = [
        (_count(both[a, b]), a, b)
        for a in range(len(classes))
        for b in range(a + 1, len(classes))
        if both[a, b]
    ]
    rows = []
    for count, a, b in sorted(pairs, reverse=True)[:top]:
        rows.append(
            {
                "style_a": classes[a], "style_b": classes[b], "errors": count,
                "a_taken_for_b": _count(errors[a, b]), "b_taken_for_a": _count(errors[b, a]),
                "share_of_the_two_styles": round(count / max(per_style[a] + per_style[b], 1e-12), 4),
                "related_by": "|".join(name for name, related in references.items() if related[a, b]),
            }
        )  # fmt: skip
    return pd.DataFrame(rows)


def mean_probabilities(
    rows: pd.DataFrame, probabilities: np.ndarray, classes: list[str], per_building: bool = False
) -> np.ndarray:
    """Per true style (rows), the mean probability the model gives each style (columns). Zero rows for absent styles.

    A softer picture of confusion than the count of errors: it also registers a second guess.
    per_building averages over buildings and not over photos (see building_votes).
    """
    labels, _, _ = right_and_guess(rows, probabilities, classes)
    votes = building_votes(rows) if per_building else np.ones(len(rows))
    sums = np.zeros((len(classes), len(classes)))
    np.add.at(sums, labels, probabilities * votes[:, None])
    return sums / np.maximum(np.bincount(labels, weights=votes, minlength=len(classes)), 1e-12)[:, None]


def style_linkage(soft: np.ndarray) -> np.ndarray:
    """Hierarchical clustering of the styles: the more probability two styles give each other, the closer they are."""
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import squareform

    closeness = (soft + soft.T) / 2
    far = -np.log10(closeness + 1e-4)
    distance = (far - far.min()) / max(far.max() - far.min(), 1e-12)
    np.fill_diagonal(distance, 0)
    return linkage(squareform(distance, checks=False), method="average")


def style_order(soft: np.ndarray) -> list[int]:
    """An order of the styles that puts styles confused with each other side by side, for drawing the matrix."""
    from scipy.cluster.hierarchy import leaves_list

    return leaves_list(style_linkage(soft)).tolist()
