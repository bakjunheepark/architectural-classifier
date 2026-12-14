"""Build results/: every table and figure, and pages that state the numbers.

The report is rebuilt from saved predictions, so it needs no GPU and can be rerun whenever a run
is added or an analysis changes. It reads one split ("val" until the final models are chosen,
"test" once at the end) and leaves out any run that was made on another version of the data.

    results/README.md              the models side by side
    results/tables, figures        the comparison
    results/runs/<run>/            the run's record and predictions (no weights), its tables,
                                   figures and a page that walks through the three questions
"""

from __future__ import annotations

import json
import shutil
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from asu.data.fingerprint import split_fingerprint
from asu.evals import cohorts, confusions
from asu.evals.compare import comparison_table, paired_difference
from asu.evals.evaluate import measure_run, read_run
from asu.evals.hybrids import MEASURES
from asu.evals.intervals import mean_interval
from asu.evals.ledger import recorded_uses
from asu.evals.metrics import BLACK_AND_WHITE_BELOW, LABEL_TIERS, right_and_guess
from asu.evals.predictions import load_scored, predictions_path
from asu.report import figures
from asu.report.style import p_value, percent, points
from asu.train.recipes import MAIN, RECIPES

DEFAULT_SEED = 13  # a run with another seed is a repeat, not the reported run

CAVEAT_COHORTS = (
    "Every added style comes from one photo collection and every canon style from another, so this "
    "comparison cannot separate the styles from the way their photos were collected."
)


def publish_run(run_dir: Path, into: Path) -> Path:
    """Copy a run's record, metrics and predictions (everything but the weights) to `into`. Returns `into`."""
    if run_dir.resolve() == into.resolve():
        return into
    (into / "predictions").mkdir(parents=True, exist_ok=True)
    for name in ("run.json", "history.json", "metrics_val.json", "metrics_test.json"):
        if (run_dir / name).exists():
            shutil.copy2(run_dir / name, into / name)
    for table in (run_dir / "predictions").glob("*.parquet"):
        shutil.copy2(table, into / "predictions" / table.name)
    return into


def slice_table(rows: pd.DataFrame, probabilities: np.ndarray, classes: list[str]) -> pd.DataFrame:
    """Top-1 accuracy with its interval on all photos and on parts: by cohort, by label evidence, by colour."""
    _, _, right = right_and_guess(rows, probabilities, classes)
    tier = rows["label_check"].map(LABEL_TIERS).fillna("folder only")
    parts = [("All photos", np.ones(len(rows), dtype=bool))]
    parts += [
        (f"Cohort: {cohort}", (rows["cohort"] == cohort).to_numpy())
        for cohort in sorted(rows["cohort"].unique())
    ]
    parts += [
        (f"Label evidence: {name}", (tier == name).to_numpy())
        for name in ("sourced", "wikidata", "folder only")
    ]
    if "saturation" in rows:
        grey = (rows["saturation"] < BLACK_AND_WHITE_BELOW).to_numpy()
        parts += [("Colour photos", ~grey), ("Black-and-white photos", grey)]
    table = []
    for name, inside in parts:
        if inside.sum() >= 2:
            low, high = mean_interval(right[inside], rows.loc[inside, "scene_group"].to_numpy())
            table.append(
                {
                    "slice": name,
                    "images": int(inside.sum()),
                    "top1": round(float(right[inside].mean()), 4),
                    "low": round(low, 4),
                    "high": round(high, 4),
                }
            )
    return pd.DataFrame(table)


def weak_styles(style_scores: pd.DataFrame) -> str:
    """The styles with recall under 50%, weakest first, each with a note when one site is half or more of what it was trained on."""
    weak = style_scores[style_scores["recall"] < 0.5].sort_values("recall")
    notes = [
        f", one site is {100 * share:.0f}% of its training photos" if share >= 0.5 else ""
        for share in weak["largest_site_share"]
    ]
    return (
        ", ".join(
            f"{row.name} ({100 * row.recall:.0f}%{note})" for row, note in zip(weak.itertuples(), notes)
        )
        or "none"
    )


def _markdown(frame: pd.DataFrame) -> str:
    cells = frame.astype(object).where(frame.notna(), "").astype(str)
    lines = ["| " + " | ".join(cells.columns) + " |", "|" + "---|" * len(cells.columns)]
    return "\n".join(
        lines + ["| " + " | ".join(row) + " |" for row in cells.itertuples(index=False, name=None)]
    )


def _range(low: float | None, high: float | None, as_points: bool = False) -> str:
    if low is None or high is None or pd.isna(low):
        return ""
    return (
        f" ({100 * low:+.1f} to {100 * high:+.1f})"
        if as_points
        else f" ({100 * low:.1f} to {100 * high:.1f})"
    )


def run_report(
    run_dir: Path,
    out_dir: Path,
    manifest: pd.DataFrame,
    styles: pd.DataFrame,
    relationships: pd.DataFrame | None = None,
    hybrids: pd.DataFrame | None = None,
    split: str = "val",
) -> dict:
    """Every table, figure and the page for one measured run, written to out_dir. Returns the run's metrics."""
    record = read_run(run_dir)
    name = record["run"]
    metrics = measure_run(run_dir, manifest, split, hybrids)
    rows, probabilities, classes = load_scored(run_dir, manifest, split)
    tables, plots = out_dir / "tables", out_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    known = styles[styles["key"].isin(classes)]
    names = dict(zip(styles["key"], styles["name"])) if "name" in styles else {key: key for key in classes}
    page = [f"# {name}", ""]
    measured = metrics["styles"]
    page += [
        (
            f"{record.get('settings', {}).get('about', '')} Trained on {record['train_images']} photos of {len(record['styles_trained'])} styles. "
            f"Measured on the {split} split: {measured['images']} photos of {measured['buildings']} buildings. Data version `{metrics['data']}`."
        ),
        "",
        "Intervals are 95%, from resampling buildings. Exact values are in `tables/`.",
        "",
    ]
    interval = measured.get("intervals", {})
    headline = pd.DataFrame(
        [
            ("Top-1 accuracy", percent(measured["top1"]) + _range(*interval.get("top1", (None, None)))),
            ("Top-3 accuracy", percent(measured["top3"]) + _range(*interval.get("top3", (None, None)))),
            (
                "Recall averaged over styles",
                percent(measured["mean_recall_over_styles"])
                + _range(*interval.get("mean_recall_over_styles", (None, None))),
            ),
            ("F1 averaged over styles", percent(measured["mean_f1_over_styles"])),
            ("Accuracy counted once per building", percent(measured["top1_per_building"])),
            ("Calibration error", percent(measured["calibration"]["expected_calibration_error"])),
        ],
        columns=["Measure", f"{split} split"],
    )
    page += [_markdown(headline), ""]
    if (run_dir / "history.json").exists():
        figures.training_curves(
            json.loads((run_dir / "history.json").read_text()), plots / "training_curves.png", name
        )
        page += ["![Training curves](figures/training_curves.png)", ""]

    # Question 1: the two cohorts
    style_scores = cohorts.style_table(manifest, rows, probabilities, classes, known)
    style_scores.to_csv(tables / "styles.csv", index=False)
    cohorts.cohort_table(style_scores).to_csv(tables / "cohorts.csv", index=False)
    slices = slice_table(rows, probabilities, classes)
    slices.to_csv(tables / "slices.csv", index=False)
    figures.recall_by_style(style_scores, plots / "recall_by_style.png", name, split)
    figures.recall_against_training(style_scores, plots / "recall_against_training.png", name, split)
    figures.slices(slices, plots / "slices.png", name, split)
    adjusted = cohorts.adjusted_gap(style_scores)
    page += ["## Question 1: are the added styles learned as well as the canon styles?", ""]
    by_cohort = measured["top1_by_cohort"]
    if "cohort_gap" in measured:
        gap = measured["cohort_gap"]
        page += [
            f"- Top-1 accuracy is {percent(by_cohort['added20'])} on the 20 added styles and {percent(by_cohort['canon25'])} on the "
            + f"25 canon styles: a difference of {points(gap['added20_minus_canon25'])}{_range(gap['low'], gap['high'], as_points=True)}."
        ]
    else:
        page += [
            f"- This run has one cohort only: {', '.join(f'{cohort} {percent(value)}' for cohort, value in by_cohort.items())}."
        ]
    if adjusted.get("adjusted_gap") is not None:
        low, high = adjusted["adjusted_gap_interval"]
        page += [
            f"- Recall averaged over styles differs by {points(adjusted['raw_gap_in_mean_recall'])} (added minus canon). Between two styles with "
            + "the same number of training photos and the same share taken by their largest site, the fitted difference is "
            + f"{points(adjusted['adjusted_gap'])}{_range(low, high, as_points=True)}."
        ]
    page += [f"- Styles with recall under 50%: {weak_styles(style_scores)}.", f"- {CAVEAT_COHORTS}", ""]
    page += [
        "![Recall per style](figures/recall_by_style.png)",
        "",
        "![Recall against training photos](figures/recall_against_training.png)",
        "",
    ]

    # Question 2: where the errors go
    scope = f"{split} split"
    scope_rows, scope_scores, _ = load_scored(run_dir, manifest, split)
    photo_counts = confusions.confusion_matrix(scope_rows, scope_scores, classes)
    pd.DataFrame(photo_counts, index=classes, columns=classes).rename_axis("true").to_csv(
        tables / "confusion.csv"
    )
    confusion = confusions.confusion_matrix(scope_rows, scope_scores, classes, per_building=True)
    soft = confusions.mean_probabilities(scope_rows, scope_scores, classes, per_building=True)
    pd.DataFrame(confusion.round(4), index=classes, columns=classes).rename_axis("true").to_csv(
        tables / "confusion_per_building.csv"
    )
    sources = {
        "relationships": relationships,
        "styles": known if "region" in known else None,
        "hybrids": hybrids,
    }
    cohort_of = known.set_index("key")["cohort"].reindex(classes).fillna("").tolist()
    related = confusions.relatedness_table(confusion, classes, blocks=cohort_of, **sources)
    related.to_csv(tables / "relatedness.csv", index=False)
    references = {
        ref: confusions.related_pairs(ref, classes, **sources)
        for ref in confusions.REFERENCES
        if sources.get(confusions.NEEDS[ref]) is not None
    }
    pairs = confusions.top_confusions(confusion, classes, references)
    pairs.to_csv(tables / "confusions.csv", index=False)
    label = [names.get(key, key) for key in classes]
    figures.confusion_heatmap(
        confusion, label, confusions.style_order(soft), plots / "confusion.png", name, scope
    )
    figures.style_tree(
        confusions.style_linkage(soft), label, cohort_of, plots / "style_tree.png", name, scope
    )
    wrong, wrong_photos = (
        confusion.sum() - np.trace(confusion),
        int(photo_counts.sum() - np.trace(photo_counts)),
    )
    page += [
        "## Question 2: when it is wrong, does it choose a related style?", "",
        f"Counted on {scope}. Every building counts once, shared equally among its photos, so that one much-photographed site "
        + "cannot decide where a style's errors go: a building with four photos, one of them named wrongly, adds a quarter of an error. "
        + f"That gives {wrong:.1f} errors among {confusion.sum():.0f} buildings ({wrong_photos} of {int(photo_counts.sum())} photos are named wrongly; "
        + "`tables/confusion.csv` has the plain count of photos).", "",
    ]  # fmt: skip
    if len(pairs):
        figures.largest_confusions(pairs.head(20), names, plots / "largest_confusions.png", name, scope)
    tested = (
        related.dropna(subset=["share_on_related"]) if "share_on_related" in related else related.iloc[:0]
    )
    inside = confusions.share_of_errors_inside(confusion, cohort_of)
    within = (
        f", every style staying in its cohort: {percent(inside)} of the errors stay inside the cohort of the true style, and a comparison "
        + "across all styles would count that as relatedness"
        if len(set(cohort_of)) > 1 and inside is not None
        else ""
    )
    if len(tested):
        figures.related_errors(related, plots / "related_errors.png", name, scope)
        shown = pd.DataFrame(
            {
                "Reference": tested["reference"].map(figures.REFERENCE_NAMES).tolist(),
                "Related pairs": tested["related_pairs"].tolist(),
                "Share of errors on them": tested["share_on_related"].map(percent).tolist(),
                "By chance": tested["by_chance"].map(percent).tolist(),
                "Times chance": [
                    "" if pd.isna(value) else f"{value:.1f}" for value in tested["times_chance"]
                ],
                "p": [p_value(value).removeprefix("p = ").removeprefix("p ") for value in tested["p_value"]],
            }
        )
        page += [
            _markdown(shown), "",
            "The share is of all errors: those that land on a style the reference relates to the true one. Chance is the same share "
            + f"with the reference's links attached to the styles at random{within}. `p` is the share of such relabellings that reach the observed share.", "",
            "![Errors on related styles](figures/related_errors.png)", "",
        ]  # fmt: skip
    if len(pairs):
        page += ["![The most confused pairs](figures/largest_confusions.png)", ""]
    page += [
        "![Where the errors go](figures/confusion.png)",
        "",
        "![Styles as the model groups them](figures/style_tree.png)",
        "",
    ]

    # Question 3: mixed styles
    mixed = metrics.get("hybrids", {})
    if mixed.get("all", {}).get("buildings"):
        buildings = pd.DataFrame(mixed["buildings"])
        buildings.assign(
            **{
                column: buildings[column].map(json.dumps)
                for column in ("styles", "guessed", "top5", "rank_of_true")
            }
        ).to_csv(tables / "hybrids.csv", index=False)
        figures.hybrid_summary(mixed, plots / "hybrid_summary.png", name)
        figures.hybrid_ranks(buildings, plots / "hybrid_ranks.png", name)
        everything, ranges = mixed["all"], mixed["all"].get("intervals", {})
        page += [
            "## Question 3: can it see mixed styles?", "",
            f"For each of {everything['buildings']} buildings that sources describe as mixing two or three styles, the probabilities are "
            + "averaged over its two photos and its top guesses (as many as it has styles) are compared with those styles.", "",
            _markdown(pd.DataFrame([(figures.MEASURE_NAMES[m], percent(everything[m]) + _range(*ranges.get(m, (None, None)))) for m in MEASURES], columns=["Measure", "All buildings"])), "",
            "![Mixed-style recovery](figures/hybrid_summary.png)", "", "![Building by building](figures/hybrid_ranks.png)", "",
        ]  # fmt: skip
        for style, parts in mixed.get("apart", {}).items():
            if not parts["with"]["buildings"]:
                continue
            style_name = names.get(style, style)
            shown = [
                (f"with a {style_name} label", parts["with"]),
                (f"without a {style_name} label", parts["without"]),
            ]
            page += [
                f"Buildings labelled {style_name} are shown apart, because the {style_name} class in training may not match what those buildings show:", "",
                _markdown(pd.DataFrame([
                    (which, part["buildings"], percent(part["all_found"]), percent(part["any_found"]), percent(part["share_found"]))
                    for which, part in shown if part["buildings"]
                ], columns=["Buildings", "Number", "Every style found", "At least one found", "Share of styles found"])), "",
            ]  # fmt: skip

    # Where the labels and the confidence stand
    pd.DataFrame(measured["calibration"]["bins"]).to_csv(tables / "calibration.csv", index=False)
    figures.calibration_curve(measured["calibration"], plots / "calibration.png", name, split)
    parts = pd.DataFrame(
        {
            "Part": slices["slice"],
            "Photos": slices["images"],
            "Top-1": [percent(row.top1) + _range(row.low, row.high) for row in slices.itertuples()],
        }
    )
    page += ["## Parts of the data, and confidence", "", _markdown(parts), ""]
    page += [
        "![Accuracy on parts of the data](figures/slices.png)",
        "",
        "![Confidence against accuracy](figures/calibration.png)",
        "",
    ]
    (out_dir / "README.md").write_text("\n".join(page))
    return metrics


def _headline_columns(models: pd.DataFrame) -> pd.DataFrame:
    """The comparison table as it is shown on the page."""
    return pd.DataFrame(
        {
            "Model": [f"[{run}](runs/{run}/README.md)" for run in models["run"]],
            "Top-1": [percent(row.top1) + _range(row.top1_low, row.top1_high) for row in models.itertuples()],
            "Top-3": models["top3"].map(percent).tolist(),
            "Recall over styles": models["mean_recall_over_styles"].map(percent).tolist(),
            "Per building": models["top1_per_building"].map(percent).tolist(),
            "Canon 25": models["top1_canon25"].map(percent).tolist(),
            "Added 20": models["top1_added20"].map(percent).tolist(),
            "Mixed: every style": models["hybrid_all_found"].map(percent).tolist(),
            "Mixed: at least one": models["hybrid_any_found"].map(percent).tolist(),
        }
    )


def build_report(
    run_dirs: list[Path],
    out_dir: Path,
    manifest: pd.DataFrame,
    styles: pd.DataFrame,
    relationships: pd.DataFrame | None = None,
    hybrids: pd.DataFrame | None = None,
    split: str = "val",
    ledger: Path | None = None,
) -> Path:
    """Rebuild results/ from the given runs. Returns the path of the top-level page."""
    version = split_fingerprint(manifest)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    published, skipped = [], []
    for run_dir in sorted(run_dirs):
        record = read_run(run_dir)
        if record.get("limit_per_style") or record.get("pretrained") is False:
            continue  # a trial on a few images, or on untrained weights, measures nothing
        if record["data"] != version:
            skipped.append((record["run"], f"made on data version `{record['data']}`"))
        elif not predictions_path(run_dir, split).exists():
            skipped.append((record["run"], f"not scored on the {split} split yet"))
        else:
            target = publish_run(run_dir, out_dir / "runs" / record["run"])
            run_report(target, target, manifest, styles, relationships, hybrids, split)
            published.append(target)

    main = {recipe: RECIPES[recipe].family for recipe in MAIN}
    everything = comparison_table(published, split, planned=main)
    everything.to_csv(out_dir / "tables" / "models.csv", index=False)
    one_cohort = (
        everything["cohort"].fillna("") != ""
        if "cohort" in everything
        else pd.Series(False, index=everything.index)
    )
    models = everything[~one_cohort]
    figures.model_comparison(models, out_dir / "figures" / "models.png", split)

    used = manifest[manifest["split"] == split]
    uses = recorded_uses(ledger) if ledger else recorded_uses()
    page = [
        "# Results", "",
        f"Built by `asu report` on {date.today().isoformat()} from saved predictions, on the **{split}** split "
        + f"({len(used)} photos of {used.groupby(['style', 'scene_group']).ngroups} buildings), data version `{version}`. "
        + "Nothing here is typed by hand: rerun the command to rebuild every table, figure and page.", "",
        f"The test split has been scored {len(uses)} time{'s' if len(uses) != 1 else ''} so far (`test_ledger.csv`).", "",
        "## Models", "",
    ]  # fmt: skip
    full = models[models["status"] == "measured"]
    if len(full):
        page += [_markdown(_headline_columns(full)), ""]
    waiting = models[models["status"] != "measured"]
    if len(waiting):
        page += [
            "Not measured yet: "
            + ", ".join(f"`{row.run}` ({row.status})" for row in waiting.itertuples())
            + ".",
            "",
        ]
    if skipped:
        page += ["Left out: " + "; ".join(f"`{run}` ({why})" for run, why in skipped) + ".", ""]
    page += ["![Models compared](figures/models.png)", ""]

    def difference_table(pairs: list[tuple[str, str]], name: str) -> str:
        rows = pd.DataFrame(
            [paired_difference(out_dir / "runs" / a, out_dir / "runs" / b, manifest, split) for a, b in pairs]
        )
        rows.to_csv(out_dir / "tables" / f"{name}.csv", index=False)
        shown = pd.DataFrame(
            {
                "A": rows["a"], "B": rows["b"], "Photos": rows["images"],
                "A minus B": [points(row.a_minus_b) + _range(row.low, row.high, as_points=True) for row in rows.itertuples()],
                "Buildings where A is better": rows["buildings_a_better"], "Buildings where B is better": rows["buildings_b_better"],
                "Sign test over buildings": [p_value(value) for value in rows["p_value"]],
            }
        )  # fmt: skip
        return _markdown(shown)

    # The reference is the most accurate recipe as first trained (the default seed); a repeat with another seed is compared with it.
    first = full[full["seed"].fillna(DEFAULT_SEED) == DEFAULT_SEED] if "seed" in full else full
    ranked = full["run"].tolist()
    if len(ranked) > 1 and len(first):
        reference = first["run"].iloc[0]
        page += [
            f"`{reference}` against each other model on the same photos: the difference in top-1 with its interval, and the exact sign test.", "",
            difference_table([(reference, other) for other in ranked if other != reference], "model_differences"), "",
        ]  # fmt: skip
    cohort_runs = everything[one_cohort]
    if len(cohort_runs):
        whole_run_of = dict(zip(full["recipe"], full["run"]))
        pairs = [
            (row.run, whole_run_of[row.recipe])
            for row in cohort_runs.itertuples()
            if row.recipe in whole_run_of
        ]
        page += [
            "## Trained on one cohort only", "",
            "A model that only has to tell one cohort's styles apart, measured on that cohort's photos.", "",
            _markdown(_headline_columns(cohort_runs).drop(columns=["Canon 25", "Added 20"]).assign(Cohort=cohort_runs["cohort"].tolist())), "",
        ]  # fmt: skip
        if pairs:
            page += [
                "Against the model of the same recipe trained on all 45 styles, on the same photos (a negative difference means "
                + "the 45-style model is better on them):", "",
                difference_table(pairs, "cohort_differences"), "",
            ]  # fmt: skip

    (out_dir / "README.md").write_text("\n".join(page))
    return out_dir / "README.md"
