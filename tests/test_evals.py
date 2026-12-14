"""The analyses, each on made-up predictions where the right answer is known."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from conftest import CLASSES, HYBRIDS, RELATIONSHIPS, STYLES, make_manifest, make_run, make_scores

from asu.data.fingerprint import split_fingerprint
from asu.evals import cohorts, confusions, intervals, ledger
from asu.evals.compare import comparison_table, finished_runs, paired_difference
from asu.evals.evaluate import measure_run
from asu.evals.hybrids import hybrid_building_metrics, hybrid_metrics
from asu.evals.metrics import calibration, style_metrics
from asu.evals.predictions import load_scored, predictions_path, read_predictions, write_predictions

# --- predictions ---------------------------------------------------------------------------------


def test_predictions_round_trip_and_come_back_with_their_manifest_rows(tmp_path, manifest):
    val = manifest[manifest["split"] == "val"]
    scores = make_scores(val, CLASSES, 0.8)
    write_predictions(
        predictions_path(tmp_path, "val"), val["image_id"].tolist()[::-1], scores[::-1], CLASSES
    )
    ids, saved, classes = read_predictions(predictions_path(tmp_path, "val"))
    assert (
        classes == CLASSES
        and ids == val["image_id"].tolist()[::-1]
        and np.allclose(saved, scores[::-1], atol=1e-6)
    )
    rows, _, _ = load_scored(tmp_path, manifest, "val")
    assert (
        rows["image_id"].tolist() == ids and rows["style"].tolist() == val["style"].tolist()[::-1]
    )  # the saved order is kept
    with pytest.raises(ValueError, match="6 styles"):
        write_predictions(tmp_path / "wrong.parquet", ["a"], np.ones((1, 3)), CLASSES)


def test_predictions_made_on_another_version_of_the_data_are_refused(tmp_path, manifest):
    make_run(tmp_path / "run", manifest)
    changed = manifest.assign(split=manifest["split"].where(manifest["image_id"] != "gothic/24", ""))
    with pytest.raises(ValueError, match="another version of the data"):
        load_scored(tmp_path / "run", changed, "val")
    assert split_fingerprint(changed) != split_fingerprint(manifest)
    assert split_fingerprint(manifest.sample(frac=1, random_state=1)) == split_fingerprint(
        manifest
    )  # row order does not matter


# --- intervals -----------------------------------------------------------------------------------


def test_an_interval_from_whole_buildings_is_wider_than_one_from_single_photos():
    rng = np.random.default_rng(0)
    right_per_building = rng.random(60) < 0.7
    right = np.repeat(right_per_building, 5)  # five photos of a building are all right or all wrong
    by_photo = intervals.mean_interval(right, np.arange(len(right)))
    by_building = intervals.mean_interval(right, np.repeat(np.arange(60), 5))
    assert by_building[0] < by_photo[0] < right.mean() < by_photo[1] < by_building[1]
    assert (
        intervals.mean_interval(right, np.repeat(np.arange(60), 5)) == by_building
    )  # the same seed gives the same draws


def test_intervals_of_differences_cover_zero_only_when_there_is_no_difference():
    rng = np.random.default_rng(1)
    groups = np.arange(600)
    good, bad, same = rng.random(600) < 0.9, rng.random(600) < 0.6, rng.random(600) < 0.9
    difference, low, high = intervals.paired_interval(good, bad, groups)
    assert difference == pytest.approx(good.mean() - bad.mean()) and 0 < low < difference < high
    _, low, high = intervals.paired_interval(good, same, groups)
    assert low < 0 < high
    first = np.arange(600) < 300
    values = np.where(first, good, bad)
    difference, low, high = intervals.difference_interval(values, first, groups)
    assert difference == pytest.approx(values[first].mean() - values[~first].mean()) and 0 < low < high
    assert intervals.sign_test(good, bad, groups)[2] < 0.001 and intervals.sign_test(good, good, groups) == (
        0,
        0,
        1.0,
    )


def test_the_sign_test_counts_a_building_once_however_many_photos_it_has():
    buildings = np.repeat(np.arange(6), 10)  # six buildings of ten photos; each is won whole by one model
    a, b = buildings < 4, buildings >= 4
    better_a, better_b, p = intervals.sign_test(a, b, buildings)
    assert (better_a, better_b) == (4, 2) and p == pytest.approx(
        0.6875
    )  # 40 photos against 20 would look sure: p = 0.013
    assert intervals.sign_test(a, b, np.arange(60))[2] == pytest.approx(0.0135, abs=1e-3)
    split = np.tile(
        [True, False], 30
    )  # each model right on half of every building: no building says anything
    assert intervals.sign_test(split, ~split, buildings) == (0, 0, 1.0)


def test_the_macro_interval_weighs_every_class_the_same():
    values = np.array([1.0] * 90 + [0.0] * 10)  # the large class is always right, the small one always wrong
    classes = np.array(["large"] * 90 + ["small"] * 10)
    low, high = intervals.macro_interval(values, classes, np.arange(100))
    assert low == pytest.approx(0.5) and high == pytest.approx(0.5)
    assert np.isnan(intervals.percentile_interval(np.array([np.nan]))).all()
    # a style with one building is in every resample: it is not dropped from the mean when it is not drawn
    values, classes = np.array([1.0] * 50 + [0.0] * 4), np.array(["many"] * 50 + ["one"] * 4)
    assert intervals.macro_interval(values, classes, np.r_[np.arange(50), [50] * 4]) == (0.5, 0.5)


# --- single-style metrics ------------------------------------------------------------------------


def test_style_metrics_count_every_building_once_and_report_the_parts_of_the_data():
    rows = pd.DataFrame(
        {
            "style": ["alpha"] * 4 + ["beta"] * 2, "cohort": ["canon25"] * 4 + ["added20"] * 2,
            "scene_group": [1, 1, 1, 2, 3, 4], "label_check": ["agrees", "", "", "", "sourced", ""],
            "saturation": [5.0, 80.0, 80.0, 80.0, 80.0, 5.0],
        }
    )  # fmt: skip
    guesses = ["alpha", "alpha", "alpha", "beta", "beta", "alpha"]
    probabilities = np.array([[0.9, 0.1] if guess == "alpha" else [0.1, 0.9] for guess in guesses])
    metrics = style_metrics(rows, probabilities, ["alpha", "beta"])
    assert metrics["top1"] == pytest.approx(4 / 6, abs=1e-4)
    assert metrics["top1_per_building"] == 0.5  # buildings 1 and 3 right, 2 and 4 wrong
    assert metrics["top1_by_cohort"] == {"added20": 0.5, "canon25": 0.75}
    assert metrics["top1_on_confirmed_labels"] == 1.0 and metrics["images_with_confirmed_labels"] == 2
    assert metrics["top1_by_label_evidence"] == {
        "folder only": {"images": 4, "top1": 0.5}, "sourced": {"images": 1, "top1": 1.0}, "wikidata": {"images": 1, "top1": 1.0},
    }  # fmt: skip
    assert metrics["top1_by_colour"] == {
        "black_and_white": {"images": 2, "top1": 0.5},
        "colour": {"images": 4, "top1": 0.75},
    }
    assert (
        metrics["by_style"]["alpha"]["most_confused_with"] == "beta"
        and metrics["by_style"]["alpha"]["buildings"] == 2
    )
    assert metrics["largest_confusions"][0]["images"] == 1
    assert metrics["cohort_gap"]["added20_minus_canon25"] == -0.25
    low, high = metrics["intervals"]["top1"]
    assert 0 <= low <= metrics["top1"] <= high <= 1
    assert "intervals" not in style_metrics(rows, probabilities, ["alpha", "beta"], intervals=False)


def test_ties_among_confusions_are_broken_by_name_whatever_the_order_of_the_photos():
    classes = ["alpha", "beta", "gamma"]
    rows = pd.DataFrame({"style": ["gamma", "gamma", "alpha", "alpha", "beta", "beta"], "cohort": "canon25",
                         "scene_group": range(6), "label_check": ""})  # fmt: skip
    guesses = ["beta", "alpha", "gamma", "beta", "gamma", "alpha"]  # every wrong pair once: a six-way tie
    probabilities = np.eye(3)[[classes.index(guess) for guess in guesses]]
    for order in ([0, 1, 2, 3, 4, 5], [5, 3, 1, 4, 2, 0]):
        metrics = style_metrics(
            rows.iloc[order].reset_index(drop=True), probabilities[order], classes, intervals=False
        )
        assert [(pair["true"], pair["predicted"]) for pair in metrics["largest_confusions"]] == [
            ("alpha", "beta"),
            ("alpha", "gamma"),
            ("beta", "alpha"),
            ("beta", "gamma"),
            ("gamma", "alpha"),
            ("gamma", "beta"),
        ]
        assert [metrics["by_style"][style]["most_confused_with"] for style in classes] == [
            "beta",
            "alpha",
            "alpha",
        ]


def test_calibration_error_is_the_gap_between_confidence_and_accuracy():
    sure_and_right = calibration(np.array([[0.95, 0.05]] * 20), np.array([True] * 19 + [False]))
    assert sure_and_right["expected_calibration_error"] == 0.0 and sure_and_right["bins"][0]["images"] == 20
    sure_and_wrong = calibration(np.array([[0.95, 0.05]] * 20), np.array([True] * 10 + [False] * 10))
    assert (
        sure_and_wrong["expected_calibration_error"] == pytest.approx(0.45)
        and sure_and_wrong["mean_confidence"] == 0.95
    )


# --- mixed styles --------------------------------------------------------------------------------


def test_hybrid_building_metrics_compare_the_top_guesses_with_the_true_styles():
    probabilities = np.array([0.5, 0.3, 0.15, 0.05])
    both = hybrid_building_metrics(probabilities, [0, 1])
    assert (both["all_found"], both["any_found"], both["share_found"], both["jaccard"]) == (
        True,
        True,
        1.0,
        1.0,
    )
    assert both["probability_on_true_styles"] == pytest.approx(0.4) and both["rank_score"] == pytest.approx(
        1.0
    )
    one = hybrid_building_metrics(probabilities, [0, 3])
    assert (one["all_found"], one["any_found"], one["share_found"]) == (False, True, 0.5)
    assert one["jaccard"] == pytest.approx(1 / 3) and one["rank_score"] == pytest.approx(
        (1 + 1 / 4) / (1 + 1 / 2)
    )


def test_hybrid_metrics_average_a_buildings_photos_and_report_untrained_styles_apart():
    classes = ["alpha", "beta", "gamma"]
    hybrids = pd.DataFrame(
        {
            "building": ["One", "Two", "Elsewhere"],
            "styles": [["alpha", "beta"], ["alpha", "gamma"], ["alpha", "omega"]],
            "images": [["a.jpg", "b.jpg"], ["c.jpg", "missing.jpg"], ["a.jpg", "b.jpg"]],
        }
    )  # fmt: skip
    scores = {
        "a.jpg": np.array([0.8, 0.1, 0.1]),
        "b.jpg": np.array([0.2, 0.7, 0.1]),
        "c.jpg": np.array([0.6, 0.3, 0.1]),
    }
    results = hybrid_metrics(hybrids, scores, classes, trained={"alpha", "beta"})
    assert (
        results["all"]["buildings"] == 2 and results["all"]["all_found"] == 0.5
    )  # "omega" is no class: that building is left out
    assert results["styles_all_trained"] == {"buildings": 1, "all_found": 1.0, "any_found": 1.0, "share_found": 1.0,
                                             "probability_on_true_styles": 0.45, "rank_score": 1.0, "jaccard": 1.0}  # fmt: skip
    assert results["by_number_of_styles"][2]["buildings"] == 2
    assert results["by_style"] == {
        "alpha": {"buildings": 2, "found": 1.0},
        "beta": {"buildings": 1, "found": 1.0},
        "gamma": {"buildings": 1, "found": 0.0},
    }
    first, second = results["buildings"]
    assert (
        first["guessed"] == ["alpha", "beta"]
        and first["rank_of_true"] == [1, 2]
        and second["rank_of_true"] == [1, 3]
    )
    assert set(results["all"]["intervals"]) >= {"all_found", "any_found"}
    assert hybrid_metrics(hybrids, {}, classes, trained=set())["all"] == {"buildings": 0}


def test_buildings_of_a_style_reported_apart_are_summarised_with_and_without_it(monkeypatch):
    import asu.evals.hybrids as module

    monkeypatch.setattr(module, "REPORTED_APART", ("gamma",))
    classes = ["alpha", "beta", "gamma"]
    hybrids = pd.DataFrame({"building": ["One", "Two"], "styles": [["alpha", "beta"], ["alpha", "gamma"]],
                            "images": [["a.jpg"], ["c.jpg"]]})  # fmt: skip
    scores = {"a.jpg": np.array([0.5, 0.4, 0.1]), "c.jpg": np.array([0.6, 0.3, 0.1])}
    apart = module.hybrid_metrics(hybrids, scores, classes, trained=set(classes))["apart"]["gamma"]
    assert (apart["with"]["buildings"], apart["with"]["all_found"], apart["with"]["any_found"]) == (
        1,
        0.0,
        1.0,
    )
    assert (apart["without"]["buildings"], apart["without"]["all_found"]) == (1, 1.0)


# --- question 1: the cohorts ---------------------------------------------------------------------


def test_the_style_table_joins_what_a_style_was_trained_on_with_how_it_scored(manifest):
    val = manifest[manifest["split"] == "val"].reset_index(drop=True)
    scores = make_scores(val, CLASSES, 1.0)
    scores[val["style"] == "khmer"] = make_scores(
        val[val["style"] == "khmer"], CLASSES, 0.0
    )  # every Khmer photo goes to Mughal
    table = cohorts.style_table(manifest, val, scores, CLASSES, STYLES).set_index("style")
    assert table.loc[
        "gothic", ["train_images", "train_buildings", "images", "buildings", "recall"]
    ].tolist() == [24, 12, 6, 3, 1.0]
    assert table.loc["gothic", "largest_site_share"] == pytest.approx(2 / 24, abs=1e-4)
    assert (
        table.loc["khmer", "recall"] == 0.0 and table.loc["khmer", "f1"] == 0.0 and table.index[-1] == "khmer"
    )  # sorted by recall
    assert table.loc["mughal", "precision"] < 1.0 and table.loc["mughal", "cohort"] == "added20"
    summary = cohorts.cohort_table(table.reset_index()).set_index("cohort")
    assert (
        summary.loc["added20", ["styles", "styles_under_half"]].tolist() == [3, 1]
        and summary.loc["canon25", "mean_recall"] == 1.0
    )


def test_the_adjusted_gap_separates_the_cohort_from_the_amount_of_training_data():
    rng = np.random.default_rng(0)
    train_images = rng.integers(50, 800, size=40)
    added = np.arange(40) % 2 == 0
    table = pd.DataFrame(
        {
            "cohort": np.where(added, "added20", "canon25"), "train_images": train_images, "largest_site_share": rng.random(40) * 0.5,
            "recall": 0.2 + 0.2 * np.log10(train_images) - 0.1 * added + rng.normal(0, 0.01, 40),
        }
    )  # fmt: skip
    result = cohorts.adjusted_gap(table)
    assert result["adjusted_gap"] == pytest.approx(-0.1, abs=0.02) and result[
        "per_tenfold_more_training_photos"
    ] == pytest.approx(0.2, abs=0.03)
    low, high = result["adjusted_gap_interval"]
    assert low < -0.1 < high < 0
    assert cohorts.adjusted_gap(table[table["cohort"] == "canon25"]) == {"styles": 20, "adjusted_gap": None}
    # few styles: a resample that holds one cohort only has no gap, and is left out and not counted as a gap of zero
    few = table.iloc[np.r_[np.flatnonzero(added)[:3], np.flatnonzero(~added)[:9]]]
    few = few.assign(recall=0.2 + 0.2 * np.log10(few["train_images"]) - 0.3 * (few["cohort"] == "added20"))
    assert cohorts.adjusted_gap(few)["adjusted_gap_interval"][1] < -0.2


# --- question 2: where the errors go -------------------------------------------------------------


def test_every_reference_gives_the_pairs_it_treats_as_related():
    sources = {"relationships": RELATIONSHIPS, "styles": STYLES, "hybrids": HYBRIDS}
    pairs = {name: confusions.related_pairs(name, CLASSES, **sources) for name in confusions.REFERENCES}
    at = {key: n for n, key in enumerate(CLASSES)}
    assert (
        pairs["published"].sum() == 2
        and pairs["published"][at["gothic"], at["tudor"]]
        and pairs["published"][at["tudor"], at["gothic"]]
    )
    assert (
        pairs["region"].sum() == 12
        and not pairs["region"][at["gothic"], at["khmer"]]
        and not pairs["region"].diagonal().any()
    )
    assert pairs["hybrids"].sum() == 6 and pairs["hybrids"][at["baroque"], at["ottoman"]]
    with pytest.raises(KeyError, match="Known"):
        confusions.related_pairs("astrology", CLASSES, **sources)


def test_errors_that_follow_a_reference_score_above_chance_and_random_errors_do_not():
    rng = np.random.default_rng(0)
    n = 12
    related = np.zeros((n, n), dtype=bool)
    for a in range(0, n, 2):  # six pairs of related styles
        related[a, a + 1] = related[a + 1, a] = True
    follows = np.eye(n, dtype=int) * 50
    follows[related] = 8
    follows += rng.integers(0, 2, size=(n, n)) * ~np.eye(n, dtype=bool)
    result = confusions.related_error_share(follows, related, draws=2000)
    assert result["share_on_related"] > 0.5 and result["times_chance"] > 5 and result["p_value"] < 0.01
    assert result["by_chance"] == pytest.approx(
        1 / (n - 1), abs=0.01
    )  # six pairs among 66: the share of pairs that are related
    spread = np.eye(n, dtype=int) * 50 + 3 * ~np.eye(n, dtype=bool)
    result = confusions.related_error_share(spread, related, draws=2000)
    assert result["share_on_related"] == pytest.approx(1 / (n - 1), abs=1e-3) and result["p_value"] == 1.0
    assert (
        confusions.related_error_share(np.eye(n, dtype=int), related)["share_on_related"] is None
    )  # no errors at all


def test_chance_keeps_every_style_in_its_cohort():
    n, cohort = 12, np.repeat(["canon25", "added20"], 6)
    same = cohort[:, None] == cohort[None, :]
    confusion = np.eye(n, dtype=int) * 50 + 4 * (
        same & ~np.eye(n, dtype=bool)
    )  # errors never leave the cohort, and are even inside it
    related = np.zeros((n, n), dtype=bool)
    for a, b in ((0, 1), (2, 3), (4, 5), (0, 5)):  # a reference that only links styles of the first cohort
        related[a, b] = related[b, a] = True
    assert confusions.share_of_errors_inside(confusion, cohort) == 1.0
    across = confusions.related_error_share(confusion, related, draws=2000)
    assert (
        across["p_value"] < 0.05 and across["times_chance"] > 1.5
    )  # staying in the cohort passes for relatedness
    within = confusions.related_error_share(confusion, related, blocks=cohort, draws=2000)
    assert (
        within["share_on_related"] == across["share_on_related"]
        and within["by_chance"] == within["share_on_related"]
    )
    assert within["times_chance"] == 1.0 and within["p_value"] == 1.0


def test_the_confusion_analysis_finds_the_look_alike_styles(manifest):
    rows = manifest[manifest["split"].isin(["train", "val"])].reset_index(drop=True)
    scores = make_scores(rows, CLASSES, 0.6)
    confusion = confusions.confusion_matrix(rows, scores, CLASSES)
    assert confusion.sum() == len(rows) and (confusion.sum(axis=1) == 30).all()
    sources = {"relationships": RELATIONSHIPS, "styles": STYLES, "hybrids": HYBRIDS}
    table = confusions.relatedness_table(confusion, CLASSES, **sources).set_index("reference")
    assert table.index.tolist() == list(confusions.REFERENCES)
    assert table.loc["region", "share_on_related"] > table.loc["region", "by_chance"]
    assert confusions.relatedness_table(confusion, CLASSES, styles=STYLES)["reference"].tolist() == ["region"]

    references = {
        name: confusions.related_pairs(name, CLASSES, **sources) for name in ("published", "region")
    }
    pairs = confusions.top_confusions(confusion, CLASSES, references, top=3)
    assert {pairs.loc[0, "style_a"], pairs.loc[0, "style_b"]} in ({"gothic", "tudor"}, {"khmer", "mughal"})
    assert (pairs["errors"] == pairs["a_taken_for_b"] + pairs["b_taken_for_a"]).all() and pairs[
        "errors"
    ].is_monotonic_decreasing
    assert set(pairs["related_by"]) <= {"published|region", "region", ""}

    soft = confusions.mean_probabilities(rows, scores, CLASSES)
    assert np.allclose(soft.sum(axis=1), 1.0)
    order = confusions.style_order(soft)
    assert (
        sorted(order) == list(range(6)) and abs(order.index(0) - order.index(2)) == 1
    )  # Gothic sits beside Tudor
    assert confusions.style_linkage(soft).shape == (5, 4)


def test_counting_per_building_gives_one_much_photographed_site_one_vote():
    rows = pd.DataFrame(
        {"style": ["gothic"] * 5 + ["tudor"] * 2, "scene_group": [1, 1, 1, 1, 2, 1, 1]}
    )  # tudor's group 1 is another building
    guesses = ["tudor", "tudor", "tudor", "gothic", "gothic", "tudor", "tudor"]
    classes = ["gothic", "tudor"]
    scores = np.array([[0.9, 0.1] if guess == "gothic" else [0.2, 0.8] for guess in guesses])
    assert confusions.building_votes(rows).tolist() == [0.25, 0.25, 0.25, 0.25, 1.0, 0.5, 0.5]
    assert confusions.confusion_matrix(rows, scores, classes).tolist() == [[2, 3], [0, 2]]
    per_building = confusions.confusion_matrix(rows, scores, classes, per_building=True)
    assert per_building.tolist() == [[1.25, 0.75], [0.0, 1.0]] and per_building.sum(axis=1).tolist() == [
        2.0,
        1.0,
    ]  # rows add up to buildings

    by_photo = confusions.mean_probabilities(rows, scores, classes)
    by_building = confusions.mean_probabilities(rows, scores, classes, per_building=True)
    assert by_photo[0] == pytest.approx([(2 * 0.9 + 3 * 0.2) / 5, (2 * 0.1 + 3 * 0.8) / 5])
    assert by_building[0] == pytest.approx([((0.9 + 3 * 0.2) / 4 + 0.9) / 2, ((0.1 + 3 * 0.8) / 4 + 0.1) / 2])
    assert np.allclose(by_building.sum(axis=1), 1.0)

    related = np.array([[False, True], [True, False]])
    result = confusions.related_error_share(per_building, related, draws=50)
    assert (
        result["errors"] == 0.75 and result["errors_on_related"] == 0.75 and result["share_on_related"] == 1.0
    )
    pairs = confusions.top_confusions(per_building, classes, {"published": related})
    assert pairs.loc[
        0, ["errors", "a_taken_for_b", "b_taken_for_a", "share_of_the_two_styles", "related_by"]
    ].tolist() == [0.75, 0.75, 0, 0.25, "published"]
    assert (
        confusions.top_confusions(confusions.confusion_matrix(rows, scores, classes), classes, {}).loc[
            0, "errors"
        ]
        == 3
    )  # photos stay whole numbers


# --- the test split ledger -----------------------------------------------------------------------


def test_the_ledger_allows_one_use_of_the_test_split_per_run_and_data_version(tmp_path):
    book = tmp_path / "results" / "test_ledger.csv"
    assert len(ledger.recorded_uses(book)) == 0
    ledger.check_use("resnet", "abc", path=book)
    ledger.record_use("resnet", "abc", path=book)
    with pytest.raises(ledger.AlreadyScored, match="already scored"):
        ledger.check_use("resnet", "abc", path=book)
    ledger.check_use("resnet", "abc", reason="the first scoring crashed half way", path=book)
    ledger.record_use("resnet", "abc", "the first scoring crashed half way", path=book)
    ledger.check_use("resnet", "def", path=book)  # new data: a new first use
    ledger.check_use("dinov2", "abc", path=book)
    uses = ledger.recorded_uses(book)
    assert uses["run"].tolist() == ["resnet", "resnet"] and uses["note"].tolist() == [
        "",
        "the first scoring crashed half way",
    ]


# --- measuring and comparing runs ----------------------------------------------------------------


def test_a_run_is_measured_from_its_saved_predictions_alone(tmp_path, manifest):
    run = make_run(tmp_path / "run", manifest, accuracy=0.8)
    results = measure_run(run, manifest, "val", HYBRIDS)
    assert results["data"] == split_fingerprint(manifest) and results["styles"]["images"] == 36
    assert results["hybrids"]["all"]["buildings"] == 3
    assert json.loads((run / "metrics_val.json").read_text())["styles"]["top1"] == results["styles"]["top1"]
    assert "hybrids" not in measure_run(run, manifest, "val")
    with pytest.raises(FileNotFoundError):
        measure_run(tmp_path / "nothing", manifest)


def test_the_comparison_table_ranks_runs_and_lists_what_is_not_trained(tmp_path, manifest):
    better = make_run(tmp_path / "better", manifest, accuracy=0.95, recipe="resnet50_two_stage")
    worse = make_run(
        tmp_path / "worse", manifest, accuracy=0.5, seed=5, recipe="dinov2_vitl_finetune", family="dinov2"
    )
    make_run(
        tmp_path / "canon_only",
        manifest,
        classes=CLASSES[:3],
        recipe="efficientnetv2_l_gradual",
        cohort="canon25",
    )
    assert [run.name for run in finished_runs(tmp_path)] == [
        "better",
        "canon_only",
        "worse",
    ] and finished_runs(tmp_path / "none") == []
    measure_run(better, manifest, "val", HYBRIDS)
    measure_run(worse, manifest, "val", HYBRIDS)
    planned = {
        "resnet50_two_stage": "resnet",
        "efficientnetv2_l_gradual": "efficientnet",
        "dinov2_vitl_finetune": "dinov2",
    }
    table = comparison_table(finished_runs(tmp_path), "val", planned)
    assert table["run"].tolist() == ["better", "worse", "canon_only", "efficientnetv2_l_gradual"]
    assert table["status"].tolist() == [
        "measured",
        "measured",
        "trained, not measured",
        "not trained",
    ]  # a one-cohort run is no full run
    assert (
        table.loc[0, "top1"] > table.loc[1, "top1"]
        and table.loc[0, "hybrid_buildings"] == 3
        and table.loc[0, "minutes"] == 1.5
    )

    difference = paired_difference(better, worse, manifest)
    assert (
        difference["images"] == 36
        and difference["a_minus_b"] > 0.2
        and difference["low"] > 0
        and difference["p_value"] < 0.01
    )
    assert difference["buildings_a_better"] > difference["buildings_b_better"]
    on_canon = paired_difference(tmp_path / "canon_only", better, manifest)
    assert on_canon["images"] == 18  # only the photos both were scored on


def test_the_toy_manifest_is_shaped_like_the_real_one():
    manifest = make_manifest()
    used = manifest[manifest["split"] != ""]
    assert used.groupby("scene_group")["split"].nunique().max() == 1
    assert used["split"].value_counts().to_dict() == {"train": 144, "test": 60, "val": 36}
