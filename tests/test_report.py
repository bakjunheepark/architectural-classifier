"""The figures and the generated results pages, built from made-up runs."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import CLASSES, HYBRIDS, RELATIONSHIPS, STYLES, make_run

pytest.importorskip("matplotlib")

from asu.evals.compare import comparison_table, finished_runs
from asu.evals.evaluate import measure_run
from asu.report import figures
from asu.report.build import build_report, publish_run, run_report, slice_table, weak_styles
from asu.report.style import SUBTITLE_LINE, make_square, new_figure, p_value, percent, points, save

HISTORY = [
    {"epoch": n + 1, "phase": "head" if n < 2 else "all layers", "train_loss": 2.0 - 0.3 * n, "train_accuracy": 0.3 + 0.1 * n,
     "val_loss": 2.1 - 0.25 * n, "val_accuracy": 0.25 + 0.1 * n, "seconds": 1.0}
    for n in range(5)
]  # fmt: skip


def _is_picture(path: Path) -> bool:
    return path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and path.stat().st_size > 5000


def _links(page: Path) -> list[Path]:
    """Every file a generated page points to."""
    return [
        page.parent / target
        for target in re.findall(r"\]\(([^)#]+)\)", page.read_text())
        if "://" not in target
    ]


def test_numbers_are_written_the_same_way_everywhere():
    assert (percent(0.8123), percent(0.8123, 0), percent(None), percent(float("nan"))) == (
        "81.2%",
        "81%",
        "n/a",
        "n/a",
    )
    assert (points(-0.0312), points(0.2), points(None)) == ("-3.1 pts", "+20.0 pts", "n/a")
    assert (p_value(0.0178), p_value(0.5), p_value(0.0001)) == ("p = 0.018", "p = 0.500", "p < 0.001")


def test_a_long_subtitle_is_wrapped_and_makes_the_figure_taller_not_the_plot_smaller(tmp_path):
    def plot_height(subtitle: str) -> tuple[float, float]:
        figure, (ax,) = new_figure(4.0, 2.5)
        ax.plot([0, 1], [0, 1])
        save(figure, tmp_path / "figure.png", "A title", subtitle)
        return figure.get_figheight(), ax.get_window_extent().height

    short, long = (
        plot_height("One line."),
        plot_height("A subtitle that needs more room than one line of this narrow figure has. " * 3),
    )
    lines = round((long[0] - short[0]) / SUBTITLE_LINE) + 1
    assert short[0] == 2.5 and lines >= 3 and long[1] == pytest.approx(short[1], abs=1.0)
    assert _is_picture(tmp_path / "figure.png")


def test_a_matrix_gets_square_cells_whatever_its_labels_need():
    figure, (ax,) = new_figure(6.0, 3.0)
    ax.imshow(np.eye(5), aspect="auto")
    ax.set_xticks(range(5), ["a rather long name of a style"] * 5, rotation=90)
    make_square(figure, ax)
    figure.draw_without_rendering()
    box = ax.get_window_extent()
    assert box.width == pytest.approx(box.height, rel=0.01) and box.height > 100


def test_names_beside_points_move_to_the_side_that_covers_nothing_and_never_cover_each_other():
    _, (ax,) = new_figure(6.0, 3.0)
    marks = np.array(
        [[0.50, 0.5], [0.56, 0.5], [0.2, 0.2], [0.98, 0.8]]
    )  # the second mark sits where the first one's name would go
    ax.scatter(marks[:, 0], marks[:, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    figures._name_points(
        ax,
        [
            (0.50, 0.5, "crowded on the right"),
            (0.2, 0.2, "free"),
            (0.98, 0.8, "at the right edge of the page"),
        ],
        marks,
    )
    side = {text.get_text(): text.get_horizontalalignment() for text in ax.texts}
    assert side == {
        "crowded on the right": "right",
        "free": "left",
        "at the right edge of the page": "right",
    }  # "right"-aligned text sits left of its mark

    _, (ax,) = new_figure(6.0, 3.0)
    pile = np.array(
        [[0.5, 0.5]] * 6
    )  # six styles on one spot: four names fit around it, the rest are left to the table
    ax.scatter(pile[:, 0], pile[:, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    figures._name_points(ax, [(0.5, 0.5, f"style number {n}") for n in range(6)], pile)
    assert [text.get_text() for text in ax.texts] == [f"style number {n}" for n in range(4)]


def test_weak_styles_are_listed_weakest_first_with_a_note_when_one_site_dominates():
    scores = pd.DataFrame(
        {
            "name": ["Gothic", "Khmer", "Jain", "Tudor"],
            "recall": [0.9, 0.0, 0.18, 0.4],
            "largest_site_share": [0.1, 1.0, 0.2, float("nan")],
        }
    )
    assert (
        weak_styles(scores) == "Khmer (0%, one site is 100% of its training photos), Jain (18%), Tudor (40%)"
    )
    assert weak_styles(scores.iloc[:1]) == "none"


def test_every_table_and_figure_of_a_run_is_built_from_its_saved_predictions(tmp_path, manifest):
    run = make_run(tmp_path / "runs" / "toy", manifest, accuracy=0.7)
    (run / "history.json").write_text(json.dumps(HISTORY))
    out = tmp_path / "out"
    metrics = run_report(run, out, manifest, STYLES, RELATIONSHIPS, HYBRIDS)
    assert metrics["styles"]["images"] == 36

    drawn = {path.stem for path in (out / "figures").glob("*.png")}
    assert drawn == {
        "training_curves", "recall_by_style", "recall_against_training", "slices", "confusion", "style_tree", "largest_confusions",
        "related_errors", "hybrid_summary", "hybrid_ranks", "calibration",
    }  # fmt: skip
    assert all(_is_picture(path) for path in (out / "figures").glob("*.png"))
    assert {path.name for path in (out / "tables").iterdir()} == {
        "styles.csv", "cohorts.csv", "slices.csv", "confusion.csv", "confusion_per_building.csv", "relatedness.csv", "confusions.csv",
        "hybrids.csv", "calibration.csv",
    }  # fmt: skip

    page = out / "README.md"
    text = page.read_text()
    assert all(link.exists() for link in _links(page)) and len(_links(page)) == len(drawn)
    for heading in ("Question 1", "Question 2", "Question 3", "Parts of the data"):
        assert f"## {heading}" in text
    confusion = pd.read_csv(out / "tables" / "confusion.csv", index_col=0)
    assert confusion.to_numpy().sum() == 36 and confusion.columns.tolist() == CLASSES
    seen = manifest[manifest["split"] == "val"]
    per_building = pd.read_csv(out / "tables" / "confusion_per_building.csv", index_col=0)
    assert per_building.to_numpy().sum() == pytest.approx(
        seen.groupby(["style", "scene_group"]).ngroups, abs=0.01
    )
    assert "Every building counts once" in text and "| Share of errors on them |" in text
    assert "cannot separate the styles from the way their photos were collected" in text
    assert pd.read_csv(out / "tables" / "styles.csv")["name"].tolist()[0] in STYLES["name"].tolist()


def test_a_run_with_one_cohort_and_no_extras_still_gets_its_page(tmp_path, manifest):
    run = make_run(tmp_path / "canon_only", manifest, classes=CLASSES[:3], cohort="canon25")
    out = tmp_path / "out"
    run_report(run, out, manifest, STYLES, RELATIONSHIPS, HYBRIDS)
    text = (out / "README.md").read_text()
    assert "This run has one cohort only" in text and "Question 3" not in text
    assert "val split: " in text and not (out / "figures" / "training_curves.png").exists()
    assert all(link.exists() for link in _links(out / "README.md"))
    assert pd.read_csv(out / "tables" / "relatedness.csv")["reference"].tolist() == [
        "published",
        "region",
        "hybrids",
    ]


def test_the_slice_table_covers_cohorts_label_evidence_and_colour(manifest):
    val = manifest[manifest["split"] == "val"].reset_index(drop=True)
    scores = np.eye(6)[val["style"].map({key: n for n, key in enumerate(CLASSES)})]  # every photo right
    table = slice_table(val, scores, CLASSES).set_index("slice")
    assert table.index.tolist() == [
        "All photos", "Cohort: added20", "Cohort: canon25", "Label evidence: sourced", "Label evidence: wikidata",
        "Label evidence: folder only", "Colour photos", "Black-and-white photos",
    ]  # fmt: skip
    assert (
        table["images"].tolist() == [36, 18, 18, 12, 12, 12, 33, 3]
        and (table[["top1", "low", "high"]] == 1.0).all().all()
    )


def test_the_report_states_what_was_measured_and_what_was_left_out(tmp_path, manifest):
    runs, out = tmp_path / "runs", tmp_path / "results"
    resnet = make_run(runs / "resnet50_two_stage", manifest, 0.9, recipe="resnet50_two_stage")
    make_run(
        runs / "dinov2_vitl_finetune", manifest, 0.6, seed=3, recipe="dinov2_vitl_finetune", family="dinov2"
    )
    make_run(
        runs / "resnet50_two_stage.canon25",
        manifest,
        classes=CLASSES[:3],
        recipe="resnet50_two_stage",
        cohort="canon25",
    )
    make_run(runs / "dry_smoke", manifest, pretrained=False, limit_per_style=2)
    make_run(runs / "old", manifest, data="000000000000")
    make_run(runs / "unscored", manifest, splits=())
    (resnet / "model.pt").write_bytes(b"weights")
    ledger = tmp_path / "test_ledger.csv"
    page = build_report(finished_runs(runs), out, manifest, STYLES, RELATIONSHIPS, HYBRIDS, ledger=ledger)
    text = page.read_text()

    assert page == out / "README.md" and all(link.exists() for link in _links(page))
    assert "[resnet50_two_stage](runs/resnet50_two_stage/README.md)" in text
    assert text.index("[resnet50_two_stage]") < text.index("[dinov2_vitl_finetune]")  # the better model first
    assert "`efficientnetv2_l_gradual` (not trained)" in text
    assert (
        "`old` (made on data version `000000000000`)" in text
        and "`unscored` (not scored on the val split yet)" in text
    )
    assert "dry_smoke" not in text
    assert "The test split has been scored 0 times so far" in text
    assert "`resnet50_two_stage` against each other model on the same photos" in text
    assert (
        "## Trained on one cohort only" in text
        and "| resnet50_two_stage.canon25 | resnet50_two_stage | 18 |" in text
    )

    published = out / "runs" / "resnet50_two_stage"
    assert (published / "predictions" / "val.parquet").exists() and not (published / "model.pt").exists()
    assert sorted(path.name for path in (out / "runs").iterdir()) == [
        "dinov2_vitl_finetune",
        "resnet50_two_stage",
        "resnet50_two_stage.canon25",
    ]
    assert all(_is_picture(path) for path in out.rglob("*.png"))
    for run_page in (out / "runs").glob("*/README.md"):
        assert all(link.exists() for link in _links(run_page))

    models = pd.read_csv(out / "tables" / "models.csv")
    assert (
        models["top1"].dropna().is_monotonic_decreasing and len(models) == 4
    )  # the three runs and the recipe not trained
    assert set(models.loc[models["status"] == "not trained", "run"]) == {"efficientnetv2_l_gradual"}
    assert pd.read_csv(out / "tables" / "model_differences.csv")["b"].tolist() == ["dinov2_vitl_finetune"]

    pd.DataFrame([{"when": "2026-12-06", "run": "linear_probe", "data": "x", "note": ""}]).to_csv(
        ledger, index=False
    )
    text = build_report(
        finished_runs(out / "runs"), out, manifest, STYLES, ledger=ledger
    ).read_text()  # rebuilt from what was published
    assert "The test split has been scored 1 time so far" in text and "[resnet50_two_stage]" in text


def test_a_report_without_any_run_lists_the_models_to_train(tmp_path, manifest):
    page = build_report([], tmp_path / "results", manifest, STYLES, ledger=tmp_path / "ledger.csv")
    text = page.read_text()
    assert (
        "Not measured yet: `resnet50_two_stage` (not trained), `efficientnetv2_l_gradual` (not trained), `dinov2_vitl_finetune` (not trained)."
        in text
    )
    assert _is_picture(tmp_path / "results" / "figures" / "models.png")


def test_publishing_a_run_copies_everything_but_the_weights(tmp_path, manifest):
    run = make_run(tmp_path / "run", manifest, splits=("val", "test"))
    (run / "model.pt").write_bytes(b"weights")
    measure_run(run, manifest, "val")
    target = publish_run(run, tmp_path / "published" / "run")
    assert sorted(path.name for path in target.rglob("*") if path.is_file()) == [
        "hybrids.parquet",
        "metrics_val.json",
        "run.json",
        "test.parquet",
        "val.parquet",
    ]
    assert publish_run(target, target) == target


def test_the_comparison_figure_draws_measured_and_planned_models(tmp_path, manifest):
    for name, accuracy, family in (("a", 0.9, "resnet"), ("b", 0.7, "efficientnet"), ("c", 0.5, "dinov2")):
        measure_run(
            make_run(tmp_path / "runs" / name, manifest, accuracy, family=family), manifest, "val", HYBRIDS
        )
    table = comparison_table(finished_runs(tmp_path / "runs"), "val", planned={"later": "dinov2"})
    assert _is_picture(figures.model_comparison(table, tmp_path / "models.png", "val"))


def test_the_command_line_rebuilds_the_results(tmp_path, manifest, monkeypatch, capsys):
    from asu.cli import main

    monkeypatch.setattr("asu.data.styles.load_styles", lambda: STYLES)
    monkeypatch.setattr("asu.data.styles.load_relationships", lambda: RELATIONSHIPS)
    monkeypatch.setattr("asu.data.hybrids.load_hybrids", lambda: HYBRIDS)
    manifest.to_parquet(tmp_path / "manifest.parquet")
    make_run(tmp_path / "runs" / "resnet50_two_stage", manifest, recipe="resnet50_two_stage")
    arguments = ["--manifest", str(tmp_path / "manifest.parquet"), "--ledger", str(tmp_path / "ledger.csv")]
    main(["report", "--runs", str(tmp_path / "runs"), "--out", str(tmp_path / "results"), *arguments])
    assert f"Wrote {tmp_path / 'results' / 'README.md'}" in capsys.readouterr().out
    assert (tmp_path / "results" / "runs" / "resnet50_two_stage" / "figures" / "hybrid_summary.png").exists()
    make_run(tmp_path / "runs" / "dinov2_vitl_finetune", manifest, 0.5, seed=4, recipe="dinov2_vitl_finetune")
    main(
        [
            "compare",
            "--a",
            str(tmp_path / "runs" / "resnet50_two_stage"),
            "--b",
            str(tmp_path / "runs" / "dinov2_vitl_finetune"),
            "--manifest",
            arguments[1],
        ]
    )
    assert "on the same 36 val photos" in capsys.readouterr().out
