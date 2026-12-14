"""Command line entry point: `asu <command>`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from asu.paths import MANIFEST_PARQUET, RESULTS_DIR, RUNS_DIR, TEST_LEDGER_CSV, default_data_dir


def _recipes(args: argparse.Namespace) -> None:
    from asu.train.recipes import RECIPES

    chosen = list(RECIPES.values())
    if args.names:
        print("\n".join(recipe.name for recipe in chosen))
        return
    for recipe in chosen:
        print(f"{recipe.name}: {recipe.about}")
        print(
            f"    {recipe.model}, {recipe.image_size} px, batch {recipe.batch_size}, {recipe.epochs} epochs"
        )
        for phase in recipe.phases:
            print(f"    {phase.epochs} epochs  {phase.name:<14} head rate {phase.lr:.1e}")


def _train(args: argparse.Namespace) -> None:
    from asu.data.manifest import load_manifest
    from asu.data.styles import load_styles
    from asu.train.loop import train
    from asu.train.recipes import get_recipe, run_name, shortened

    if args.image_size and not args.dry_run:
        raise SystemExit(
            "--image-size only applies to --dry-run; a recipe's picture size is part of the recipe."
        )
    recipe = get_recipe(args.recipe)
    name = run_name(
        recipe.name,
        args.cohort,
        args.seed if args.seed != 13 else None,
        None if args.dry_run else args.limit_per_style,
    )
    out = args.out or RUNS_DIR / (f"dry_{name}" if args.dry_run else name)
    limit = args.limit_per_style
    if (
        args.dry_run
    ):  # the recipe's own network, image size and schedule on a few images; the scores mean nothing
        recipe, limit = shortened(recipe, image_size=args.image_size), limit or 2
    summary = train(
        recipe, load_manifest(args.manifest), load_styles(), args.data_dir, out,
        device=args.device, workers=args.workers, pretrained=not args.dry_run, limit_per_style=limit, seed=args.seed,
        cohort=args.cohort,
    )  # fmt: skip
    print(json.dumps(summary, indent=1))
    if args.dry_run:
        print(
            f"Dry run of {args.recipe} finished: untrained weights, {limit} images per style, one epoch per phase, "
            f"{recipe.image_size} px, batch {recipe.batch_size}."
        )
    else:
        print(f"Wrote {out}. Measure it with `asu evaluate --run {out}`.")


def _allow_test(run: str, data: str, reason: str, ledger_path: Path) -> None:
    """Stop unless this run may be scored on the test split: the first time, or again with a stated reason."""
    from asu.evals.ledger import AlreadyScored, check_use

    try:
        check_use(run, data, reason, ledger_path)
    except AlreadyScored as refusal:
        raise SystemExit(str(refusal)) from None


def _evaluate(args: argparse.Namespace) -> None:
    from asu.data.fingerprint import split_fingerprint
    from asu.data.hybrids import load_hybrids
    from asu.data.manifest import load_manifest
    from asu.evals.evaluate import measure_run, read_run, score_run
    from asu.evals.ledger import record_use

    manifest = load_manifest(args.manifest)
    hybrids = None if args.no_hybrids else load_hybrids()
    run, data = read_run(args.run)["run"], split_fingerprint(manifest)
    if (
        args.saved
    ):  # the saved predictions are measured again; no photo is scored, so the ledger is not touched
        _print_results(measure_run(args.run, manifest, args.split, hybrids))
        print(f"Measured again from saved predictions: {args.run / f'metrics_{args.split}.json'}")
        return
    if (
        args.split == "test"
    ):  # recorded before scoring: a scoring that stops half way has still used the test split
        _allow_test(run, data, args.again, args.ledger)
        record_use(run, data, args.again, args.ledger)
        print(f"Recorded this use of the test split in {args.ledger}")
    score_run(args.run, manifest, args.data_dir, args.split, hybrids, args.device, args.workers)
    _print_results(measure_run(args.run, manifest, args.split, hybrids))
    print(f"Wrote {args.run / f'metrics_{args.split}.json'}")


def _print_results(results: dict) -> None:
    styles = results["styles"]
    low, high = styles.get("intervals", {}).get("top1", (None, None))
    print(
        f"{results['run']} on the {results['split']} split: {styles['images']} photos of {styles['buildings']} buildings, data {results['data']}"
    )
    print(
        f"  top-1 {styles['top1']:.1%}"
        + (f" ({low:.1%} to {high:.1%})" if low is not None else "")
        + f", top-3 {styles['top3']:.1%}, "
        f"recall over styles {styles['mean_recall_over_styles']:.1%}, per building {styles['top1_per_building']:.1%}"
    )
    gap = styles.get("cohort_gap")
    by_cohort = ", ".join(f"{cohort} {value:.1%}" for cohort, value in styles["top1_by_cohort"].items())
    print(
        f"  {by_cohort}"
        + (
            f"; added minus canon {gap['added20_minus_canon25']:+.1%} ({gap['low']:+.1%} to {gap['high']:+.1%})"
            if gap
            else ""
        )
    )
    mixed = results.get("hybrids", {}).get("all", {})
    if mixed.get("buildings"):
        print(
            f"  mixed styles, {mixed['buildings']} buildings: every style found {mixed['all_found']:.1%}, at least one {mixed['any_found']:.1%}"
        )


def _compare(args: argparse.Namespace) -> None:
    from asu.data.manifest import load_manifest
    from asu.evals.compare import paired_difference
    from asu.report.style import p_value, points

    result = paired_difference(args.a, args.b, load_manifest(args.manifest), args.split)
    print(
        f"{result['a']} {result['top1_a']:.1%}, {result['b']} {result['top1_b']:.1%} on the same {result['images']} {args.split} photos: "
        f"difference {points(result['a_minus_b'])} ({points(result['low'])} to {points(result['high'])}). {result['a']} is right more often on "
        f"{result['buildings_a_better']} buildings, {result['b']} on {result['buildings_b_better']}; exact sign test over buildings {p_value(result['p_value'])}."
    )


def _report(args: argparse.Namespace) -> None:
    from asu.data.hybrids import load_hybrids
    from asu.data.manifest import load_manifest
    from asu.data.styles import load_relationships, load_styles
    from asu.evals.compare import finished_runs
    from asu.report.build import build_report

    page = build_report(
        finished_runs(args.runs), args.out, load_manifest(args.manifest), load_styles(), load_relationships(), load_hybrids(),
        split=args.split, ledger=args.ledger,
    )  # fmt: skip
    print(f"Wrote {page}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="asu", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    recipes = commands.add_parser("recipes", help="List the training recipes")
    recipes.add_argument("--names", action="store_true", help="Print the names only, one per line")
    recipes.set_defaults(handler=_recipes)

    train = commands.add_parser(
        "train", help="Train a recipe on the train split and pick the best epoch on val"
    )
    train.add_argument("--recipe", required=True)
    train.add_argument(
        "--cohort", choices=["canon25", "added20"], help="Train on the styles of one cohort only"
    )
    train.add_argument(
        "--out", type=Path, help="Run folder (default outputs/runs/<recipe>[.<cohort>][.seed<n>])"
    )
    train.add_argument("--manifest", type=Path, default=MANIFEST_PARQUET)
    train.add_argument("--data-dir", type=Path, default=default_data_dir())
    train.add_argument("--device", help="cuda, mps or cpu (default: the best available)")
    train.add_argument("--workers", type=int, default=8)
    train.add_argument(
        "--limit-per-style", type=int, help="Use at most this many images per style, for a quick trial"
    )
    train.add_argument("--seed", type=int, default=13)
    train.add_argument(
        "--dry-run", action="store_true",
        help="Check that the recipe runs: untrained weights (nothing is downloaded), 2 images per style, one epoch per phase",
    )  # fmt: skip
    train.add_argument(
        "--image-size", type=int, help="With --dry-run: smaller pictures, for a machine with little memory"
    )
    train.set_defaults(handler=_train)

    evaluate = commands.add_parser(
        "evaluate", help="Score a trained run on val or test and on the hybrid buildings, and measure it"
    )
    evaluate.add_argument("--run", type=Path, required=True)
    evaluate.add_argument(
        "--split", choices=["val", "test"], default="val", help="Use test once, for the reported result"
    )
    evaluate.add_argument(
        "--again",
        default="",
        metavar="REASON",
        help="Score the test split a second time; the reason goes into the ledger",
    )
    evaluate.add_argument(
        "--ledger", type=Path, default=TEST_LEDGER_CSV, help="Where uses of the test split are recorded"
    )
    evaluate.add_argument("--manifest", type=Path, default=MANIFEST_PARQUET)
    evaluate.add_argument("--data-dir", type=Path, default=default_data_dir())
    evaluate.add_argument("--no-hybrids", action="store_true")
    evaluate.add_argument(
        "--saved", action="store_true",
        help="Measure again from the run's saved predictions, with no network (after a change to the mixed-style labels or to a metric)",
    )  # fmt: skip
    evaluate.add_argument("--device")
    evaluate.add_argument("--workers", type=int, default=8)
    evaluate.set_defaults(handler=_evaluate)

    compare = commands.add_parser("compare", help="Is one run more accurate than another on the same photos?")
    compare.add_argument("--a", type=Path, required=True)
    compare.add_argument("--b", type=Path, required=True)
    compare.add_argument("--split", choices=["val", "test"], default="val")
    compare.add_argument("--manifest", type=Path, default=MANIFEST_PARQUET)
    compare.set_defaults(handler=_compare)

    report = commands.add_parser(
        "report", help="Rebuild results/ (tables, figures, pages) from the saved predictions of every run"
    )
    report.add_argument(
        "--runs", type=Path, default=RESULTS_DIR / "runs", help="Folder that holds the run folders"
    )
    report.add_argument("--out", type=Path, default=RESULTS_DIR)
    report.add_argument(
        "--split", choices=["val", "test"], default="val", help="The split the numbers are read from"
    )
    report.add_argument("--manifest", type=Path, default=MANIFEST_PARQUET)
    report.add_argument("--ledger", type=Path, default=TEST_LEDGER_CSV)
    report.set_defaults(handler=_report)

    args = parser.parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()
