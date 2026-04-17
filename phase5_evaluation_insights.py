from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from phase1_phase2 import PipelineError, create_output_dir, setup_logging
from phase4_modeling import (
    FEATURES,
    TARGET,
    load_season_features,
    split_train_test,
    train_random_forest_with_grid_search,
)


def ensure_columns(df: pd.DataFrame, required: set[str], source_name: str) -> None:
    missing = required - set(df.columns)
    if missing:
        raise PipelineError(
            f"Dataset '{source_name}' is missing required columns: {sorted(missing)}"
        )


def load_predictions(file_path: Path) -> pd.DataFrame:
    if not file_path.exists():
        raise PipelineError(f"Predictions file not found: {file_path}")

    try:
        df = pd.read_csv(file_path)
    except pd.errors.EmptyDataError as exc:
        raise PipelineError(f"Predictions file is empty: {file_path}") from exc
    except pd.errors.ParserError as exc:
        raise PipelineError(f"CSV parse error in predictions file: {file_path}") from exc
    except Exception as exc:
        raise PipelineError(f"Failed to read predictions file {file_path}: {exc}") from exc

    ensure_columns(
        df,
        {"driver_name", "ensemble_probability"},
        source_name=str(file_path),
    )

    df["ensemble_probability"] = pd.to_numeric(df["ensemble_probability"], errors="coerce")
    df = df.dropna(subset=["driver_name", "ensemble_probability"])

    if df.empty:
        raise PipelineError("No valid rows found in predictions data after cleaning.")

    logging.info("Loaded predictions table with shape: %s", df.shape)
    return df


def configure_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="talk")


def add_bar_labels(ax: plt.Axes, fmt: str = "{:.2f}%") -> None:
    for patch in ax.patches:
        value = patch.get_height()
        x = patch.get_x() + patch.get_width() / 2
        y = patch.get_y() + value
        ax.text(
            x,
            y + 0.5,
            fmt.format(value),
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="semibold",
        )


def add_horizontal_bar_labels(ax: plt.Axes, fmt: str = "{:.2f}%") -> None:
    for patch in ax.patches:
        value = patch.get_width()
        x = patch.get_x() + value
        y = patch.get_y() + patch.get_height() / 2
        ax.text(
            x + 0.35,
            y,
            fmt.format(value),
            ha="left",
            va="center",
            fontsize=10,
            fontweight="semibold",
        )


def plot_top5_predictions(predictions_df: pd.DataFrame, output_file: Path) -> None:
    top5 = (
        predictions_df.sort_values("ensemble_probability", ascending=False)
        .head(5)
        .copy()
    )
    top5["ensemble_pct"] = top5["ensemble_probability"] * 100

    if top5.empty:
        raise PipelineError("Unable to build Top 5 predictions plot from empty dataset.")

    configure_plot_style()
    fig, ax = plt.subplots(figsize=(12, 7))

    sns.barplot(
        data=top5,
        x="driver_name",
        y="ensemble_pct",
        hue="driver_name",
        dodge=False,
        legend=False,
        palette="crest",
        ax=ax,
    )

    ax.set_title("Top 5 Predicted 2023 Championship Probabilities", fontweight="bold", pad=14)
    ax.set_xlabel("Driver", fontweight="bold")
    ax.set_ylabel("Ensemble Win Probability (%)", fontweight="bold")
    ax.tick_params(axis="x", rotation=15)

    add_bar_labels(ax)
    sns.despine(ax=ax, top=True, right=True)

    fig.tight_layout()
    fig.savefig(output_file, dpi=300)
    plt.close(fig)
    logging.info("Saved Top 5 prediction chart: %s", output_file)


def extract_rf_feature_importances(
    season_features_file: Path,
    train_start_year: int,
    train_end_year: int,
    test_year: int,
) -> pd.DataFrame:
    season_df = load_season_features(season_features_file)
    train_df, _ = split_train_test(
        season_df,
        train_start_year=train_start_year,
        train_end_year=train_end_year,
        test_year=test_year,
    )

    X_train = train_df[FEATURES].copy()
    y_train = train_df[TARGET].copy()

    rf_search = train_random_forest_with_grid_search(X_train, y_train)
    best_pipeline = rf_search.best_estimator_

    if "model" not in best_pipeline.named_steps:
        raise PipelineError("Best estimator pipeline does not contain a 'model' step.")

    model = best_pipeline.named_steps["model"]
    if not hasattr(model, "feature_importances_"):
        raise PipelineError("Best RandomForest model does not expose feature_importances_.")

    importances = model.feature_importances_
    if len(importances) != len(FEATURES):
        raise PipelineError(
            f"Feature importance length mismatch: expected {len(FEATURES)}, got {len(importances)}"
        )

    importance_df = pd.DataFrame(
        {
            "feature": FEATURES,
            "importance_pct": importances * 100,
        }
    ).sort_values("importance_pct", ascending=False)

    logging.info("Extracted RandomForest feature importances from best-tuned model.")
    return importance_df


def plot_feature_importances(importance_df: pd.DataFrame, output_file: Path) -> None:
    if importance_df.empty:
        raise PipelineError("Feature importance DataFrame is empty.")

    configure_plot_style()
    fig, ax = plt.subplots(figsize=(11, 7))

    sns.barplot(
        data=importance_df,
        x="importance_pct",
        y="feature",
        hue="feature",
        dodge=False,
        legend=False,
        palette="mako",
        ax=ax,
    )

    ax.set_title("Random Forest Feature Importances", fontweight="bold", pad=14)
    ax.set_xlabel("Relative Importance (%)", fontweight="bold")
    ax.set_ylabel("Feature", fontweight="bold")

    add_horizontal_bar_labels(ax)
    sns.despine(ax=ax, top=True, right=True)

    fig.tight_layout()
    fig.savefig(output_file, dpi=300)
    plt.close(fig)
    logging.info("Saved feature importance chart: %s", output_file)


def run_pipeline(
    predictions_file: Path,
    season_features_file: Path,
    output_dir: Path,
    train_start_year: int = 1990,
    train_end_year: int = 2022,
    test_year: int = 2023,
) -> None:
    create_output_dir(output_dir)

    predictions_df = load_predictions(predictions_file)
    plot_top5_predictions(predictions_df, output_dir / "top5_predictions_2023.png")

    importance_df = extract_rf_feature_importances(
        season_features_file=season_features_file,
        train_start_year=train_start_year,
        train_end_year=train_end_year,
        test_year=test_year,
    )
    plot_feature_importances(importance_df, output_dir / "rf_feature_importances.png")

    logging.info("Phase 5 evaluation and insight visualizations completed successfully.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 5: Evaluation and Insights visualizations."
    )
    parser.add_argument(
        "--predictions-file",
        type=Path,
        default=Path("outputs") / "predictions_2023.csv",
        help="Path to 2023 predictions CSV generated in Phase 4.",
    )
    parser.add_argument(
        "--season-features-file",
        type=Path,
        default=Path("outputs") / "season_features.csv",
        help="Path to season_features CSV generated in Phase 3.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory to save Phase 5 chart outputs.",
    )
    parser.add_argument(
        "--train-start-year",
        type=int,
        default=1990,
        help="First year included in training set for feature importance extraction.",
    )
    parser.add_argument(
        "--train-end-year",
        type=int,
        default=2022,
        help="Last year included in training set for feature importance extraction.",
    )
    parser.add_argument(
        "--test-year",
        type=int,
        default=2023,
        help="Holdout test year used in the Phase 4 split.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging verbosity.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    setup_logging(args.log_level)

    try:
        run_pipeline(
            predictions_file=args.predictions_file,
            season_features_file=args.season_features_file,
            output_dir=args.output_dir,
            train_start_year=args.train_start_year,
            train_end_year=args.train_end_year,
            test_year=args.test_year,
        )
        return 0
    except PipelineError as exc:
        logging.error("Pipeline failed: %s", exc)
        return 1
    except Exception as exc:
        logging.exception("Unexpected fatal error: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
