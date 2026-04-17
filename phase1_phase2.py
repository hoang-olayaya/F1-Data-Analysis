from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


REQUIRED_FILES = {
    "results": "results.csv",
    "races": "races.csv",
    "drivers": "drivers.csv",
    "constructors": "constructors.csv",
}


class PipelineError(RuntimeError):
    """Raised when a recoverable pipeline step fails."""


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def ensure_columns(df: pd.DataFrame, required: set[str], table_name: str) -> None:
    missing = required - set(df.columns)
    if missing:
        raise PipelineError(
            f"Table '{table_name}' is missing required columns: {sorted(missing)}"
        )


def load_csv(file_path: Path, table_name: str) -> pd.DataFrame:
    if not file_path.exists():
        raise PipelineError(f"Required file not found: {file_path}")

    try:
        df = pd.read_csv(file_path)
        logging.info("Loaded %s with shape %s", table_name, df.shape)
        return df
    except pd.errors.EmptyDataError as exc:
        raise PipelineError(f"File is empty: {file_path}") from exc
    except pd.errors.ParserError as exc:
        raise PipelineError(f"CSV parse error in file: {file_path}") from exc
    except Exception as exc:
        raise PipelineError(f"Unexpected error while reading {file_path}: {exc}") from exc


def load_required_tables(data_dir: Path) -> Dict[str, pd.DataFrame]:
    tables: Dict[str, pd.DataFrame] = {}
    for table_name, file_name in REQUIRED_FILES.items():
        tables[table_name] = load_csv(data_dir / file_name, table_name)
    return tables


def merge_tables(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    results = tables["results"].copy()
    races = tables["races"].copy()
    drivers = tables["drivers"].copy()
    constructors = tables["constructors"].copy()

    ensure_columns(results, {"raceId", "driverId", "constructorId", "grid", "positionOrder"}, "results")
    ensure_columns(races, {"raceId", "year", "name"}, "races")
    ensure_columns(drivers, {"driverId", "forename", "surname", "dob"}, "drivers")
    ensure_columns(constructors, {"constructorId", "name"}, "constructors")

    races_subset = races[["raceId", "year", "name"]].rename(columns={"name": "race_name"})
    drivers_subset = drivers[["driverId", "forename", "surname", "dob"]]
    constructors_subset = constructors[["constructorId", "name"]].rename(
        columns={"name": "constructor_name"}
    )

    merged = (
        results.merge(races_subset, on="raceId", how="inner", validate="m:1")
        .merge(drivers_subset, on="driverId", how="left", validate="m:1")
        .merge(constructors_subset, on="constructorId", how="left", validate="m:1")
    )

    logging.info("Merged dataset shape: %s", merged.shape)
    return merged


def clean_and_filter(merged: pd.DataFrame, min_year: int = 1990) -> pd.DataFrame:
    cleaned = merged.replace(r"\\N", np.nan, regex=True).copy()

    for col in ["year", "grid", "positionOrder"]:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    filtered = cleaned[cleaned["year"].ge(min_year)].copy()
    filtered = filtered.dropna(subset=["year"])

    logging.info(
        "After cleaning and filtering (year >= %s), shape: %s",
        min_year,
        filtered.shape,
    )
    return filtered


def create_output_dir(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.info("Output directory ready: %s", output_dir)


def plot_grid_vs_finishing_position(df: pd.DataFrame, output_file: Path) -> None:
    plot_df = df[["grid", "positionOrder"]].dropna().copy()

    if plot_df.empty:
        raise PipelineError("No data available for grid vs finishing position plot.")

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))

    sns.regplot(
        data=plot_df,
        x="grid",
        y="positionOrder",
        scatter_kws={"alpha": 0.35, "s": 22},
        line_kws={"color": "#d62728", "linewidth": 2},
        ax=ax,
    )

    ax.set_title("Grid Position vs Finishing Position (1990+)")
    ax.set_xlabel("Starting Grid Position")
    ax.set_ylabel("Finishing Position")
    ax.invert_xaxis()
    ax.invert_yaxis()

    fig.tight_layout()
    fig.savefig(output_file, dpi=300)
    plt.close(fig)
    logging.info("Saved scatter plot: %s", output_file)


def plot_top5_constructors_by_podiums(df: pd.DataFrame, output_file: Path) -> None:
    podium_df = df[df["positionOrder"].le(3)].copy()

    if podium_df.empty:
        raise PipelineError("No podium records available for constructor podium chart.")

    top5 = (
        podium_df.groupby("constructor_name", as_index=False)
        .size()
        .rename(columns={"size": "podiums"})
        .sort_values("podiums", ascending=False)
        .head(5)
        .sort_values("podiums", ascending=True)
    )

    if top5.empty:
        raise PipelineError("Unable to compute Top 5 constructors by podiums.")

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))

    sns.barplot(data=top5, x="podiums", y="constructor_name", palette="Blues_r", ax=ax)

    ax.set_title("Top 5 Constructors by Podium Finishes (1990+)")
    ax.set_xlabel("Number of Podium Finishes (Top 3)")
    ax.set_ylabel("Constructor")

    fig.tight_layout()
    fig.savefig(output_file, dpi=300)
    plt.close(fig)
    logging.info("Saved podium bar chart: %s", output_file)


def run_pipeline(data_dir: Path, output_dir: Path, min_year: int = 1990) -> None:
    tables = load_required_tables(data_dir)
    merged = merge_tables(tables)
    filtered = clean_and_filter(merged, min_year=min_year)

    create_output_dir(output_dir)
    plot_grid_vs_finishing_position(filtered, output_dir / "grid_vs_finishing_position.png")
    plot_top5_constructors_by_podiums(filtered, output_dir / "top5_constructors_podiums.png")

    logging.info("Phase 1 and Phase 2 completed successfully.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 1 and Phase 2 of the F1 analytics pipeline."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("."),
        help="Directory containing source CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory where EDA plots will be saved.",
    )
    parser.add_argument(
        "--min-year",
        type=int,
        default=1990,
        help="Minimum season year to include.",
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
        run_pipeline(data_dir=args.data_dir, output_dir=args.output_dir, min_year=args.min_year)
        return 0
    except PipelineError as exc:
        logging.error("Pipeline failed: %s", exc)
        return 1
    except Exception as exc:
        logging.exception("Unexpected fatal error: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
