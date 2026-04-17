from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from phase1_phase2 import (
    PipelineError,
    clean_and_filter,
    create_output_dir,
    load_required_tables,
    merge_tables,
    setup_logging,
)


def validate_phase3_columns(df: pd.DataFrame) -> None:
    required = {
        "year",
        "driverId",
        "constructorId",
        "constructor_name",
        "forename",
        "surname",
        "dob",
        "points",
        "grid",
        "positionOrder",
    }
    missing = required - set(df.columns)
    if missing:
        raise PipelineError(f"Missing required columns for Phase 3: {sorted(missing)}")


def prepare_modeling_base(df: pd.DataFrame) -> pd.DataFrame:
    prepared = df.copy()
    validate_phase3_columns(prepared)

    numeric_cols = ["year", "points", "grid", "positionOrder", "driverId", "constructorId"]
    for col in numeric_cols:
        prepared[col] = pd.to_numeric(prepared[col], errors="coerce")

    prepared["points"] = prepared["points"].fillna(0.0)
    prepared["dob"] = pd.to_datetime(prepared["dob"], errors="coerce")

    prepared = prepared.dropna(subset=["year", "driverId"])
    prepared["year"] = prepared["year"].astype(int)
    prepared["driverId"] = prepared["driverId"].astype(int)

    if prepared.empty:
        raise PipelineError("No records remain after preparing modeling base data.")

    logging.info("Prepared modeling base with shape: %s", prepared.shape)
    return prepared


def derive_primary_constructor(df: pd.DataFrame) -> pd.DataFrame:
    constructor_perf = (
        df.groupby(["year", "driverId", "constructorId", "constructor_name"], as_index=False)
        .agg(
            constructor_points=("points", "sum"),
            constructor_wins=("positionOrder", lambda s: int((s == 1).sum())),
            constructor_podiums=("positionOrder", lambda s: int((s <= 3).sum())),
        )
        .sort_values(
            by=["year", "driverId", "constructor_points", "constructor_wins", "constructor_podiums", "constructorId"],
            ascending=[True, True, False, False, False, True],
        )
    )

    primary_constructor = constructor_perf.drop_duplicates(subset=["year", "driverId"], keep="first")
    return primary_constructor[["year", "driverId", "constructorId", "constructor_name"]]


def build_season_features(df: pd.DataFrame) -> pd.DataFrame:
    season = (
        df.groupby(["year", "driverId"], as_index=False)
        .agg(
            total_points=("points", "sum"),
            wins=("positionOrder", lambda s: int((s == 1).sum())),
            podiums=("positionOrder", lambda s: int((s <= 3).sum())),
            avg_grid=("grid", "mean"),
            forename=("forename", "first"),
            surname=("surname", "first"),
            dob=("dob", "first"),
        )
    )

    constructors = derive_primary_constructor(df)
    season = season.merge(constructors, on=["year", "driverId"], how="left", validate="1:1")

    season["driver_name"] = (
        season["forename"].fillna("").str.strip() + " " + season["surname"].fillna("").str.strip()
    ).str.strip()
    season["birth_year"] = season["dob"].dt.year
    season["age"] = season["year"] - season["birth_year"]

    season = season.sort_values(["driverId", "year"]).reset_index(drop=True)
    season["experience"] = season.groupby("driverId").cumcount() + 1

    season["is_champion"] = (
        season["total_points"]
        .eq(season.groupby("year")["total_points"].transform("max"))
        .astype(int)
    )

    season["avg_grid"] = season["avg_grid"].round(3)
    season["total_points"] = season["total_points"].round(3)

    season_features = season[
        [
            "year",
            "driverId",
            "driver_name",
            "constructorId",
            "constructor_name",
            "total_points",
            "wins",
            "podiums",
            "avg_grid",
            "age",
            "experience",
            "is_champion",
        ]
    ].sort_values(["year", "total_points", "wins"], ascending=[True, False, False])

    if season_features.empty:
        raise PipelineError("Season feature engineering produced an empty dataset.")

    logging.info("Generated season_features with shape: %s", season_features.shape)
    return season_features


def save_season_features(df: pd.DataFrame, output_file: Path) -> None:
    create_output_dir(output_file.parent)

    try:
        df.to_csv(output_file, index=False)
    except Exception as exc:
        raise PipelineError(f"Failed to write output file {output_file}: {exc}") from exc

    logging.info("Saved season_features dataset: %s", output_file)


def run_pipeline(data_dir: Path, output_file: Path, min_year: int = 1990) -> None:
    tables = load_required_tables(data_dir)
    merged = merge_tables(tables)
    filtered = clean_and_filter(merged, min_year=min_year)
    prepared = prepare_modeling_base(filtered)
    season_features = build_season_features(prepared)
    save_season_features(season_features, output_file)

    logging.info("Phase 3 feature engineering completed successfully.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 3 (Advanced Feature Engineering) for F1 championship modeling."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("."),
        help="Directory containing source CSV files.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=Path("outputs") / "season_features.csv",
        help="CSV path for the engineered season-level dataset.",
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
        run_pipeline(data_dir=args.data_dir, output_file=args.output_file, min_year=args.min_year)
        return 0
    except PipelineError as exc:
        logging.error("Pipeline failed: %s", exc)
        return 1
    except Exception as exc:
        logging.exception("Unexpected fatal error: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
