from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from phase1_phase2 import PipelineError, create_output_dir, setup_logging

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover - depends on runtime environment
    XGBClassifier = None


FEATURES = ["wins", "podiums", "avg_grid", "age", "experience"]
TARGET = "is_champion"
RANDOM_STATE = 42


def ensure_columns(df: pd.DataFrame, required: set[str], source_name: str) -> None:
    missing = required - set(df.columns)
    if missing:
        raise PipelineError(
            f"Dataset '{source_name}' is missing required columns: {sorted(missing)}"
        )


def load_season_features(file_path: Path) -> pd.DataFrame:
    if not file_path.exists():
        raise PipelineError(f"Input file not found: {file_path}")

    try:
        df = pd.read_csv(file_path)
    except pd.errors.EmptyDataError as exc:
        raise PipelineError(f"Input file is empty: {file_path}") from exc
    except pd.errors.ParserError as exc:
        raise PipelineError(f"CSV parse error in file: {file_path}") from exc
    except Exception as exc:
        raise PipelineError(f"Failed to read input file {file_path}: {exc}") from exc

    ensure_columns(
        df,
        {"year", "driverId", "driver_name", TARGET, *FEATURES},
        source_name=str(file_path),
    )

    for col in ["year", "driverId", TARGET, *FEATURES]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["year", "driverId", TARGET])
    df["year"] = df["year"].astype(int)
    df["driverId"] = df["driverId"].astype(int)
    df[TARGET] = df[TARGET].astype(int)

    if df.empty:
        raise PipelineError("No valid rows found in season_features dataset after cleaning.")

    logging.info("Loaded season_features with shape: %s", df.shape)
    return df


def split_train_test(
    df: pd.DataFrame,
    train_start_year: int = 1990,
    train_end_year: int = 2022,
    test_year: int = 2023,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_df = df[df["year"].between(train_start_year, train_end_year, inclusive="both")].copy()
    test_df = df[df["year"] == test_year].copy()

    if train_df.empty:
        raise PipelineError(
            f"Training set is empty for years {train_start_year}-{train_end_year}."
        )
    if test_df.empty:
        raise PipelineError(f"Testing set is empty for year {test_year}.")

    logging.info("Training set shape: %s | Testing set shape: %s", train_df.shape, test_df.shape)
    return train_df, test_df


def build_model_pipeline(model: object) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )


def compute_scale_pos_weight(y: pd.Series) -> float:
    positive_count = int((y == 1).sum())
    negative_count = int((y == 0).sum())

    if positive_count == 0:
        raise PipelineError("Training target contains no positive class samples.")

    scale_pos_weight = negative_count / positive_count
    logging.info(
        "Class distribution in training: negatives=%s, positives=%s, scale_pos_weight=%.3f",
        negative_count,
        positive_count,
        scale_pos_weight,
    )
    return scale_pos_weight


def train_logistic_regression(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    model = LogisticRegression(
        class_weight="balanced",
        max_iter=5000,
        solver="lbfgs",
        random_state=RANDOM_STATE,
    )
    pipeline = build_model_pipeline(model)
    pipeline.fit(X_train, y_train)
    logging.info("Trained LogisticRegression model.")
    return pipeline


def train_xgboost_classifier(
    X_train: pd.DataFrame, y_train: pd.Series, scale_pos_weight: float
) -> Pipeline:
    if XGBClassifier is None:
        raise PipelineError(
            "xgboost is not installed. Install it with: pip install xgboost"
        )

    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=400,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist",
    )
    pipeline = build_model_pipeline(model)
    pipeline.fit(X_train, y_train)
    logging.info("Trained XGBClassifier model.")
    return pipeline


def train_random_forest_with_grid_search(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_splits: int = 5,
) -> GridSearchCV:
    base_model = RandomForestClassifier(
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    pipeline = build_model_pipeline(base_model)

    param_grid = {
        "model__n_estimators": [300, 500],
        "model__max_depth": [None, 8, 12],
        "model__min_samples_split": [2, 8],
        "model__min_samples_leaf": [1, 3],
        "model__max_features": ["sqrt", 0.8],
    }

    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="roc_auc",
        n_jobs=-1,
        cv=cv,
        refit=True,
        verbose=0,
    )
    search.fit(X_train, y_train)

    logging.info("RandomForest best ROC-AUC: %.4f", search.best_score_)
    logging.info("RandomForest best params: %s", search.best_params_)
    return search


def build_prediction_table(
    test_df: pd.DataFrame,
    probs: Dict[str, np.ndarray],
) -> pd.DataFrame:
    expected_len = len(test_df)
    for model_name, values in probs.items():
        if len(values) != expected_len:
            raise PipelineError(
                f"Probability length mismatch for {model_name}: expected {expected_len}, got {len(values)}"
            )

    prediction_table = pd.DataFrame(
        {
            "year": test_df["year"].values,
            "driverId": test_df["driverId"].values,
            "driver_name": test_df["driver_name"].values,
            "logistic_probability": probs["logistic"],
            "xgboost_probability": probs["xgboost"],
            "random_forest_probability": probs["random_forest"],
        }
    )

    prediction_table["ensemble_probability"] = prediction_table[
        ["logistic_probability", "xgboost_probability", "random_forest_probability"]
    ].mean(axis=1)

    prediction_table = prediction_table.sort_values(
        "ensemble_probability", ascending=False
    ).reset_index(drop=True)

    return prediction_table


def save_predictions(df: pd.DataFrame, output_file: Path) -> None:
    create_output_dir(output_file.parent)

    try:
        df.to_csv(output_file, index=False)
    except Exception as exc:
        raise PipelineError(f"Failed to write predictions file {output_file}: {exc}") from exc

    logging.info("Saved 2023 predictions: %s", output_file)


def run_pipeline(
    input_file: Path,
    output_file: Path,
    train_start_year: int = 1990,
    train_end_year: int = 2022,
    test_year: int = 2023,
) -> pd.DataFrame:
    df = load_season_features(input_file)
    train_df, test_df = split_train_test(
        df,
        train_start_year=train_start_year,
        train_end_year=train_end_year,
        test_year=test_year,
    )

    X_train = train_df[FEATURES].copy()
    y_train = train_df[TARGET].copy()
    X_test = test_df[FEATURES].copy()

    scale_pos_weight = compute_scale_pos_weight(y_train)

    logistic_model = train_logistic_regression(X_train, y_train)
    xgboost_model = train_xgboost_classifier(X_train, y_train, scale_pos_weight)
    random_forest_search = train_random_forest_with_grid_search(X_train, y_train)

    probs = {
        "logistic": logistic_model.predict_proba(X_test)[:, 1],
        "xgboost": xgboost_model.predict_proba(X_test)[:, 1],
        "random_forest": random_forest_search.best_estimator_.predict_proba(X_test)[:, 1],
    }

    prediction_table = build_prediction_table(test_df, probs)
    save_predictions(prediction_table, output_file)

    logging.info("Phase 4 modeling completed successfully.")
    return prediction_table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 4 modeling and generate 2023 championship probabilities."
    )
    parser.add_argument(
        "--input-file",
        type=Path,
        default=Path("outputs") / "season_features.csv",
        help="Path to season_features.csv generated in Phase 3.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=Path("outputs") / "predictions_2023.csv",
        help="CSV path for 2023 model probability predictions.",
    )
    parser.add_argument(
        "--train-start-year",
        type=int,
        default=1990,
        help="First year included in training set.",
    )
    parser.add_argument(
        "--train-end-year",
        type=int,
        default=2022,
        help="Last year included in training set.",
    )
    parser.add_argument(
        "--test-year",
        type=int,
        default=2023,
        help="Year used as holdout test set.",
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
        prediction_table = run_pipeline(
            input_file=args.input_file,
            output_file=args.output_file,
            train_start_year=args.train_start_year,
            train_end_year=args.train_end_year,
            test_year=args.test_year,
        )
        print(prediction_table.to_string(index=False))
        return 0
    except PipelineError as exc:
        logging.error("Pipeline failed: %s", exc)
        return 1
    except Exception as exc:
        logging.exception("Unexpected fatal error: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
