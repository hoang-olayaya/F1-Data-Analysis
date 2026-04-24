from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
except ImportError as exc:  # pragma: no cover - depends on environment
    XGBClassifier = None
    XGBOOST_IMPORT_ERROR = exc
else:
    XGBOOST_IMPORT_ERROR = None


FEATURES = ["wins", "podiums", "avg_grid", "age", "experience"]
TARGET = "is_champion"
RANDOM_STATE = 42


class ScenarioAnalysisError(RuntimeError):
    """Raised when the scenario analysis pipeline encounters a recoverable error."""


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def ensure_columns(df: pd.DataFrame, required: set[str], dataset_name: str) -> None:
    missing = required - set(df.columns)
    if missing:
        raise ScenarioAnalysisError(
            f"Dataset '{dataset_name}' is missing required columns: {sorted(missing)}"
        )


def load_training_data(
    input_file: Path,
    train_max_year: int,
) -> Tuple[pd.DataFrame, pd.Series]:
    if not input_file.exists():
        raise ScenarioAnalysisError(f"Input file not found: {input_file}")

    try:
        df = pd.read_csv(input_file)
    except pd.errors.EmptyDataError as exc:
        raise ScenarioAnalysisError(f"Input file is empty: {input_file}") from exc
    except pd.errors.ParserError as exc:
        raise ScenarioAnalysisError(f"CSV parse error in file: {input_file}") from exc
    except Exception as exc:
        raise ScenarioAnalysisError(f"Failed to read input file {input_file}: {exc}") from exc

    ensure_columns(df, {"year", TARGET, *FEATURES}, str(input_file))

    numeric_columns = ["year", TARGET, *FEATURES]
    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    train_df = df[df["year"].le(train_max_year)].copy()
    train_df = train_df.dropna(subset=[TARGET, *FEATURES])

    if train_df.empty:
        raise ScenarioAnalysisError(
            f"Training dataset is empty after filtering year <= {train_max_year}."
        )

    # Force integer labels to ensure classifiers treat this as binary classification.
    y_train = train_df[TARGET].astype(int)
    X_train = train_df[FEATURES].copy()

    logging.info("Loaded training data with shape: %s", train_df.shape)
    return X_train, y_train


def build_models(scale_pos_weight: float) -> Dict[str, object]:
    if XGBClassifier is None:
        raise ScenarioAnalysisError(
            "xgboost is not installed. Install it with: pip install xgboost"
        ) from XGBOOST_IMPORT_ERROR

    models: Dict[str, object] = {
        "logistic": LogisticRegression(
            class_weight="balanced",
            max_iter=5000,
            solver="lbfgs",
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=500,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "xgboost": XGBClassifier(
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
        ),
    }
    return models


def fit_scaler_and_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    scale_pos_weight: float,
) -> Tuple[StandardScaler, Dict[str, object]]:
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    models = build_models(scale_pos_weight=scale_pos_weight)
    for model_name, model in models.items():
        model.fit(X_train_scaled, y_train)
        logging.info("Trained %s model.", model_name)

    return scaler, models


def build_synthetic_scenarios() -> pd.DataFrame:
    # Scenario matrix for 2026 what-if simulation.
    rows = [
        {
            "scenario": "Scenario A (Dominance)",
            "year": 2026,
            "driver_name": "Max Verstappen",
            "wins": 17,
            "podiums": 20,
            "avg_grid": 1.5,
            "age": 28,
            "experience": 12,
        },
        {
            "scenario": "Scenario A (Dominance)",
            "year": 2026,
            "driver_name": "Lando Norris",
            "wins": 3,
            "podiums": 10,
            "avg_grid": 3.5,
            "age": 26,
            "experience": 8,
        },
        {
            "scenario": "Scenario A (Dominance)",
            "year": 2026,
            "driver_name": "Charles Leclerc",
            "wins": 2,
            "podiums": 8,
            "avg_grid": 4.0,
            "age": 28,
            "experience": 9,
        },
        {
            "scenario": "Scenario B (Parity)",
            "year": 2026,
            "driver_name": "Max Verstappen",
            "wins": 9,
            "podiums": 16,
            "avg_grid": 2.2,
            "age": 28,
            "experience": 12,
        },
        {
            "scenario": "Scenario B (Parity)",
            "year": 2026,
            "driver_name": "Lando Norris",
            "wins": 9,
            "podiums": 15,
            "avg_grid": 2.3,
            "age": 26,
            "experience": 8,
        },
        {
            "scenario": "Scenario B (Parity)",
            "year": 2026,
            "driver_name": "Charles Leclerc",
            "wins": 4,
            "podiums": 12,
            "avg_grid": 3.0,
            "age": 28,
            "experience": 9,
        },
        {
            "scenario": "Scenario C (Chaos)",
            "year": 2026,
            "driver_name": "Max Verstappen",
            "wins": 6,
            "podiums": 12,
            "avg_grid": 3.0,
            "age": 28,
            "experience": 12,
        },
        {
            "scenario": "Scenario C (Chaos)",
            "year": 2026,
            "driver_name": "Charles Leclerc",
            "wins": 6,
            "podiums": 11,
            "avg_grid": 2.8,
            "age": 28,
            "experience": 9,
        },
        {
            "scenario": "Scenario C (Chaos)",
            "year": 2026,
            "driver_name": "Lando Norris",
            "wins": 5,
            "podiums": 12,
            "avg_grid": 3.2,
            "age": 26,
            "experience": 8,
        },
        {
            "scenario": "Scenario C (Chaos)",
            "year": 2026,
            "driver_name": "George Russell",
            "wins": 5,
            "podiums": 10,
            "avg_grid": 3.5,
            "age": 28,
            "experience": 8,
        },
    ]

    scenario_df = pd.DataFrame(rows)
    ensure_columns(scenario_df, {"scenario", "year", "driver_name", *FEATURES}, "synthetic_scenarios")
    return scenario_df


def predict_scenario_probabilities(
    scenario_df: pd.DataFrame,
    scaler: StandardScaler,
    models: Dict[str, object],
) -> pd.DataFrame:
    X_scenario_scaled = scaler.transform(scenario_df[FEATURES])

    output_df = scenario_df.copy()
    output_df["logistic_probability"] = models["logistic"].predict_proba(X_scenario_scaled)[:, 1]
    output_df["random_forest_probability"] = models["random_forest"].predict_proba(X_scenario_scaled)[:, 1]
    output_df["xgboost_probability"] = models["xgboost"].predict_proba(X_scenario_scaled)[:, 1]

    output_df["ensemble_probability"] = output_df[
        ["logistic_probability", "random_forest_probability", "xgboost_probability"]
    ].mean(axis=1)

    output_df = output_df.sort_values(
        by=["scenario", "ensemble_probability"],
        ascending=[False, False],
    ).reset_index(drop=True)

    return output_df


def export_results(results_df: pd.DataFrame, output_file: Path) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)

    try:
        results_df.to_csv(output_file, index=False)
    except Exception as exc:
        raise ScenarioAnalysisError(f"Failed to write output file {output_file}: {exc}") from exc

    logging.info("Saved scenario predictions: %s", output_file)


def run_pipeline(
    input_file: Path,
    output_file: Path,
    train_max_year: int,
    scale_pos_weight: float,
) -> pd.DataFrame:
    X_train, y_train = load_training_data(input_file=input_file, train_max_year=train_max_year)

    scaler, models = fit_scaler_and_models(
        X_train=X_train,
        y_train=y_train,
        scale_pos_weight=scale_pos_weight,
    )

    scenario_df = build_synthetic_scenarios()
    results_df = predict_scenario_probabilities(
        scenario_df=scenario_df,
        scaler=scaler,
        models=models,
    )

    export_results(results_df=results_df, output_file=output_file)
    logging.info("Phase 6 scenario analysis completed successfully.")
    return results_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run 2026 what-if scenario analysis for F1 championship probabilities."
    )
    parser.add_argument(
        "--input-file",
        type=Path,
        default=Path("outputs") / "season_features.csv",
        help="Path to season_features.csv.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=Path("outputs") / "scenario_predictions_2026.csv",
        help="Path to write scenario predictions CSV.",
    )
    parser.add_argument(
        "--train-max-year",
        type=int,
        default=2022,
        help="Maximum season year included in training data.",
    )
    parser.add_argument(
        "--scale-pos-weight",
        type=float,
        default=25.8,
        help="XGBoost positive-class scaling weight.",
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
        results_df = run_pipeline(
            input_file=args.input_file,
            output_file=args.output_file,
            train_max_year=args.train_max_year,
            scale_pos_weight=args.scale_pos_weight,
        )
        print(results_df.to_string(index=False))
        return 0
    except ScenarioAnalysisError as exc:
        logging.error("Scenario analysis failed: %s", exc)
        return 1
    except Exception as exc:
        logging.exception("Unexpected fatal error: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
