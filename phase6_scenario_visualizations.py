from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


INPUT_FILE = Path("outputs") / "scenario_predictions_2026.csv"
OUTPUT_DIR = Path("outputs")
OUTPUT_FILES = {
    "A": OUTPUT_DIR / "chart_scenario_A.png",
    "B": OUTPUT_DIR / "chart_scenario_B.png",
    "C": OUTPUT_DIR / "chart_scenario_C.png",
}


def scenario_key(value: str) -> str | None:
    match = re.search(r"Scenario\s+([A-Z])", str(value), flags=re.IGNORECASE)
    if not match:
        return None
    return match.group(1).upper()


def load_data(input_file: Path) -> pd.DataFrame:
    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file.resolve()}")

    df = pd.read_csv(input_file)
    required_columns = {
        "scenario",
        "driver_name",
        "wins",
        "podiums",
        "ensemble_probability",
    }
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df["scenario_key"] = df["scenario"].apply(scenario_key)
    df["ensemble_probability"] = pd.to_numeric(df["ensemble_probability"], errors="coerce")
    df["wins"] = pd.to_numeric(df["wins"], errors="coerce")
    df["podiums"] = pd.to_numeric(df["podiums"], errors="coerce")

    df = df.dropna(subset=["scenario_key", "ensemble_probability", "wins", "podiums"])
    return df


def plot_scenario(df: pd.DataFrame, scenario_letter: str, output_file: Path) -> None:
    scenario_df = df[df["scenario_key"] == scenario_letter].copy()
    if scenario_df.empty:
        raise ValueError(f"No rows found for Scenario {scenario_letter}")

    scenario_name = scenario_df["scenario"].iloc[0]
    scenario_df = scenario_df.sort_values("ensemble_probability", ascending=False).reset_index(drop=True)
    scenario_df["ensemble_pct"] = scenario_df["ensemble_probability"] * 100

    sns.set_theme(style="whitegrid", context="talk")
    fig, ax = plt.subplots(figsize=(12, 7))

    palette = sns.color_palette("Blues_r", n_colors=max(len(scenario_df), 3))
    sns.barplot(
        data=scenario_df,
        x="ensemble_pct",
        y="driver_name",
        hue="driver_name",
        dodge=False,
        palette=palette,
        legend=False,
        ax=ax,
    )

    ax.set_title(f"2026 {scenario_name}: Ensemble Championship Probabilities", fontweight="bold", pad=12)
    ax.set_xlabel("Ensemble Championship Probability (%)", fontweight="bold")
    ax.set_ylabel("Driver", fontweight="bold")

    max_pct = float(scenario_df["ensemble_pct"].max())
    ax.set_xlim(0, max_pct + max(5.0, max_pct * 0.15))

    for patch, (_, row) in zip(ax.patches, scenario_df.iterrows()):
        width = patch.get_width()
        y = patch.get_y() + patch.get_height() / 2
        label = f"{row['ensemble_pct']:.1f}% | Wins: {int(row['wins'])} | Podiums: {int(row['podiums'])}"
        ax.text(width + 0.5, y, label, va="center", ha="left", fontsize=11)

    sns.despine(ax=ax, top=True, right=True)
    fig.tight_layout()
    fig.savefig(output_file, dpi=350, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data(INPUT_FILE)

    generated_paths: list[Path] = []
    for key, output_path in OUTPUT_FILES.items():
        plot_scenario(df=df, scenario_letter=key, output_file=output_path)
        generated_paths.append(output_path.resolve())

    print("Successfully generated scenario visualizations:")
    for path in generated_paths:
        print(str(path))


if __name__ == "__main__":
    main()
