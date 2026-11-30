from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


SEASON_NAMES = {
    1: "Winter",
    2: "Spring",
    3: "Summer",
    4: "Fall",
}


@dataclass(frozen=True)
class ResearchFindings:
    row_count: int
    average_daily_rentals: float
    median_daily_rentals: float
    highest_demand_season: str
    temperature_demand_correlation: float
    first_date: str
    last_date: str


def analyze_bike_demand(dataset: pd.DataFrame) -> ResearchFindings:
    """Summarize bike demand without making causal claims."""
    required_columns = {"dteday", "season", "temp", "cnt"}
    missing_columns = required_columns.difference(dataset.columns)
    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {', '.join(sorted(missing_columns))}"
        )

    analysis_columns = ["dteday", "season", "temp", "cnt"]
    if dataset[analysis_columns].isna().any().any():
        raise ValueError("Required analysis columns contain missing values.")

    numeric = dataset[["season", "temp", "cnt"]].apply(
        pd.to_numeric, errors="coerce"
    )
    if numeric.isna().any().any():
        raise ValueError("Required analysis columns contain non-numeric values.")

    season_means = numeric.groupby("season")["cnt"].mean()
    if season_means.empty or not season_means.index.isin(SEASON_NAMES).all():
        raise ValueError("Dataset contains unknown or missing season codes.")

    correlation = numeric["temp"].corr(numeric["cnt"])
    if pd.isna(correlation):
        raise ValueError("Could not calculate temperature-demand correlation.")

    dates = pd.to_datetime(dataset["dteday"], errors="coerce")
    if dates.isna().any():
        raise ValueError("Dataset contains invalid dates.")

    top_season_code = int(season_means.idxmax())
    return ResearchFindings(
        row_count=len(dataset),
        average_daily_rentals=float(numeric["cnt"].mean()),
        median_daily_rentals=float(numeric["cnt"].median()),
        highest_demand_season=SEASON_NAMES[top_season_code],
        temperature_demand_correlation=float(correlation),
        first_date=dates.min().date().isoformat(),
        last_date=dates.max().date().isoformat(),
    )


def create_demand_plot(dataset: pd.DataFrame, output_path: Path) -> None:
    """Save a chart of daily demand against temperature and season."""
    chart_data = dataset[["season", "temp", "cnt"]].copy()
    chart_data["season"] = pd.to_numeric(chart_data["season"], errors="raise")
    chart_data["season"] = chart_data["season"].map(SEASON_NAMES)
    if chart_data.isna().any().any():
        raise ValueError("Cannot plot rows with missing or unknown analysis values.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.regplot(
        data=chart_data,
        x="temp",
        y="cnt",
        scatter_kws={"alpha": 0.35, "s": 20},
        line_kws={"color": "darkred"},
        ax=axes[0],
    )
    axes[0].set_title("Daily rentals and normalized temperature")
    axes[0].set_xlabel("Normalized temperature")
    axes[0].set_ylabel("Daily rentals")

    sns.barplot(data=chart_data, x="season", y="cnt", errorbar=None, ax=axes[1])
    axes[1].set_title("Average daily rentals by season")
    axes[1].set_xlabel("Season")
    axes[1].set_ylabel("Daily rentals")

    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
