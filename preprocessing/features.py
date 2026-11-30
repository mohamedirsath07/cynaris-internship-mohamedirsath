import pandas as pd


def engineer_features(dataset: pd.DataFrame) -> pd.DataFrame:
    """Add calendar, weather interaction, and temperature-band features."""
    if "dteday" not in dataset.columns:
        raise ValueError("Feature engineering requires a 'dteday' column.")
    if not {"temp", "hum"}.issubset(dataset.columns):
        raise ValueError("Feature engineering requires 'temp' and 'hum' columns.")

    engineered = dataset.copy()
    date_values = pd.to_datetime(engineered["dteday"], errors="coerce")
    if date_values.isna().any():
        raise ValueError("'dteday' contains invalid or missing dates.")

    engineered["calendar_year"] = date_values.dt.year
    engineered["calendar_month"] = date_values.dt.month
    engineered["day_of_week"] = date_values.dt.dayofweek
    engineered["day_of_year"] = date_values.dt.dayofyear
    engineered["is_weekend"] = (date_values.dt.dayofweek >= 5).astype("int8")
    engineered["temp_humidity_interaction"] = (
        pd.to_numeric(engineered["temp"], errors="raise")
        * pd.to_numeric(engineered["hum"], errors="raise")
    )
    engineered["temp_bin"] = pd.cut(
        pd.to_numeric(engineered["temp"], errors="raise"),
        bins=[-float("inf"), 0.25, 0.50, 0.75, float("inf")],
        labels=["cool", "mild", "warm", "hot"],
        include_lowest=True,
    ).astype("string")

    return engineered
