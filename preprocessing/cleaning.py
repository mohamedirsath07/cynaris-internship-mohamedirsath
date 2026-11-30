from pathlib import Path

import pandas as pd


def clean_missing_values(
    dataset: pd.DataFrame, missing_column_threshold: float = 0.40
) -> pd.DataFrame:
    """Drop highly incomplete columns and impute remaining values by dtype.

    Numeric columns use their median. Other columns use their mode, or the
    explicit "Unknown" label when no non-null mode exists.
    """
    if dataset.empty:
        raise ValueError("Cannot clean an empty dataset.")
    if not 0 <= missing_column_threshold <= 1:
        raise ValueError("missing_column_threshold must be between 0 and 1.")

    cleaned = dataset.copy()
    missing_fraction = cleaned.isna().mean()
    dropped_columns = missing_fraction[
        missing_fraction > missing_column_threshold
    ].index
    cleaned = cleaned.drop(columns=dropped_columns)

    for column in cleaned.columns:
        if not cleaned[column].isna().any():
            continue

        if pd.api.types.is_numeric_dtype(cleaned[column]):
            median = cleaned[column].median()
            cleaned[column] = cleaned[column].fillna(median)
        else:
            mode = cleaned[column].mode(dropna=True)
            fill_value = mode.iloc[0] if not mode.empty else "Unknown"
            cleaned[column] = cleaned[column].fillna(fill_value)

    if cleaned.isna().sum().sum() != 0:
        raise AssertionError("Missing values remain after cleaning.")

    return cleaned


def clean_csv(
    input_path: Path,
    output_path: Path,
    missing_column_threshold: float = 0.40,
) -> pd.DataFrame:
    """Clean a CSV, save the result, and return the cleaned dataframe."""
    dataset = pd.read_csv(input_path)
    cleaned = clean_missing_values(dataset, missing_column_threshold)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output_path, index=False)
    return cleaned


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    source_path = project_root / "data" / "sample_dataset.csv"
    cleaned_path = project_root / "data" / "cleaned_dataset.csv"
    result = clean_csv(source_path, cleaned_path)
    print(f"Saved {len(result)} rows and {len(result.columns)} columns to {cleaned_path}")
    print(f"Remaining missing values: {int(result.isna().sum().sum())}")
