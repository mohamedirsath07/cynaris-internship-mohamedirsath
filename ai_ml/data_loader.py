from pathlib import Path

import pandas as pd


def load_dataset(dataset_path: Path) -> pd.DataFrame:
    """Load a non-empty CSV file or raise a clear error."""
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    dataset = pd.read_csv(dataset_path)
    if dataset.empty:
        raise ValueError(f"Dataset contains no rows: {dataset_path}")

    return dataset


def print_dataset_overview(dataset: pd.DataFrame) -> None:
    """Print dataset dimensions, column types, and a five-row preview."""
    print(f"Rows: {len(dataset)}")
    print(f"Columns ({len(dataset.columns)}): {', '.join(dataset.columns)}")
    print("Data types:")
    print(dataset.dtypes.to_string())
    print("Preview (first 5 rows):")
    print(dataset.head().to_string(index=False))
