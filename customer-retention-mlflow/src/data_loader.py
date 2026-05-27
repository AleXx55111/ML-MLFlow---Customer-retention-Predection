"""Data loading utilities for the Customer Retention MLflow project."""

from pathlib import Path
import pandas as pd


def load_data(file_path: str | Path) -> pd.DataFrame:
    """Load customer retention data from a CSV file."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")
    return pd.read_csv(path)
