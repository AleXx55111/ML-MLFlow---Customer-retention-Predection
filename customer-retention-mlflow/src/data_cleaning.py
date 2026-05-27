"""Data cleaning utilities."""

import pandas as pd


def clean_data(data: pd.DataFrame) -> pd.DataFrame:
    """Clean the dataset by removing missing values and duplicate rows."""
    print("Missing values before cleaning:")
    print(data.isna().sum())

    cleaned = data.dropna().drop_duplicates().copy()

    print("\nMissing values after cleaning:")
    print(cleaned.isna().sum())

    return cleaned
