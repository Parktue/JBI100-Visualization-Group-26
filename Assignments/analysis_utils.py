"""Reusable utilities for JBI100 Assignment 1 (dataset exploration).

These functions make no assumptions about which of the two course datasets
is chosen. They operate on one CSV or Excel table at a time.
"""

from pathlib import Path

import pandas as pd
from pandas.api.types import is_numeric_dtype


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load one CSV file, treating whitespace-only fields as missing."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}. Put a Canvas CSV in data/.")
    data = pd.read_csv(path, low_memory=False)
    return data.replace(r"^\s*$", pd.NA, regex=True)


def load_xlsx(path: str | Path) -> pd.DataFrame:
    """Load one Excel file, treating whitespace-only fields as missing."""
    data = pd.read_excel(path)
    return data.replace(r"^\s*$", pd.NA, regex=True)


def read_cell(data: pd.DataFrame, row: int, column: int | str):
    """Get a cell by zero-based row index and column index/name.

    Example: read_cell(data, 0, 2) or read_cell(data, 0, "country").
    """
    if isinstance(column, str):
        return data.iloc[row][column]
    return data.iloc[row, column]


def attribute_overview(data: pd.DataFrame) -> pd.DataFrame:
    """Show column names, types, non-missing values, and unique values."""
    return pd.DataFrame({
        "dtype": data.dtypes.astype(str),
        "non_missing": data.notna().sum(),
        "unique_non_missing": data.nunique(dropna=True),
        "example": [s.dropna().iloc[0] if s.notna().any() else None for _, s in data.items()],
    })


def attribute_distribution(data: pd.DataFrame, column: str, bins: int = 10) -> pd.Series:
    """Return frequency counts; bin numeric columns with many distinct values.

    Missing values are counted in missingness_summary rather than histogram bins.
    """
    values = data[column]
    if is_numeric_dtype(values) and values.nunique(dropna=True) > bins:
        return pd.cut(values.dropna(), bins=bins).value_counts(sort=False)
    return values.value_counts(dropna=False)


def missingness_summary(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Count missing values per attribute and per row (entry)."""
    per_attribute = pd.DataFrame({
        "missing_count": data.isna().sum(),
        "missing_pct": 100 * data.isna().mean(),
    }).sort_values("missing_count", ascending=False)
    per_entry = pd.DataFrame({
        "missing_count": data.isna().sum(axis=1),
        "missing_pct": 100 * data.isna().mean(axis=1),
    })
    return per_attribute, per_entry


def drop_missing_critical_rows(
    data: pd.DataFrame, critical_columns: list[str]
) -> tuple[pd.DataFrame, int]:
    """Optional missing-data treatment: drop only rows missing required fields.

    Decide which columns are critical based on the chosen visualization goal.
    Returning the number removed helps document impact on the dataset.
    """
    if not critical_columns:
        return data.copy(), 0
    cleaned = data.dropna(subset=critical_columns).copy()
    return cleaned, len(data) - len(cleaned)
