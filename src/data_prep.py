"""Data preparation module for Data Pilot.

Reads raw sales CSV, cleans dates, standardizes status values,
removes duplicates, computes revenue, and saves/loads the clean
dataset using ';' as separator and ',' as decimal.
"""

from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "sales.csv"
CLEAN_DATA_PATH = BASE_DIR / "data" / "processed" / "sales_clean.csv"

STATUS_MAP = {
    "completed": "completed",
    "concluido": "completed",
    "concluído": "completed",
    "done": "completed",
    "cancelled": "cancelled",
    "canceled": "cancelled",
    "cancelado": "cancelled",
    "pending": "pending",
    "pendente": "pending",
}


def _parse_mixed_dates(series: pd.Series) -> pd.Series:
    """Parse dates supporting both ISO (YYYY-MM-DD) and BR (DD/MM/YYYY) formats."""
    parsed = pd.to_datetime(series, format="%Y-%m-%d", errors="coerce")
    mask_na = parsed.isna()
    if mask_na.any():
        parsed.loc[mask_na] = pd.to_datetime(
            series.loc[mask_na], format="%d/%m/%Y", errors="coerce"
        )
    return parsed


def clean_sales_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and standardize raw sales DataFrame."""
    df = df.copy()

    # Strip whitespace from string columns
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype(str).str.strip()

    # Parse dates and drop rows with invalid dates
    df["order_date"] = _parse_mixed_dates(df["order_date"])
    df = df.dropna(subset=["order_date"])

    # Standardize status
    df["status"] = (
        df["status"]
        .str.lower()
        .str.strip()
        .map(lambda s: STATUS_MAP.get(s, s))
    )

    # Remove duplicates based on order_id (keep first occurrence)
    df = df.drop_duplicates(subset=["order_id"], keep="first")

    # Ensure numeric types for quantity and unit_price
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(0).astype(int)
    df["unit_price"] = pd.to_numeric(df["unit_price"], errors="coerce").fillna(0.0)

    # Create revenue column
    df["revenue"] = (df["quantity"] * df["unit_price"]).round(2)

    # Sort chronologically
    df = df.sort_values("order_date").reset_index(drop=True)
    return df


def prepare_and_save(
    raw_path: Path = RAW_DATA_PATH,
    clean_path: Path = CLEAN_DATA_PATH,
) -> pd.DataFrame:
    """Read raw CSV, clean it, save with ';' separator and ',' decimal, and return it."""
    raw_df = pd.read_csv(raw_path)
    clean_df = clean_sales_data(raw_df)

    clean_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(clean_path, sep=";", decimal=",", index=False)
    return clean_df


def load_clean_sales(clean_path: Path = CLEAN_DATA_PATH) -> pd.DataFrame:
    """Load the cleaned sales CSV using ';' separator and ',' decimal."""
    if not clean_path.exists():
        return prepare_and_save(clean_path=clean_path)

    df = pd.read_csv(clean_path, sep=";", decimal=",", parse_dates=["order_date"])
    return df


if __name__ == "__main__":
    result = prepare_and_save()
    print(f"Dados limpos salvos em {CLEAN_DATA_PATH} ({len(result)} registros).")
