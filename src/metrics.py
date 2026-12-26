"""Business metrics calculation module for Data Pilot.

All revenue, order count, ticket, and customer metrics are calculated
strictly over completed orders ('status == "completed"'). Cancellation rate
is calculated over all orders in the filtered scope.
"""

from typing import Optional
import pandas as pd


def _filter_category(df: pd.DataFrame, category: Optional[str] = None) -> pd.DataFrame:
    """Filter DataFrame by category (case-insensitive) if provided."""
    if not category or category.strip().lower() in ("todas", "all", ""):
        return df
    target = category.strip().lower()
    return df[df["category"].str.lower() == target]


def _completed_orders(df: pd.DataFrame, category: Optional[str] = None) -> pd.DataFrame:
    """Return only completed orders, optionally filtered by category."""
    filtered = _filter_category(df, category)
    return filtered[filtered["status"] == "completed"]


def list_categories(df: pd.DataFrame) -> list[str]:
    """Return sorted list of unique product categories."""
    return sorted(df["category"].dropna().unique().tolist())


def get_total_revenue(df: pd.DataFrame, category: Optional[str] = None) -> float:
    """Calculate total revenue from completed orders."""
    completed = _completed_orders(df, category)
    return round(float(completed["revenue"].sum()), 2)


def get_total_orders(df: pd.DataFrame, category: Optional[str] = None) -> int:
    """Count total completed orders."""
    completed = _completed_orders(df, category)
    return int(len(completed))


def get_average_ticket(df: pd.DataFrame, category: Optional[str] = None) -> float:
    """Calculate average order value (ticket médio) from completed orders."""
    completed = _completed_orders(df, category)
    if completed.empty:
        return 0.0
    return round(float(completed["revenue"].sum() / len(completed)), 2)


def get_unique_customers(df: pd.DataFrame, category: Optional[str] = None) -> int:
    """Count unique customers with at least one completed order."""
    completed = _completed_orders(df, category)
    return int(completed["customer_id"].nunique())


def get_cancellation_rate(df: pd.DataFrame, category: Optional[str] = None) -> float:
    """Calculate percentage of cancelled orders over all orders."""
    filtered = _filter_category(df, category)
    if filtered.empty:
        return 0.0
    cancelled_count = int((filtered["status"] == "cancelled").sum())
    return round((cancelled_count / len(filtered)) * 100.0, 2)


def get_average_revenue_per_customer(
    df: pd.DataFrame, category: Optional[str] = None
) -> float:
    """Calculate average revenue per unique customer (completed orders)."""
    unique_customers = get_unique_customers(df, category)
    if unique_customers == 0:
        return 0.0
    total_revenue = get_total_revenue(df, category)
    return round(total_revenue / unique_customers, 2)


def get_monthly_revenue(
    df: pd.DataFrame, category: Optional[str] = None
) -> list[dict]:
    """Calculate monthly revenue from completed orders, sorted chronologically."""
    completed = _completed_orders(df, category).copy()
    if completed.empty:
        return []

    completed["month"] = completed["order_date"].dt.to_period("M").astype(str)
    grouped = (
        completed.groupby("month", as_index=False)["revenue"]
        .sum()
        .sort_values("month")
    )
    return [
        {"month": row["month"], "revenue": round(float(row["revenue"]), 2)}
        for _, row in grouped.iterrows()
    ]


def get_top_cities(
    df: pd.DataFrame, top_n: int = 5, category: Optional[str] = None
) -> list[dict]:
    """Return top N cities by total revenue from completed orders."""
    completed = _completed_orders(df, category)
    if completed.empty:
        return []

    grouped = (
        completed.groupby("city", as_index=False)
        .agg(revenue=("revenue", "sum"), orders=("order_id", "count"))
        .sort_values("revenue", ascending=False)
        .head(max(1, int(top_n)))
    )
    return [
        {
            "city": row["city"],
            "revenue": round(float(row["revenue"]), 2),
            "orders": int(row["orders"]),
        }
        for _, row in grouped.iterrows()
    ]


def get_sales_by_date_range(
    df: pd.DataFrame,
    start_date: str,
    end_date: str,
    category: Optional[str] = None,
) -> dict:
    """Calculate completed sales metrics for a specific date range (YYYY-MM-DD)."""
    start_ts = pd.to_datetime(start_date, errors="coerce")
    end_ts = pd.to_datetime(end_date, errors="coerce")

    if pd.isna(start_ts) or pd.isna(end_ts):
        return {
            "error": "Datas inválidas. Use o formato YYYY-MM-DD (ex: 2025-01-01).",
        }

    if start_ts > end_ts:
        return {
            "error": "A data inicial não pode ser maior que a data final.",
        }

    scoped = df[(df["order_date"] >= start_ts) & (df["order_date"] <= end_ts)]
    return {
        "start_date": start_ts.strftime("%Y-%m-%d"),
        "end_date": end_ts.strftime("%Y-%m-%d"),
        "category": category or "Todas",
        "total_revenue": get_total_revenue(scoped, category),
        "total_orders": get_total_orders(scoped, category),
        "average_ticket": get_average_ticket(scoped, category),
        "unique_customers": get_unique_customers(scoped, category),
        "cancellation_rate_pct": get_cancellation_rate(scoped, category),
    }
