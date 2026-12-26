"""Unit tests for data preparation, business metrics, and tool dispatch."""

import json
import pandas as pd
import pytest

from src.agent import execute_tool
from src.data_prep import clean_sales_data, load_clean_sales, prepare_and_save
from src import metrics


@pytest.fixture
def sample_raw_df() -> pd.DataFrame:
    """Create a small raw DataFrame with mixed dates, statuses, and duplicates."""
    return pd.DataFrame(
        [
            {
                "order_id": "ORD-1",
                "order_date": "2025-01-10",
                "customer_id": "C1",
                "category": "Eletrônicos",
                "product": "Fone",
                "city": "São Paulo",
                "quantity": 2,
                "unit_price": 100.0,
                "status": "completed",
            },
            {
                "order_id": "ORD-1",
                "order_date": "2025-01-10",
                "customer_id": "C1",
                "category": "Eletrônicos",
                "product": "Fone",
                "city": "São Paulo",
                "quantity": 2,
                "unit_price": 100.0,
                "status": "completed",
            },
            {
                "order_id": "ORD-2",
                "order_date": "15/01/2025",
                "customer_id": "C1",
                "category": "Livros",
                "product": "Python",
                "city": "Rio de Janeiro",
                "quantity": 1,
                "unit_price": 50.0,
                "status": " Concluído ",
            },
            {
                "order_id": "ORD-3",
                "order_date": "2025-02-05",
                "customer_id": "C2",
                "category": "Livros",
                "product": "SQL",
                "city": "Curitiba",
                "quantity": 1,
                "unit_price": 150.0,
                "status": "completed",
            },
            {
                "order_id": "ORD-4",
                "order_date": "2025-02-10",
                "customer_id": "C3",
                "category": "Eletrônicos",
                "product": "Mouse",
                "city": "São Paulo",
                "quantity": 1,
                "unit_price": 80.0,
                "status": "Cancelado",
            },
        ]
    )


def test_clean_sales_data_dedup_and_standardize(sample_raw_df: pd.DataFrame) -> None:
    cleaned = clean_sales_data(sample_raw_df)
    assert len(cleaned) == 4
    assert set(cleaned["status"].unique()) == {"completed", "cancelled"}
    assert cleaned["revenue"].sum() == pytest.approx(480.0)


def test_prepare_and_load_csv_format(tmp_path, sample_raw_df: pd.DataFrame) -> None:
    raw_file = tmp_path / "raw.csv"
    clean_file = tmp_path / "clean.csv"
    sample_raw_df.to_csv(raw_file, index=False)

    saved = prepare_and_save(raw_path=raw_file, clean_path=clean_file)
    raw_text = clean_file.read_text(encoding="utf-8")
    assert ";" in raw_text
    assert "100,0" in raw_text

    loaded = load_clean_sales(clean_path=clean_file)
    assert len(loaded) == len(saved)
    assert loaded["revenue"].sum() == pytest.approx(saved["revenue"].sum())


def test_business_metrics(sample_raw_df: pd.DataFrame) -> None:
    df = clean_sales_data(sample_raw_df)

    # Completed orders: ORD-1 (200), ORD-2 (50), ORD-3 (150) => total 400
    assert metrics.get_total_revenue(df) == pytest.approx(400.0)
    assert metrics.get_total_orders(df) == 3
    assert metrics.get_average_ticket(df) == pytest.approx(133.33)
    assert metrics.get_unique_customers(df) == 2
    assert metrics.get_average_revenue_per_customer(df) == pytest.approx(200.0)
    # 1 cancelled out of 4 total = 25%
    assert metrics.get_cancellation_rate(df) == pytest.approx(25.0)

    # Category filter
    assert metrics.get_total_revenue(df, "Livros") == pytest.approx(200.0)
    assert metrics.get_total_orders(df, "Livros") == 2

    # Monthly revenue
    monthly = metrics.get_monthly_revenue(df)
    assert monthly == [
        {"month": "2025-01", "revenue": 250.0},
        {"month": "2025-02", "revenue": 150.0},
    ]

    # Top cities
    cities = metrics.get_top_cities(df, top_n=2)
    assert cities[0]["city"] == "São Paulo"
    assert cities[0]["revenue"] == pytest.approx(200.0)


def test_sales_by_date_range_and_tool_dispatch(sample_raw_df: pd.DataFrame) -> None:
    df = clean_sales_data(sample_raw_df)
    res_json = execute_tool(
        df,
        "get_sales_by_date_range",
        {"start_date": "2025-01-01", "end_date": "2025-01-31"},
    )
    res = json.loads(res_json)
    assert res["total_revenue"] == pytest.approx(250.0)
    assert res["total_orders"] == 2
