"""
Data access. Three interchangeable sources, all returning the same pandas frames:

* parquet  - data/*.parquet shipped with the repo (exported from the fashion-retail-data-platform marts)
* duckdb   - the platform's local warehouse file (FASHION_DUCKDB_PATH)
* snowflake- FASHION_RETAIL.MARTS in Snowflake (SNOWFLAKE_* env vars)
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"

QUERIES = {
    "weekly_demand": "select * from {schema}.mart_article_weekly_demand",
    "transactions": "select customer_id, article_id, purchase_date, sale_amount, is_returned, product_group_name "
                    "from {schema}.fct_sales",
    "rfm": "select * from {schema}.mart_customer_rfm",
    "articles": "select article_id, product_name, product_group_name, product_type, colour, index_name, "
                "current_list_price, abc_class from {schema}.dim_articles",
}


def load(name: str, source: str | None = None) -> pd.DataFrame:
    source = source or os.environ.get("FASHION_DATA_SOURCE", "parquet")
    if source == "parquet":
        return pd.read_parquet(DATA / f"{name}.parquet")
    if source == "duckdb":
        import duckdb

        path = os.environ.get("FASHION_DUCKDB_PATH", str(ROOT.parent / "fashion-retail-data-platform" / "data" / "fashion_retail.duckdb"))
        with duckdb.connect(path, read_only=True) as con:
            return con.execute(QUERIES[name].format(schema="marts")).df()
    if source == "snowflake":
        import snowflake.connector

        con = snowflake.connector.connect(
            account=os.environ["SNOWFLAKE_ACCOUNT"], user=os.environ["SNOWFLAKE_USER"],
            password=os.environ.get("SNOWFLAKE_PASSWORD"), role=os.environ.get("SNOWFLAKE_ROLE", "REPORTER"),
            warehouse=os.environ.get("SNOWFLAKE_WAREHOUSE", "REPORTING_WH"), database="FASHION_RETAIL",
        )
        try:
            df = con.cursor().execute(QUERIES[name].format(schema="MARTS")).fetch_pandas_all()
            df.columns = [c.lower() for c in df.columns]
            return df
        finally:
            con.close()
    raise ValueError(f"unknown source {source}")


def export_parquet(source: str = "duckdb") -> None:
    """Refresh data/*.parquet from the warehouse."""
    DATA.mkdir(exist_ok=True)
    for name in QUERIES:
        df = load(name, source)
        df.to_parquet(DATA / f"{name}.parquet", index=False)
        print(f"{name:15s} {len(df):>9,} rows")


if __name__ == "__main__":
    import sys

    export_parquet(sys.argv[1] if len(sys.argv) > 1 else "duckdb")
