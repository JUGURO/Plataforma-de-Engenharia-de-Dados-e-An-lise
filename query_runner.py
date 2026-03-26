"""
sql/query_runner.py
Runs optimized SQL queries against the processed Parquet warehouse using DuckDB.
DuckDB reads Parquet files directly — no separate DB server required.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

WAREHOUSE_PATH = Path(__file__).parent.parent / "data" / "warehouse"
PROCESSED_PATH = Path(__file__).parent.parent / "data" / "processed"


def _get_conn():
    try:
        import duckdb
        return duckdb
    except ImportError:
        raise ImportError("duckdb is required. Run: pip install duckdb")


def run_query(sql: str, parquet_path: str | Path | None = None) -> pd.DataFrame:
    """Execute a SQL query against the Parquet warehouse and return a DataFrame."""
    duckdb = _get_conn()
    parquet_path = parquet_path or (PROCESSED_PATH / "transactions_clean.parquet")

    t0 = time.perf_counter()
    # DuckDB can read Parquet via the `transactions` alias
    con = duckdb.connect()
    con.execute(f"CREATE VIEW transactions AS SELECT * FROM read_parquet('{parquet_path}')")

    result = con.execute(sql).df()
    elapsed = (time.perf_counter() - t0) * 1000

    logger.info(f"Query returned {len(result):,} rows in {elapsed:.1f}ms")
    con.close()
    return result


class WarehouseQueryEngine:
    """
    Pre-built query methods mapping to the SQL in queries.sql.
    Uses DuckDB for in-process columnar execution — handles 1M+ rows efficiently.
    """

    MONTHLY_REVENUE_SQL = """
        WITH monthly AS (
            SELECT
                DATE_TRUNC('month', timestamp::TIMESTAMP) AS month,
                COUNT(*)                                   AS total_orders,
                COUNT(DISTINCT customer_id)                AS unique_customers,
                SUM(net_revenue)                           AS revenue,
                AVG(net_revenue)                           AS avg_order_value,
                SUM(CASE WHEN status='completed' THEN 1 ELSE 0 END) AS completed_orders,
                SUM(CASE WHEN status='cancelled' THEN 1 ELSE 0 END) AS cancelled_orders
            FROM transactions
            GROUP BY 1
        )
        SELECT *,
            LAG(revenue) OVER (ORDER BY month) AS prev_revenue,
            SUM(revenue) OVER (ORDER BY month ROWS UNBOUNDED PRECEDING) AS cumulative_revenue,
            ROUND(100.0*(revenue - LAG(revenue) OVER (ORDER BY month))
                  / NULLIF(LAG(revenue) OVER (ORDER BY month), 0), 2) AS mom_growth_pct
        FROM monthly
        ORDER BY month
    """

    CATEGORY_PERFORMANCE_SQL = """
        SELECT
            category,
            COUNT(*)                  AS orders,
            COUNT(DISTINCT customer_id) AS customers,
            ROUND(SUM(net_revenue), 2) AS revenue,
            ROUND(AVG(net_revenue), 2) AS avg_ticket,
            ROUND(100.0 * SUM(CASE WHEN status='completed' THEN 1 ELSE 0 END)/COUNT(*), 2) AS conversion_rate,
            ROUND(100.0 * SUM(net_revenue)/SUM(SUM(net_revenue)) OVER (), 2) AS revenue_share_pct
        FROM transactions
        GROUP BY category
        ORDER BY revenue DESC
    """

    REGION_ANALYSIS_SQL = """
        SELECT
            region,
            COUNT(*) AS orders,
            ROUND(SUM(net_revenue), 2) AS revenue,
            ROUND(AVG(net_revenue), 2) AS avg_ticket,
            COUNT(DISTINCT customer_id) AS customers
        FROM transactions
        WHERE status = 'completed'
        GROUP BY region
        ORDER BY revenue DESC
    """

    PAYMENT_ANALYSIS_SQL = """
        SELECT
            payment_method,
            COUNT(*) AS orders,
            ROUND(SUM(net_revenue), 2) AS revenue,
            ROUND(AVG(net_revenue), 2) AS avg_ticket,
            ROUND(AVG(discount_pct)*100, 2) AS avg_discount_pct,
            ROUND(100.0 * orders / SUM(orders) OVER (), 2) AS share_pct
        FROM transactions
        WHERE status = 'completed'
        GROUP BY payment_method
        ORDER BY revenue DESC
    """

    HOURLY_HEATMAP_SQL = """
        SELECT
            EXTRACT(DOW  FROM timestamp::TIMESTAMP) AS day_of_week,
            EXTRACT(HOUR FROM timestamp::TIMESTAMP) AS hour_of_day,
            COUNT(*) AS orders,
            ROUND(SUM(net_revenue), 2) AS revenue
        FROM transactions
        GROUP BY 1, 2
        ORDER BY 1, 2
    """

    def __init__(self, parquet_path: str | Path | None = None):
        self.parquet_path = parquet_path or (PROCESSED_PATH / "transactions_clean.parquet")
        self._duckdb = _get_conn()
        self._con = None

    def _connect(self):
        if self._con is None:
            self._con = self._duckdb.connect()
            self._con.execute(
                f"CREATE OR REPLACE VIEW transactions AS "
                f"SELECT * FROM read_parquet('{self.parquet_path}')"
            )
        return self._con

    def _run(self, sql: str) -> pd.DataFrame:
        t0 = time.perf_counter()
        result = self._connect().execute(sql).df()
        logger.info(f"Query OK — {len(result):,} rows in {(time.perf_counter()-t0)*1000:.1f}ms")
        return result

    def monthly_revenue(self) -> pd.DataFrame:
        return self._run(self.MONTHLY_REVENUE_SQL)

    def category_performance(self) -> pd.DataFrame:
        return self._run(self.CATEGORY_PERFORMANCE_SQL)

    def region_analysis(self) -> pd.DataFrame:
        return self._run(self.REGION_ANALYSIS_SQL)

    def payment_analysis(self) -> pd.DataFrame:
        return self._run(self.PAYMENT_ANALYSIS_SQL)

    def hourly_heatmap(self) -> pd.DataFrame:
        return self._run(self.HOURLY_HEATMAP_SQL)

    def custom(self, sql: str) -> pd.DataFrame:
        return self._run(sql)

    def close(self):
        if self._con:
            self._con.close()
            self._con = None
