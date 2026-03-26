"""
analysis/analytics.py
KPI computation engine — all aggregations are vectorized via Pandas/NumPy.
Computes business metrics across multiple dimensions for dashboard feeding.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── KPI definitions ───────────────────────────────────────────────────────────

@dataclass
class KPISnapshot:
    """Top-level business KPIs for a given period."""
    total_gmv: float
    total_net_revenue: float
    total_orders: int
    completed_orders: int
    cancelled_orders: int
    refunded_orders: int
    unique_customers: int
    avg_order_value: float
    conversion_rate: float    # completed / total
    cancellation_rate: float
    refund_rate: float
    avg_discount_pct: float
    new_customer_rate: float

    def to_dict(self) -> dict:
        return {
            "Total GMV": f"R$ {self.total_gmv:,.2f}",
            "Net Revenue": f"R$ {self.total_net_revenue:,.2f}",
            "Total Orders": f"{self.total_orders:,}",
            "Completed Orders": f"{self.completed_orders:,}",
            "Unique Customers": f"{self.unique_customers:,}",
            "Avg Order Value": f"R$ {self.avg_order_value:.2f}",
            "Conversion Rate": f"{self.conversion_rate:.1%}",
            "Cancellation Rate": f"{self.cancellation_rate:.1%}",
            "Refund Rate": f"{self.refund_rate:.1%}",
            "Avg Discount": f"{self.avg_discount_pct:.1%}",
            "New Customer Rate": f"{self.new_customer_rate:.1%}",
        }


class AnalyticsEngine:
    """
    Computes KPIs and dimensional breakdowns from a processed transactions DataFrame.
    Designed to work on DataFrames with 1M+ rows efficiently.
    """

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self._validate()

    def _validate(self):
        required = ["transaction_id", "net_revenue", "status", "timestamp"]
        missing = [c for c in required if c not in self.df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

    # ── Top-level KPIs ────────────────────────────────────────────────────────

    def compute_kpis(self, filter_completed_only: bool = False) -> KPISnapshot:
        df = self.df[self.df["status"] == "completed"] if filter_completed_only else self.df
        total = len(df)
        completed = (df["status"] == "completed").sum()
        cancelled = (df["status"] == "cancelled").sum()
        refunded = (df["status"] == "refunded").sum()

        return KPISnapshot(
            total_gmv=float(df.get("gmv", df["net_revenue"]).sum()),
            total_net_revenue=float(df["net_revenue"].sum()),
            total_orders=total,
            completed_orders=int(completed),
            cancelled_orders=int(cancelled),
            refunded_orders=int(refunded),
            unique_customers=int(df["customer_id"].nunique()),
            avg_order_value=float(df["net_revenue"].mean()),
            conversion_rate=float(completed / max(total, 1)),
            cancellation_rate=float(cancelled / max(total, 1)),
            refund_rate=float(refunded / max(total, 1)),
            avg_discount_pct=float(df.get("discount_pct", pd.Series([0.0])).mean()),
            new_customer_rate=float(
                df.get("is_first_purchase", pd.Series([False])).mean()
            ),
        )

    # ── Time series ───────────────────────────────────────────────────────────

    def revenue_over_time(
        self,
        freq: str = "ME",         # "D", "W", "ME", "QE"
        status_filter: list[str] | None = None,
    ) -> pd.DataFrame:
        df = self.df.copy()
        if status_filter:
            df = df[df["status"].isin(status_filter)]

        ts = pd.to_datetime(df["timestamp"])
        df = df.set_index(ts)

        result = (
            df["net_revenue"]
            .resample(freq)
            .agg(["sum", "mean", "count", "std"])
            .rename(columns={"sum": "revenue", "mean": "avg_order", "count": "orders", "std": "std_revenue"})
            .reset_index()
        )
        result["revenue_cumulative"] = result["revenue"].cumsum()
        result["mom_growth"] = result["revenue"].pct_change().round(4)
        return result

    # ── Category breakdown ────────────────────────────────────────────────────

    def revenue_by_category(self) -> pd.DataFrame:
        df = self.df[self.df["status"] == "completed"]
        result = (
            df.groupby("category", observed=True)
            .agg(
                revenue=("net_revenue", "sum"),
                orders=("transaction_id", "count"),
                avg_order_value=("net_revenue", "mean"),
                unique_customers=("customer_id", "nunique"),
                avg_discount=("discount_pct", "mean"),
            )
            .round(2)
            .sort_values("revenue", ascending=False)
            .reset_index()
        )
        result["revenue_share_pct"] = (result["revenue"] / result["revenue"].sum() * 100).round(2)
        return result

    # ── Channel analysis ──────────────────────────────────────────────────────

    def channel_performance(self) -> pd.DataFrame:
        result = (
            self.df.groupby("channel", observed=True)
            .agg(
                orders=("transaction_id", "count"),
                revenue=("net_revenue", "sum"),
                avg_order=("net_revenue", "mean"),
                cancellation_rate=("is_cancelled", "mean"),
                completion_rate=("is_completed", "mean"),
            )
            .round(4)
            .sort_values("revenue", ascending=False)
            .reset_index()
        )
        return result

    # ── Regional analysis ─────────────────────────────────────────────────────

    def revenue_by_region(self) -> pd.DataFrame:
        df = self.df[self.df["status"] == "completed"]
        result = (
            df.groupby("region", observed=True)
            .agg(
                revenue=("net_revenue", "sum"),
                orders=("transaction_id", "count"),
                customers=("customer_id", "nunique"),
                avg_ticket=("net_revenue", "mean"),
            )
            .round(2)
            .sort_values("revenue", ascending=False)
            .reset_index()
        )
        result["revenue_share_pct"] = (result["revenue"] / result["revenue"].sum() * 100).round(2)
        return result

    # ── Customer segmentation ─────────────────────────────────────────────────

    def customer_segment_analysis(self) -> pd.DataFrame:
        if "customer_segment" not in self.df.columns:
            return pd.DataFrame()
        df = self.df[self.df["status"] == "completed"]
        result = (
            df.groupby("customer_segment", observed=True)
            .agg(
                customers=("customer_id", "nunique"),
                orders=("transaction_id", "count"),
                revenue=("net_revenue", "sum"),
                avg_order=("net_revenue", "mean"),
                orders_per_customer=("transaction_id", lambda x: len(x) / df["customer_id"].nunique()),
            )
            .round(2)
            .reset_index()
        )
        result["revenue_share_pct"] = (result["revenue"] / result["revenue"].sum() * 100).round(2)
        return result

    # ── Cohort analysis ───────────────────────────────────────────────────────

    def cohort_retention(self) -> pd.DataFrame:
        """Monthly cohort retention table (cohort = first purchase month)."""
        df = self.df[self.df["status"] == "completed"].copy()
        df["order_month"] = pd.to_datetime(df["timestamp"]).dt.to_period("M")

        first_purchase = (
            df.groupby("customer_id")["order_month"].min().rename("cohort_month")
        )
        df = df.join(first_purchase, on="customer_id")
        df["periods_since_cohort"] = (df["order_month"] - df["cohort_month"]).apply(lambda x: x.n)

        cohort_data = (
            df.groupby(["cohort_month", "periods_since_cohort"])["customer_id"]
            .nunique()
            .reset_index()
            .rename(columns={"customer_id": "customers"})
        )

        cohort_pivot = cohort_data.pivot(
            index="cohort_month", columns="periods_since_cohort", values="customers"
        )

        # Retention rates
        retention = cohort_pivot.divide(cohort_pivot[0], axis=0).round(4)
        return retention

    # ── Hourly heatmap ────────────────────────────────────────────────────────

    def orders_heatmap(self) -> pd.DataFrame:
        """Orders count by day_of_week × hour for traffic pattern analysis."""
        df = self.df.copy()
        ts = pd.to_datetime(df["timestamp"])
        df["dow"] = ts.dt.dayofweek
        df["hour"] = ts.dt.hour

        heatmap = (
            df.groupby(["dow", "hour"])
            .agg(orders=("transaction_id", "count"), revenue=("net_revenue", "sum"))
            .reset_index()
        )
        return heatmap

    # ── Payment method breakdown ──────────────────────────────────────────────

    def payment_analysis(self) -> pd.DataFrame:
        df = self.df[self.df["status"] == "completed"]
        result = (
            df.groupby("payment_method", observed=True)
            .agg(
                orders=("transaction_id", "count"),
                revenue=("net_revenue", "sum"),
                avg_ticket=("net_revenue", "mean"),
                avg_discount=("discount_pct", "mean"),
            )
            .round(2)
            .sort_values("revenue", ascending=False)
            .reset_index()
        )
        result["share_pct"] = (result["orders"] / result["orders"].sum() * 100).round(2)
        return result

    # ── Top products (proxy via revenue bucket) ───────────────────────────────

    def top_customers_by_revenue(self, n: int = 20) -> pd.DataFrame:
        df = self.df[self.df["status"] == "completed"]
        result = (
            df.groupby("customer_id")
            .agg(
                orders=("transaction_id", "count"),
                revenue=("net_revenue", "sum"),
                avg_ticket=("net_revenue", "mean"),
                segment=("customer_segment", "first") if "customer_segment" in df.columns else ("transaction_id", "count"),
            )
            .sort_values("revenue", ascending=False)
            .head(n)
            .reset_index()
        )
        return result
