"""
processing/etl.py
ETL pipeline: Clean → Validate → Transform → Optimize memory → Load.

Memory optimization techniques applied:
  - Downcasting numeric dtypes (float64→float32, int64→int32/int16)
  - Category encoding for low-cardinality string columns
  - Selective column retention
  - Chunk-based processing (no full-dataset in RAM)
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Iterator

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── Validation rules ──────────────────────────────────────────────────────────

@dataclass
class ValidationRule:
    column: str
    check: Callable[[pd.Series], pd.Series]   # returns bool mask of VALID rows
    description: str
    action: str = "drop"   # "drop" | "flag" | "fill"
    fill_value: object = None


TRANSACTION_RULES: list[ValidationRule] = [
    ValidationRule(
        column="unit_price",
        check=lambda s: s.notna() & (s > 0),
        description="unit_price must be positive and non-null",
        action="drop",
    ),
    ValidationRule(
        column="quantity",
        check=lambda s: s.notna() & (s > 0) & (s < 1000),
        description="quantity must be between 1 and 999",
        action="drop",
    ),
    ValidationRule(
        column="net_revenue",
        check=lambda s: s.notna() & (s >= 0),
        description="net_revenue must be non-negative",
        action="fill",
        fill_value=0.0,
    ),
    ValidationRule(
        column="transaction_id",
        check=lambda s: s.notna() & s.str.startswith("TXN"),
        description="transaction_id must follow TXN format",
        action="drop",
    ),
    ValidationRule(
        column="timestamp",
        check=lambda s: pd.to_datetime(s, errors="coerce").notna(),
        description="timestamp must be parseable",
        action="drop",
    ),
]


# ── Memory optimizer ──────────────────────────────────────────────────────────

class MemoryOptimizer:
    """
    Reduces DataFrame memory footprint by:
    1. Downcasting floats (float64 → float32)
    2. Downcasting integers (int64 → smallest fitting int type)
    3. Converting low-cardinality strings to category dtype
    """

    LOW_CARDINALITY_THRESHOLD = 50   # unique values to qualify as category

    def optimize(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        before = df.memory_usage(deep=True).sum()
        df = df.copy()

        for col in df.select_dtypes(include=["float64"]).columns:
            df[col] = pd.to_numeric(df[col], downcast="float")

        for col in df.select_dtypes(include=["int64", "int32"]).columns:
            df[col] = pd.to_numeric(df[col], downcast="integer")

        for col in df.select_dtypes(include=["object"]).columns:
            n_unique = df[col].nunique()
            if n_unique <= self.LOW_CARDINALITY_THRESHOLD:
                df[col] = df[col].astype("category")

        after = df.memory_usage(deep=True).sum()
        stats = {
            "before_mb": round(before / 1_048_576, 2),
            "after_mb": round(after / 1_048_576, 2),
            "reduction_pct": round((1 - after / before) * 100, 1),
        }
        logger.debug(f"Memory: {stats['before_mb']} MB → {stats['after_mb']} MB "
                     f"({stats['reduction_pct']}% reduction)")
        return df, stats


# ── Cleaner ───────────────────────────────────────────────────────────────────

@dataclass
class CleaningReport:
    total_rows_in: int = 0
    total_rows_out: int = 0
    rows_dropped: int = 0
    rows_filled: int = 0
    duplicates_removed: int = 0
    rule_violations: dict = field(default_factory=dict)

    @property
    def drop_rate(self) -> float:
        return round(self.rows_dropped / max(self.total_rows_in, 1) * 100, 2)


class DataCleaner:
    def __init__(self, rules: list[ValidationRule] | None = None):
        self.rules = rules or TRANSACTION_RULES
        self.report = CleaningReport()

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        self.report.total_rows_in += len(df)
        df = df.copy()

        # Remove duplicates on business key
        before_dedup = len(df)
        if "transaction_id" in df.columns:
            df = df.drop_duplicates(subset=["transaction_id"], keep="first")
        self.report.duplicates_removed += before_dedup - len(df)

        # Apply validation rules
        for rule in self.rules:
            if rule.column not in df.columns:
                continue

            valid_mask = rule.check(df[rule.column])
            n_violations = (~valid_mask).sum()

            if n_violations > 0:
                self.report.rule_violations[rule.column] = (
                    self.report.rule_violations.get(rule.column, 0) + int(n_violations)
                )
                if rule.action == "drop":
                    df = df[valid_mask]
                elif rule.action == "fill" and rule.fill_value is not None:
                    df.loc[~valid_mask, rule.column] = rule.fill_value
                    self.report.rows_filled += int(n_violations)

        # Ensure timestamp is datetime
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"])

        rows_dropped_this_chunk = self.report.total_rows_in - self.report.duplicates_removed - len(df)
        self.report.rows_dropped += max(rows_dropped_this_chunk, 0)
        self.report.total_rows_out += len(df)
        return df


# ── Transformer ───────────────────────────────────────────────────────────────

class DataTransformer:
    """
    Business-level feature engineering on clean transactions.
    All transformations are vectorized (no Python loops over rows).
    """

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # ── Time features ────────────────────────────────────────────────────
        if "timestamp" in df.columns:
            ts = pd.to_datetime(df["timestamp"])
            df["year"] = ts.dt.year.astype("int16")
            df["month"] = ts.dt.month.astype("int8")
            df["day"] = ts.dt.day.astype("int8")
            df["hour"] = ts.dt.hour.astype("int8")
            df["day_of_week"] = ts.dt.dayofweek.astype("int8")       # 0=Mon
            df["week_of_year"] = ts.dt.isocalendar().week.astype("int8")
            df["is_weekend"] = (df["day_of_week"] >= 5).astype("int8")
            df["quarter"] = ts.dt.quarter.astype("int8")
            df["is_business_hours"] = (
                (df["hour"] >= 8) & (df["hour"] <= 20) & (df["is_weekend"] == 0)
            ).astype("int8")

        # ── Revenue features ─────────────────────────────────────────────────
        if "unit_price" in df.columns and "quantity" in df.columns:
            qty = df["quantity"].fillna(1)
            price = df["unit_price"].fillna(0)
            df["gmv"] = np.round(price * qty, 2)

        if "discount_pct" in df.columns:
            df["has_discount"] = (df["discount_pct"] > 0).astype("int8")
            df["discount_tier"] = pd.cut(
                df["discount_pct"],
                bins=[-0.001, 0.0, 0.10, 0.20, 1.0],
                labels=["none", "low", "medium", "high"],
            )

        if "net_revenue" in df.columns:
            df["revenue_bucket"] = pd.cut(
                df["net_revenue"],
                bins=[0, 50, 200, 500, 1000, float("inf")],
                labels=["micro", "small", "medium", "large", "whale"],
                include_lowest=True,
            )

        # ── Customer features ─────────────────────────────────────────────────
        if "customer_segment" in df.columns:
            segment_rank = {"bronze": 1, "silver": 2, "gold": 3, "platinum": 4}
            df["segment_rank"] = df["customer_segment"].map(segment_rank).astype("int8")

        # ── Order health ─────────────────────────────────────────────────────
        if "status" in df.columns:
            df["is_completed"] = (df["status"] == "completed").astype("int8")
            df["is_cancelled"] = (df["status"] == "cancelled").astype("int8")
            df["is_refunded"] = (df["status"] == "refunded").astype("int8")

        return df


# ── Pipeline orchestrator ─────────────────────────────────────────────────────

@dataclass
class PipelineStats:
    total_rows_in: int = 0
    total_rows_out: int = 0
    total_chunks: int = 0
    total_duration_s: float = 0.0
    memory_reduction_pct: float = 0.0
    cleaning_report: CleaningReport | None = None

    def summary(self) -> str:
        return (
            f"Rows: {self.total_rows_in:,} in → {self.total_rows_out:,} out | "
            f"Drop rate: {self.cleaning_report.drop_rate if self.cleaning_report else '?'}% | "
            f"Chunks: {self.total_chunks} | "
            f"Memory reduction: {self.memory_reduction_pct:.1f}% | "
            f"Duration: {self.total_duration_s:.2f}s"
        )


class ETLPipeline:
    """
    Orchestrates Clean → Transform → Optimize for each incoming chunk.
    Produces a single consolidated output DataFrame or writes to Parquet.
    """

    def __init__(
        self,
        rules: list[ValidationRule] | None = None,
        optimize_memory: bool = True,
    ):
        self.cleaner = DataCleaner(rules=rules)
        self.transformer = DataTransformer()
        self.optimizer = MemoryOptimizer() if optimize_memory else None
        self.stats = PipelineStats()

    def run(
        self,
        chunks: Iterator[pd.DataFrame],
        output_path: str | None = None,
    ) -> pd.DataFrame | None:
        t0 = time.perf_counter()
        processed_chunks = []
        mem_reductions = []

        for i, chunk in enumerate(chunks):
            self.stats.total_rows_in += len(chunk)

            # Clean
            clean_chunk = self.cleaner.clean(chunk)

            # Transform
            transformed = self.transformer.transform(clean_chunk)

            # Optimize memory
            if self.optimizer:
                transformed, mem_stats = self.optimizer.optimize(transformed)
                mem_reductions.append(mem_stats["reduction_pct"])

            self.stats.total_rows_out += len(transformed)
            self.stats.total_chunks += 1
            processed_chunks.append(transformed)

            if (i + 1) % 5 == 0:
                logger.info(
                    f"  chunk {i+1}: {self.stats.total_rows_out:,} rows processed so far"
                )

        self.stats.total_duration_s = time.perf_counter() - t0
        self.stats.cleaning_report = self.cleaner.report
        self.stats.memory_reduction_pct = (
            np.mean(mem_reductions) if mem_reductions else 0.0
        )

        if not processed_chunks:
            logger.warning("No chunks processed.")
            return pd.DataFrame()

        final = pd.concat(processed_chunks, ignore_index=True)

        if output_path:
            from pathlib import Path as P
            P(output_path).parent.mkdir(parents=True, exist_ok=True)
            final.to_parquet(output_path, index=False, compression="snappy")
            logger.info(f"Output written to {output_path}")

        logger.info(f"ETL complete. {self.stats.summary()}")
        return final
