"""
tests/test_platform.py
Unit tests for the ETL pipeline, analytics engine, and memory optimizer.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import pytest

from ingestion.ingestor import SyntheticDataGenerator, IngestionConfig, SourceType, DataIngestor
from processing.etl import DataCleaner, DataTransformer, MemoryOptimizer, ETLPipeline, TRANSACTION_RULES
from analysis.analytics import AnalyticsEngine


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def raw_df():
    gen = SyntheticDataGenerator(n_rows=5_000, seed=99)
    chunks = list(gen.generate(chunk_size=5_000))
    return chunks[0]


@pytest.fixture(scope="module")
def clean_df(raw_df):
    cleaner = DataCleaner()
    return cleaner.clean(raw_df)


@pytest.fixture(scope="module")
def transformed_df(clean_df):
    transformer = DataTransformer()
    return transformer.transform(clean_df)


@pytest.fixture(scope="module")
def analytics_df(transformed_df):
    return transformed_df.copy()


# ── SyntheticDataGenerator ────────────────────────────────────────────────────

class TestSyntheticGenerator:
    def test_generates_correct_row_count(self):
        gen = SyntheticDataGenerator(n_rows=1000, seed=0)
        chunks = list(gen.generate(chunk_size=1000))
        total = sum(len(c) for c in chunks)
        assert total == 1000

    def test_chunk_splitting(self):
        gen = SyntheticDataGenerator(n_rows=1000, seed=0)
        chunks = list(gen.generate(chunk_size=300))
        assert len(chunks) == 4  # 300+300+300+100

    def test_required_columns_present(self, raw_df):
        required = [
            "transaction_id", "customer_id", "product_id", "category",
            "channel", "region", "payment_method", "status",
            "quantity", "unit_price", "net_revenue", "timestamp",
        ]
        for col in required:
            assert col in raw_df.columns, f"Missing column: {col}"

    def test_dirty_data_injected(self, raw_df):
        """~2% of rows should have null unit_price."""
        null_rate = raw_df["unit_price"].isna().mean()
        assert 0.005 < null_rate < 0.05

    def test_transaction_id_format(self, raw_df):
        assert raw_df["transaction_id"].str.startswith("TXN").all()

    def test_status_distribution(self, raw_df):
        statuses = set(raw_df["status"].unique())
        assert statuses <= {"completed", "pending", "cancelled", "refunded", "processing"}


# ── DataCleaner ───────────────────────────────────────────────────────────────

class TestDataCleaner:
    def test_drops_null_unit_price(self, raw_df):
        cleaner = DataCleaner()
        clean = cleaner.clean(raw_df)
        assert clean["unit_price"].isna().sum() == 0

    def test_removes_duplicates(self):
        gen = SyntheticDataGenerator(n_rows=100, seed=1)
        df = next(gen.generate(chunk_size=100))
        df_dup = pd.concat([df, df.head(10)], ignore_index=True)
        cleaner = DataCleaner()
        clean = cleaner.clean(df_dup)
        assert clean["transaction_id"].nunique() == len(clean)

    def test_report_tracks_violations(self, raw_df):
        cleaner = DataCleaner()
        cleaner.clean(raw_df)
        assert "unit_price" in cleaner.report.rule_violations

    def test_output_rows_less_than_input(self, raw_df, clean_df):
        assert len(clean_df) < len(raw_df)

    def test_timestamp_is_datetime(self, clean_df):
        assert pd.api.types.is_datetime64_any_dtype(clean_df["timestamp"])


# ── DataTransformer ───────────────────────────────────────────────────────────

class TestDataTransformer:
    def test_time_features_created(self, transformed_df):
        for col in ["year", "month", "day", "hour", "day_of_week", "is_weekend"]:
            assert col in transformed_df.columns, f"Missing: {col}"

    def test_revenue_features_created(self, transformed_df):
        for col in ["gmv", "has_discount", "discount_tier", "revenue_bucket"]:
            assert col in transformed_df.columns, f"Missing: {col}"

    def test_is_weekend_values(self, transformed_df):
        assert set(transformed_df["is_weekend"].unique()).issubset({0, 1})

    def test_segment_rank_range(self, transformed_df):
        if "segment_rank" in transformed_df.columns:
            assert transformed_df["segment_rank"].between(1, 4).all()

    def test_no_nulls_in_time_features(self, transformed_df):
        for col in ["year", "month", "day", "hour"]:
            assert transformed_df[col].isna().sum() == 0


# ── MemoryOptimizer ───────────────────────────────────────────────────────────

class TestMemoryOptimizer:
    def test_reduces_memory(self, transformed_df):
        optimizer = MemoryOptimizer()
        optimized, stats = optimizer.optimize(transformed_df)
        assert stats["after_mb"] <= stats["before_mb"]

    def test_low_cardinality_becomes_category(self, transformed_df):
        optimizer = MemoryOptimizer()
        optimized, _ = optimizer.optimize(transformed_df)
        cat_cols = optimized.select_dtypes("category").columns.tolist()
        assert len(cat_cols) > 0

    def test_float64_downcast(self, raw_df):
        df = raw_df[["unit_price", "net_revenue"]].dropna().copy()
        optimizer = MemoryOptimizer()
        optimized, stats = optimizer.optimize(df)
        assert optimized["unit_price"].dtype != np.float64 or stats["reduction_pct"] >= 0

    def test_row_count_preserved(self, transformed_df):
        optimizer = MemoryOptimizer()
        optimized, _ = optimizer.optimize(transformed_df)
        assert len(optimized) == len(transformed_df)


# ── ETLPipeline ───────────────────────────────────────────────────────────────

class TestETLPipeline:
    def test_full_pipeline_returns_dataframe(self):
        gen = SyntheticDataGenerator(n_rows=2000, seed=42)
        chunks = gen.generate(chunk_size=500)
        pipeline = ETLPipeline(optimize_memory=True)
        result = pipeline.run(chunks)
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0

    def test_stats_populated(self):
        gen = SyntheticDataGenerator(n_rows=1000, seed=7)
        chunks = gen.generate(chunk_size=1000)
        pipeline = ETLPipeline()
        pipeline.run(chunks)
        assert pipeline.stats.total_rows_in == 1000
        assert pipeline.stats.total_chunks >= 1
        assert pipeline.stats.total_duration_s > 0


# ── AnalyticsEngine ───────────────────────────────────────────────────────────

class TestAnalyticsEngine:
    def test_compute_kpis_all_fields(self, analytics_df):
        engine = AnalyticsEngine(analytics_df)
        kpis = engine.compute_kpis()
        assert kpis.total_orders > 0
        assert kpis.unique_customers > 0
        assert 0 <= kpis.conversion_rate <= 1
        assert 0 <= kpis.cancellation_rate <= 1

    def test_revenue_over_time_has_required_cols(self, analytics_df):
        engine = AnalyticsEngine(analytics_df)
        result = engine.revenue_over_time(freq="ME")
        for col in ["revenue", "orders", "avg_order"]:
            assert col in result.columns

    def test_category_revenue_sorted_desc(self, analytics_df):
        engine = AnalyticsEngine(analytics_df)
        result = engine.revenue_by_category()
        revenues = result["revenue"].tolist()
        assert revenues == sorted(revenues, reverse=True)

    def test_region_analysis_returns_all_regions(self, analytics_df):
        engine = AnalyticsEngine(analytics_df)
        result = engine.revenue_by_region()
        assert len(result) > 0

    def test_heatmap_day_hour_grid(self, analytics_df):
        engine = AnalyticsEngine(analytics_df)
        heatmap = engine.orders_heatmap()
        assert "day_of_week" in heatmap.columns
        assert "hour" in heatmap.columns
        assert heatmap["day_of_week"].between(0, 6).all()
        assert heatmap["hour"].between(0, 23).all()

    def test_missing_column_raises(self):
        bad_df = pd.DataFrame({"col_a": [1, 2, 3]})
        with pytest.raises(ValueError):
            AnalyticsEngine(bad_df)
