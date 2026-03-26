"""
scripts/run_pipeline.py
End-to-end orchestrator:
  1. Generate / load raw data (1M rows)
  2. Run ETL pipeline (clean, transform, memory optimize)
  3. Compute KPIs and analytics
  4. Generate HTML dashboard
  5. Print summary report
"""

import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd

from ingestion.ingestor import DataIngestor, IngestionConfig, SourceType
from processing.etl import ETLPipeline
from analysis.analytics import AnalyticsEngine
from dashboards.dashboard import DashboardBuilder

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pipeline")

PROCESSED_PATH = Path("data/processed/transactions_clean.parquet")


def main(n_rows: int = 1_000_000, force_regen: bool = False):
    t_total = time.perf_counter()

    logger.info("=" * 65)
    logger.info("  DATA PLATFORM — Full Pipeline Run")
    logger.info("=" * 65)

    # ── Step 1: Ingestion ─────────────────────────────────────────────────────
    logger.info("\n[1/4] INGESTION")

    if PROCESSED_PATH.exists() and not force_regen:
        logger.info("Found existing processed data. Loading from disk...")
        df = pd.read_parquet(PROCESSED_PATH)
        logger.info(f"Loaded {len(df):,} rows from {PROCESSED_PATH}")
    else:
        config = IngestionConfig(
            source_type=SourceType.SYNTHETIC,
            n_rows=n_rows,
            chunk_size=200_000,
        )
        ingestor = DataIngestor(config)
        chunks, report = ingestor.ingest()
        logger.info(report.summary())

        # ── Step 2: ETL ───────────────────────────────────────────────────────
        logger.info("\n[2/4] ETL — CLEAN → TRANSFORM → OPTIMIZE")
        pipeline = ETLPipeline(optimize_memory=True)
        df = pipeline.run(chunks, output_path=str(PROCESSED_PATH))

        logger.info("\nETL Stats:")
        logger.info(f"  Rows in:              {pipeline.stats.total_rows_in:,}")
        logger.info(f"  Rows out:             {pipeline.stats.total_rows_out:,}")
        logger.info(f"  Drop rate:            {pipeline.stats.cleaning_report.drop_rate}%")
        logger.info(f"  Duplicates removed:   {pipeline.stats.cleaning_report.duplicates_removed:,}")
        logger.info(f"  Memory reduction:     {pipeline.stats.memory_reduction_pct:.1f}%")
        logger.info(f"  Duration:             {pipeline.stats.total_duration_s:.2f}s")

        if pipeline.stats.cleaning_report.rule_violations:
            logger.info("  Violations per rule:")
            for col, count in pipeline.stats.cleaning_report.rule_violations.items():
                logger.info(f"    {col}: {count:,} rows affected")

    # ── Step 3: Analytics ─────────────────────────────────────────────────────
    logger.info("\n[3/4] ANALYTICS — KPI COMPUTATION")
    engine = AnalyticsEngine(df)

    kpis = engine.compute_kpis()
    logger.info("\nTop-Level KPIs:")
    for k, v in kpis.to_dict().items():
        logger.info(f"  {k:<25} {v}")

    monthly = engine.revenue_over_time(freq="ME", status_filter=["completed", "pending", "refunded"])
    categories = engine.revenue_by_category()
    regions = engine.revenue_by_region()
    channels = engine.channel_performance()
    payments = engine.payment_analysis()
    heatmap = engine.orders_heatmap()

    logger.info(f"\n  Monthly periods:    {len(monthly)}")
    logger.info(f"  Categories:         {len(categories)}")
    logger.info(f"  Regions:            {len(regions)}")
    logger.info(f"  Channels:           {len(channels)}")

    # ── Step 4: Dashboard ─────────────────────────────────────────────────────
    logger.info("\n[4/4] DASHBOARD GENERATION")
    builder = DashboardBuilder(title="Data Platform — E-Commerce Analytics")

    # Rename for dashboard compatibility
    monthly_plot = monthly.rename(columns={"timestamp": "timestamp"})

    (
        builder
        .add_kpi_cards(kpis.to_dict())
        .add_revenue_timeseries(monthly_plot)
        .add_category_chart(categories)
        .add_region_map(regions)
        .add_payment_breakdown(payments)
        .add_heatmap(heatmap)
    )

    dashboard_path = builder.export_html("data/warehouse/dashboard.html")
    logger.info(f"Dashboard: {dashboard_path}")

    # ── Summary ───────────────────────────────────────────────────────────────
    total_elapsed = time.perf_counter() - t_total
    logger.info("\n" + "=" * 65)
    logger.info(f"  Pipeline complete in {total_elapsed:.2f}s")
    logger.info(f"  Output: {PROCESSED_PATH}")
    logger.info(f"  Dashboard: data/warehouse/dashboard.html")
    logger.info("=" * 65)

    return df, kpis, dashboard_path


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
    force = "--force" in sys.argv
    main(n_rows=n, force_regen=force)
