"""
scripts/benchmark_memory.py
Demonstrates memory optimization impact — before vs after dtype downcasting.
Useful for showcasing the platform's performance optimization capabilities.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import time
import logging

from ingestion.ingestor import SyntheticDataGenerator
from processing.etl import MemoryOptimizer, DataTransformer, DataCleaner

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger("benchmark")


def benchmark(n_rows: int = 500_000):
    logger.info(f"Generating {n_rows:,} rows for benchmarking...")
    gen = SyntheticDataGenerator(n_rows=n_rows, seed=0)
    chunks = list(gen.generate(chunk_size=n_rows))
    raw = chunks[0]

    # ── Memory: before ────────────────────────────────────────────────────────
    mem_before = raw.memory_usage(deep=True).sum() / 1_048_576
    logger.info(f"\nBefore optimization:")
    logger.info(f"  Shape:      {raw.shape}")
    logger.info(f"  Memory:     {mem_before:.2f} MB")
    logger.info(f"  dtypes:\n{raw.dtypes.value_counts().to_string()}")

    # ── Clean + Transform ─────────────────────────────────────────────────────
    cleaner = DataCleaner()
    transformer = DataTransformer()
    optimizer = MemoryOptimizer()

    t0 = time.perf_counter()
    clean = cleaner.clean(raw)
    transformed = transformer.transform(clean)
    optimized, stats = optimizer.optimize(transformed)
    elapsed = (time.perf_counter() - t0) * 1000

    mem_after = optimized.memory_usage(deep=True).sum() / 1_048_576

    logger.info(f"\nAfter optimization:")
    logger.info(f"  Shape:      {optimized.shape}")
    logger.info(f"  Memory:     {mem_after:.2f} MB")
    logger.info(f"  Reduction:  {stats['reduction_pct']}%")
    logger.info(f"  Columns:    {len(raw.columns)} → {len(optimized.columns)}")
    logger.info(f"  Time:       {elapsed:.1f}ms")
    logger.info(f"  dtypes:\n{optimized.dtypes.value_counts().to_string()}")

    # ── Per-column breakdown ──────────────────────────────────────────────────
    logger.info("\nPer-column memory (top 10):")
    col_mem = (
        pd.DataFrame({
            "dtype": optimized.dtypes,
            "memory_kb": optimized.memory_usage(deep=True).drop("Index") / 1024,
        })
        .sort_values("memory_kb", ascending=False)
        .head(10)
    )
    logger.info(col_mem.to_string())

    # ── Throughput ────────────────────────────────────────────────────────────
    throughput = n_rows / (elapsed / 1000)
    logger.info(f"\nThroughput: {throughput:,.0f} rows/second")

    return {
        "n_rows": n_rows,
        "mem_before_mb": round(mem_before, 2),
        "mem_after_mb": round(mem_after, 2),
        "reduction_pct": stats["reduction_pct"],
        "processing_ms": round(elapsed, 1),
        "throughput_rows_per_sec": round(throughput),
    }


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 500_000
    results = benchmark(n)
    print("\n=== Benchmark Summary ===")
    for k, v in results.items():
        print(f"  {k}: {v:,}" if isinstance(v, int) else f"  {k}: {v}")
