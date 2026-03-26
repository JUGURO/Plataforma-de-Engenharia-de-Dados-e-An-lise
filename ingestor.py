"""
ingestion/ingestor.py
Multi-source data ingestion layer.
Supports CSV, Parquet, JSON, simulated DB connections, and streaming chunks.
Designed for datasets with 1M+ records — reads in configurable chunks to avoid OOM.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Generator, Iterator

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# ── Schema definitions ────────────────────────────────────────────────────────

class SourceType(str, Enum):
    CSV = "csv"
    PARQUET = "parquet"
    JSON = "json"
    SYNTHETIC = "synthetic"


@dataclass
class IngestionConfig:
    source_type: SourceType
    source_path: str | None = None
    chunk_size: int = 100_000          # rows per chunk
    n_rows: int | None = None          # limit rows (None = all)
    encoding: str = "utf-8"
    delimiter: str = ","
    dtype_map: dict = field(default_factory=dict)


@dataclass
class IngestionReport:
    source: str
    rows_ingested: int
    chunks_processed: int
    bytes_read: int
    duration_seconds: float
    schema: dict
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"Source: {self.source} | Rows: {self.rows_ingested:,} | "
            f"Chunks: {self.chunks_processed} | "
            f"Size: {self.bytes_read / 1_048_576:.1f} MB | "
            f"Duration: {self.duration_seconds:.2f}s | "
            f"Throughput: {self.rows_ingested / max(self.duration_seconds, 0.001):,.0f} rows/s"
        )


# ── Synthetic data generator ──────────────────────────────────────────────────

class SyntheticDataGenerator:
    """
    Generates a realistic e-commerce transactions dataset.
    Simulates 1M+ rows with controlled distributions for
    testing the full ETL pipeline end-to-end.
    """

    PRODUCT_CATEGORIES = [
        "Electronics", "Fashion", "Home & Garden", "Sports", "Beauty",
        "Books", "Toys", "Food & Beverage", "Automotive", "Health",
    ]
    PAYMENT_METHODS = ["credit_card", "debit_card", "pix", "boleto", "wallet"]
    CHANNELS = ["mobile_app", "web", "marketplace", "in_store"]
    REGIONS = ["SP", "RJ", "MG", "RS", "PR", "BA", "SC", "GO", "PE", "CE"]
    STATUS = ["completed", "pending", "cancelled", "refunded", "processing"]
    STATUS_WEIGHTS = [0.72, 0.10, 0.09, 0.05, 0.04]

    def __init__(self, n_rows: int = 1_000_000, seed: int = 42):
        self.n_rows = n_rows
        self.rng = np.random.default_rng(seed)

    def generate(self, chunk_size: int = 200_000) -> Generator[pd.DataFrame, None, None]:
        """Yields chunks to avoid loading the full dataset into memory at once."""
        logger.info(f"Generating {self.n_rows:,} synthetic transaction rows in chunks of {chunk_size:,}...")
        produced = 0
        chunk_idx = 0

        while produced < self.n_rows:
            size = min(chunk_size, self.n_rows - produced)
            yield self._generate_chunk(size, offset=produced)
            produced += size
            chunk_idx += 1
            logger.debug(f"Generated chunk {chunk_idx}: {produced:,}/{self.n_rows:,} rows")

    def _generate_chunk(self, size: int, offset: int = 0) -> pd.DataFrame:
        base_date = pd.Timestamp("2022-01-01")
        timestamps = base_date + pd.to_timedelta(
            self.rng.integers(0, 730 * 24 * 3600, size), unit="s"
        )

        # Simulate seasonal price spikes
        month = timestamps.month
        seasonal_factor = np.where(month.isin([11, 12]), 1.35, 1.0)  # Black Friday / Christmas

        base_price = self.rng.lognormal(mean=3.5, sigma=1.2, size=size)
        quantity = self.rng.choice([1, 2, 3, 4, 5], size=size, p=[0.55, 0.25, 0.12, 0.05, 0.03])
        unit_price = np.round(base_price * seasonal_factor, 2)
        discount_pct = self.rng.choice(
            [0.0, 0.05, 0.10, 0.15, 0.20, 0.30],
            size=size,
            p=[0.50, 0.15, 0.15, 0.10, 0.07, 0.03],
        )

        gmv = unit_price * quantity
        discount_amount = np.round(gmv * discount_pct, 2)
        net_revenue = np.round(gmv - discount_amount, 2)

        # Inject realistic dirty data (~2%)
        dirty_mask = self.rng.random(size) < 0.02
        unit_price[dirty_mask] = np.nan
        dirty_qty = self.rng.random(size) < 0.01
        quantity = quantity.astype(float)
        quantity[dirty_qty] = np.nan

        return pd.DataFrame({
            "transaction_id": [
                f"TXN{offset + i:09d}" for i in range(size)
            ],
            "customer_id": [
                f"CUST{self.rng.integers(1, 250_001):07d}" for _ in range(size)
            ],
            "product_id": [
                f"PROD{self.rng.integers(1, 50_001):06d}" for _ in range(size)
            ],
            "category": self.rng.choice(self.PRODUCT_CATEGORIES, size),
            "channel": self.rng.choice(self.CHANNELS, size, p=[0.45, 0.35, 0.15, 0.05]),
            "region": self.rng.choice(self.REGIONS, size),
            "payment_method": self.rng.choice(self.PAYMENT_METHODS, size, p=[0.35, 0.20, 0.28, 0.10, 0.07]),
            "status": self.rng.choice(self.STATUS, size, p=self.STATUS_WEIGHTS),
            "quantity": quantity,
            "unit_price": unit_price,
            "discount_pct": discount_pct,
            "discount_amount": discount_amount,
            "net_revenue": net_revenue,
            "timestamp": timestamps,
            "is_first_purchase": self.rng.choice([True, False], size, p=[0.15, 0.85]),
            "customer_segment": self.rng.choice(
                ["bronze", "silver", "gold", "platinum"],
                size,
                p=[0.50, 0.30, 0.15, 0.05],
            ),
        })

    def generate_and_save(self, path: Path, chunk_size: int = 200_000) -> Path:
        path = Path(path)
        frames = []
        for chunk in self.generate(chunk_size=chunk_size):
            frames.append(chunk)

        df = pd.concat(frames, ignore_index=True)
        df.to_parquet(path, index=False, compression="snappy")
        logger.info(f"Dataset saved to {path} ({path.stat().st_size / 1_048_576:.1f} MB)")
        return path


# ── Ingestor ──────────────────────────────────────────────────────────────────

class DataIngestor:
    """
    Reads data from various sources in chunks, validates schema,
    and streams to the processing layer.
    """

    def __init__(self, config: IngestionConfig):
        self.config = config

    def ingest(self) -> tuple[Iterator[pd.DataFrame], IngestionReport]:
        t0 = time.perf_counter()
        cfg = self.config

        if cfg.source_type == SourceType.SYNTHETIC:
            return self._ingest_synthetic(t0)
        elif cfg.source_type == SourceType.PARQUET:
            return self._ingest_parquet(t0)
        elif cfg.source_type == SourceType.CSV:
            return self._ingest_csv(t0)
        else:
            raise NotImplementedError(f"Source type '{cfg.source_type}' not implemented.")

    def _ingest_parquet(self, t0: float):
        import pyarrow.parquet as pq

        path = Path(self.config.source_path)
        pf = pq.ParquetFile(path)
        total_rows = pf.metadata.num_rows
        schema = {col: str(pf.schema_arrow.field(col).type) for col in pf.schema_arrow.names}

        def _iter():
            for batch in pf.iter_batches(batch_size=self.config.chunk_size):
                yield batch.to_pandas()

        report = IngestionReport(
            source=str(path),
            rows_ingested=total_rows,
            chunks_processed=pf.metadata.num_row_groups,
            bytes_read=path.stat().st_size,
            duration_seconds=time.perf_counter() - t0,
            schema=schema,
        )
        return _iter(), report

    def _ingest_csv(self, t0: float):
        path = Path(self.config.source_path)
        chunks = pd.read_csv(
            path,
            chunksize=self.config.chunk_size,
            dtype=self.config.dtype_map or None,
            encoding=self.config.encoding,
            sep=self.config.delimiter,
            nrows=self.config.n_rows,
        )
        first_chunk = next(iter(chunks))
        schema = {col: str(dt) for col, dt in first_chunk.dtypes.items()}

        def _iter():
            yield first_chunk
            yield from chunks

        report = IngestionReport(
            source=str(path),
            rows_ingested=-1,  # unknown until fully consumed
            chunks_processed=-1,
            bytes_read=path.stat().st_size if path.exists() else 0,
            duration_seconds=time.perf_counter() - t0,
            schema=schema,
        )
        return _iter(), report

    def _ingest_synthetic(self, t0: float):
        n = self.config.n_rows or 1_000_000
        gen = SyntheticDataGenerator(n_rows=n)
        chunks = list(gen.generate(chunk_size=self.config.chunk_size))
        schema = {col: str(dt) for col, dt in chunks[0].dtypes.items()}

        report = IngestionReport(
            source="synthetic:transactions",
            rows_ingested=n,
            chunks_processed=len(chunks),
            bytes_read=sum(c.memory_usage(deep=True).sum() for c in chunks),
            duration_seconds=time.perf_counter() - t0,
            schema=schema,
        )
        return iter(chunks), report
