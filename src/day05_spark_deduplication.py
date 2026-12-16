"""Day 5 Lab: Deterministic event deduplication using PySpark Window functions."""

from __future__ import annotations

from datetime import datetime, timezone

from pyspark.sql import DataFrame, SparkSession, Window, functions as F
from pyspark.sql.types import (
    StringType,
    StructField,
    StructType,
    TimestampType,
)


def get_spark_session(app_name: str = "day05-spark-deduplication") -> SparkSession:
    """Return an active SparkSession in Databricks or create one locally."""
    active = SparkSession.getActiveSession()
    if active is not None:
        return active
    return SparkSession.builder.appName(app_name).getOrCreate()


def build_raw_event_schema() -> StructType:
    """Define an explicit schema for incoming Bronze-layer events with timestamps."""
    return StructType([
        StructField("event_id", StringType(), nullable=False),
        StructField("event_type", StringType(), nullable=True),
        StructField("cost_center", StringType(), nullable=True),
        StructField("event_ts", TimestampType(), nullable=True),
        StructField("ingest_ts", TimestampType(), nullable=True),
    ])


def deduplicate_latest_events(df_raw: DataFrame) -> DataFrame:
    """Keep the single latest record per event_id using deterministic tie-breakers."""
    latest_by_event_win = Window.partitionBy("event_id").orderBy(
        F.col("event_ts").desc_nulls_last(),
        F.col("ingest_ts").desc_nulls_last(),
    )

    return (
        df_raw.withColumn("rn", F.row_number().over(latest_by_event_win))
        .filter(F.col("rn") == 1)
        .drop("rn")
        .orderBy(F.asc("event_id"))
    )


def main() -> None:
    spark = get_spark_session()

    raw_events = [
        # Duplicate pair with identical event_ts: later ingest_ts wins ("FIN-DATA-02")
        (
            "evt-9001",
            "storage.object.created",
            "FIN-DATA-01",
            datetime(2026, 12, 15, 10, 0, 0, tzinfo=timezone.utc),
            datetime(2026, 12, 15, 10, 0, 2, tzinfo=timezone.utc),
        ),
        (
            "evt-9001",
            "storage.object.created",
            "FIN-DATA-02",
            datetime(2026, 12, 15, 10, 0, 0, tzinfo=timezone.utc),
            datetime(2026, 12, 15, 10, 0, 9, tzinfo=timezone.utc),
        ),
        # Out-of-order pair: later event_ts wins ("OPS-PLATFORM-01") even if ingested earlier
        (
            "evt-9002",
            "compute.cluster.resized",
            "unassigned",
            datetime(2026, 12, 15, 10, 1, 0, tzinfo=timezone.utc),
            datetime(2026, 12, 15, 10, 1, 12, tzinfo=timezone.utc),
        ),
        (
            "evt-9002",
            "compute.cluster.resized",
            "OPS-PLATFORM-01",
            datetime(2026, 12, 15, 10, 2, 0, tzinfo=timezone.utc),
            datetime(2026, 12, 15, 10, 2, 1, tzinfo=timezone.utc),
        ),
        # Null event_ts pair: valid timestamp beats null event_ts via desc_nulls_last()
        (
            "evt-9003",
            "iam.role.assumed",
            "unassigned",
            None,
            datetime(2026, 12, 15, 10, 3, 5, tzinfo=timezone.utc),
        ),
        (
            "evt-9003",
            "iam.role.assumed",
            "SEC-IAM-01",
            datetime(2026, 12, 15, 10, 3, 0, tzinfo=timezone.utc),
            datetime(2026, 12, 15, 10, 3, 1, tzinfo=timezone.utc),
        ),
    ]

    schema = build_raw_event_schema()
    df_raw = spark.createDataFrame(raw_events, schema=schema)

    print("=== Raw Events (With Duplicates & Out-of-Order Rows) ===")
    df_raw.show(truncate=False)

    df_deduped = deduplicate_latest_events(df_raw)
    print("=== Deduplicated Events (1 Row per event_id) ===")
    df_deduped.show(truncate=False)


if __name__ == "__main__":
    main()
