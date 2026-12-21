"""Day 7 Lab: Gold daily cost-center aggregation, grain checks, and idempotent partition overwrite."""

from __future__ import annotations

from datetime import datetime, timezone

from pyspark.sql import DataFrame, SparkSession, functions as F
from pyspark.sql.types import (
    StringType,
    StructField,
    StructType,
    TimestampType,
)


def get_spark_session(app_name: str = "day07-gold-aggregations") -> SparkSession:
    """Return an active SparkSession in Databricks or create one locally."""
    active = SparkSession.getActiveSession()
    if active is not None:
        return active
    return SparkSession.builder.appName(app_name).getOrCreate()


def resolve_gold_table_name(spark: SparkSession, table_name: str = "gold_daily_cost_center_metrics") -> str:
    """Resolve a catalog-qualified table name inside the active catalog/schema."""
    active_catalog = spark.sql("SELECT current_catalog()").first()[0]
    active_schema = spark.sql("SELECT current_schema()").first()[0]

    try:
        spark.sql(f"CREATE SCHEMA IF NOT EXISTS {active_catalog}.gold")
        return f"{active_catalog}.gold.{table_name}"
    except Exception:
        return f"{active_catalog}.{active_schema}.{table_name}"


def build_enriched_silver_schema() -> StructType:
    return StructType([
        StructField("event_id", StringType(), nullable=False),
        StructField("event_type", StringType(), nullable=True),
        StructField("cost_center", StringType(), nullable=True),
        StructField("business_unit", StringType(), nullable=False),
        StructField("owner_team", StringType(), nullable=False),
        StructField("event_ts", TimestampType(), nullable=True),
        StructField("ingest_ts", TimestampType(), nullable=True),
    ])


def build_gold_daily_cost_center_metrics(df_silver_enriched: DataFrame) -> DataFrame:
    """Aggregate enriched Silver events to (event_date, cost_center, business_unit, owner_team)."""
    return (
        df_silver_enriched.withColumn("event_date", F.to_date(F.col("event_ts")))
        .filter(F.col("event_date").isNotNull())
        .groupBy("event_date", "cost_center", "business_unit", "owner_team")
        .agg(
            F.countDistinct("event_id").alias("unique_events"),
            F.count("*").alias("row_count"),
            F.max("event_ts").alias("latest_event_ts"),
            F.max("ingest_ts").alias("latest_ingest_ts"),
        )
    )


def assert_no_grain_drift(df_gold: DataFrame) -> None:
    """Raise if any group shows duplicate rows per event_id relative to countDistinct."""
    drifted = df_gold.filter(F.col("row_count") != F.col("unique_events"))
    drift_count = drifted.count()
    if drift_count > 0:
        drifted.show(truncate=False)
        raise ValueError(f"Grain drift detected in {drift_count} Gold group(s).")


def build_replace_where_predicate(df_gold: DataFrame) -> str:
    """Build a SQL date predicate covering only the affected event_date partitions."""
    dates = [
        row["event_date"].isoformat()
        for row in df_gold.select("event_date").distinct().orderBy("event_date").collect()
        if row["event_date"] is not None
    ]
    if not dates:
        raise ValueError("No non-null event_date partitions found to overwrite.")
    quoted = ", ".join(f"DATE '{d}'" for d in dates)
    return f"event_date IN ({quoted})"


def write_gold_partitions_idempotently(
    df_gold: DataFrame,
    gold_table: str,
    partition_col: str = "event_date",
) -> None:
    """Overwrite only the affected event_date partitions in a Delta Gold table."""
    predicate = build_replace_where_predicate(df_gold)
    (
        df_gold.write.format("delta")
        .mode("overwrite")
        .partitionBy(partition_col)
        .option("replaceWhere", predicate)
        .saveAsTable(gold_table)
    )


def main() -> None:
    spark = get_spark_session()
    gold_table = resolve_gold_table_name(spark)

    silver_rows = [
        (
            "evt-9001",
            "storage.object.updated",
            "FIN-DATA-01",
            "Finance & Risk",
            "Lakehouse FinOps",
            datetime(2026, 12, 18, 10, 10, 0, tzinfo=timezone.utc),
            datetime(2026, 12, 18, 10, 10, 2, tzinfo=timezone.utc),
        ),
        (
            "evt-9002",
            "compute.cluster.resized",
            "OPS-PLATFORM-01",
            "Platform Engineering",
            "Core Cloud Infra",
            datetime(2026, 12, 18, 10, 5, 0, tzinfo=timezone.utc),
            datetime(2026, 12, 18, 10, 5, 5, tzinfo=timezone.utc),
        ),
        (
            "evt-9004",
            "iam.role.assumed",
            "FIN-DATA-01",
            "Finance & Risk",
            "Lakehouse FinOps",
            datetime(2026, 12, 19, 9, 0, 0, tzinfo=timezone.utc),
            datetime(2026, 12, 19, 9, 0, 1, tzinfo=timezone.utc),
        ),
    ]
    df_silver = spark.createDataFrame(silver_rows, schema=build_enriched_silver_schema())

    df_gold = build_gold_daily_cost_center_metrics(df_silver)
    assert_no_grain_drift(df_gold)

    # First write: seeds 2026-12-18 and 2026-12-19
    write_gold_partitions_idempotently(df_gold, gold_table)

    # Replay / late-correction batch: only touches 2026-12-18; 2026-12-19 remains intact
    correction_rows = [
        (
            "evt-9001",
            "storage.object.updated",
            "FIN-DATA-01",
            "Finance & Risk",
            "Lakehouse FinOps",
            datetime(2026, 12, 18, 10, 10, 0, tzinfo=timezone.utc),
            datetime(2026, 12, 18, 10, 15, 0, tzinfo=timezone.utc),
        ),
        (
            "evt-9005",
            "storage.object.created",
            "FIN-DATA-01",
            "Finance & Risk",
            "Lakehouse FinOps",
            datetime(2026, 12, 18, 11, 0, 0, tzinfo=timezone.utc),
            datetime(2026, 12, 18, 11, 0, 2, tzinfo=timezone.utc),
        ),
    ]
    df_correction = spark.createDataFrame(correction_rows, schema=build_enriched_silver_schema())
    df_gold_correction = build_gold_daily_cost_center_metrics(df_correction)
    assert_no_grain_drift(df_gold_correction)
    write_gold_partitions_idempotently(df_gold_correction, gold_table)

    print(f"=== Gold Table: {gold_table} ===")
    spark.table(gold_table).orderBy("event_date", "cost_center").show(truncate=False)


if __name__ == "__main__":
    main()
