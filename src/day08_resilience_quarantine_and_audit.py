"""Day 8 Lab: contract alignment, quarantine routing, and pipeline reconciliation audit log."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from pyspark.sql import DataFrame, SparkSession, functions as F
from pyspark.sql.types import (
    BooleanType,
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)


def get_spark_session(app_name: str = "day08-resilience-quarantine-audit") -> SparkSession:
    """Return an active SparkSession in Databricks or create one locally."""
    active = SparkSession.getActiveSession()
    if active is not None:
        return active
    return SparkSession.builder.appName(app_name).getOrCreate()


def resolve_schema_table_name(
    spark: SparkSession,
    schema_name: str,
    table_name: str,
) -> str:
    """Resolve a catalog-qualified table name, falling back to current schema if restricted."""
    active_catalog = spark.sql("SELECT current_catalog()").first()[0]
    active_schema = spark.sql("SELECT current_schema()").first()[0]

    try:
        spark.sql(f"CREATE SCHEMA IF NOT EXISTS {active_catalog}.{schema_name}")
        return f"{active_catalog}.{schema_name}.{table_name}"
    except Exception:
        return f"{active_catalog}.{active_schema}.{schema_name}_{table_name}"


def build_event_schema() -> StructType:
    return StructType([
        StructField("event_id", StringType(), nullable=True),
        StructField("event_type", StringType(), nullable=True),
        StructField("cost_center", StringType(), nullable=True),
        StructField("region", StringType(), nullable=True),
        StructField("event_ts", TimestampType(), nullable=True),
        StructField("ingest_ts", TimestampType(), nullable=True),
    ])


def build_dim_schema() -> StructType:
    return StructType([
        StructField("cost_center", StringType(), nullable=False),
        StructField("business_unit", StringType(), nullable=False),
        StructField("owner_team", StringType(), nullable=False),
    ])


def build_audit_schema() -> StructType:
    return StructType([
        StructField("run_id", StringType(), nullable=False),
        StructField("pipeline_name", StringType(), nullable=False),
        StructField("target_table", StringType(), nullable=False),
        StructField("quarantine_table", StringType(), nullable=False),
        StructField("input_count", IntegerType(), nullable=False),
        StructField("valid_id_count", IntegerType(), nullable=False),
        StructField("enriched_count", IntegerType(), nullable=False),
        StructField("quarantine_count", IntegerType(), nullable=False),
        StructField("quarantine_ratio", DoubleType(), nullable=False),
        StructField("conservation_passed", BooleanType(), nullable=False),
        StructField("max_event_ts", TimestampType(), nullable=True),
        StructField("freshness_lag_hours", DoubleType(), nullable=True),
        StructField("run_status", StringType(), nullable=False),
        StructField("recorded_at_utc", TimestampType(), nullable=False),
    ])


def align_event_contract(df_incoming: DataFrame) -> DataFrame:
    """Align optional columns and cast incoming payloads to the expected Silver contract."""
    cols = set(df_incoming.columns)
    df_aligned = df_incoming

    if "region" not in cols:
        df_aligned = df_aligned.withColumn("region", F.lit(None).cast("string"))
    if "ingest_ts" not in cols:
        df_aligned = df_aligned.withColumn("ingest_ts", F.current_timestamp())

    return df_aligned.select(
        F.col("event_id").cast("string").alias("event_id"),
        F.col("event_type").cast("string").alias("event_type"),
        F.coalesce(F.col("cost_center").cast("string"), F.lit("unassigned")).alias("cost_center"),
        F.col("region").cast("string").alias("region"),
        F.col("event_ts").cast("timestamp").alias("event_ts"),
        F.col("ingest_ts").cast("timestamp").alias("ingest_ts"),
    )


def route_valid_and_quarantine(
    df_aligned: DataFrame,
    df_dim: DataFrame,
    run_id: str,
) -> tuple[DataFrame, DataFrame]:
    """Split aligned events into Silver-ready enriched rows and reason-coded quarantine rows."""
    missing_id_expr = F.col("event_id").isNull() | (F.trim(F.col("event_id")) == "")

    df_valid_id = df_aligned.filter(~missing_id_expr)
    df_bad_id = (
        df_aligned.filter(missing_id_expr)
        .withColumn("quarantine_reason", F.lit("MISSING_EVENT_ID"))
        .withColumn("run_id", F.lit(run_id))
    )

    dim_deduped = (
        df_dim.select("cost_center", "business_unit", "owner_team")
        .dropDuplicates(["cost_center"])
        .hint("broadcast")
    )

    df_enriched = (
        df_valid_id.alias("e")
        .join(dim_deduped.alias("d"), on="cost_center", how="inner")
        .select(
            F.col("e.event_id"),
            F.col("e.event_type"),
            F.col("cost_center"),
            F.col("d.business_unit"),
            F.col("d.owner_team"),
            F.col("e.region"),
            F.col("e.event_ts"),
            F.col("e.ingest_ts"),
        )
    )

    df_unmapped = (
        df_valid_id.join(dim_deduped.select("cost_center"), on="cost_center", how="left_anti")
        .withColumn("quarantine_reason", F.lit("UNMAPPED_COST_CENTER"))
        .withColumn("run_id", F.lit(run_id))
    )

    df_quarantine = df_bad_id.unionByName(df_unmapped, allowMissingColumns=True)
    return df_enriched, df_quarantine


def build_reconciliation_record(
    spark: SparkSession,
    df_aligned: DataFrame,
    df_enriched: DataFrame,
    df_quarantine: DataFrame,
    run_id: str,
    pipeline_name: str,
    target_table: str,
    quarantine_table: str,
    quarantine_alert_threshold: float = 0.05,
) -> DataFrame:
    """Compute conservation, quarantine ratio, and freshness lag as a single-row audit DataFrame."""
    input_count = df_aligned.count()
    valid_id_count = df_aligned.filter(
        F.col("event_id").isNotNull() & (F.trim(F.col("event_id")) != "")
    ).count()
    enriched_count = df_enriched.count()
    quarantine_count = df_quarantine.count()

    conservation_passed = input_count == (enriched_count + quarantine_count)
    quarantine_ratio = (quarantine_count / input_count) if input_count > 0 else 0.0

    max_event_ts = (
        df_aligned.select(F.max("event_ts").alias("max_ts")).first()["max_ts"]
    )
    now_utc = datetime.now(timezone.utc)
    if max_event_ts is not None:
        if max_event_ts.tzinfo is None:
            max_event_ts_utc = max_event_ts.replace(tzinfo=timezone.utc)
        else:
            max_event_ts_utc = max_event_ts.astimezone(timezone.utc)
        freshness_lag_hours = round(
            (now_utc - max_event_ts_utc).total_seconds() / 3600.0, 2
        )
    else:
        freshness_lag_hours = None

    if not conservation_passed:
        run_status = "FAILED_CONSERVATION"
    elif quarantine_ratio > quarantine_alert_threshold:
        run_status = "WARN_HIGH_QUARANTINE"
    else:
        run_status = "HEALTHY"

    record = [(
        run_id,
        pipeline_name,
        target_table,
        quarantine_table,
        int(input_count),
        int(valid_id_count),
        int(enriched_count),
        int(quarantine_count),
        float(round(quarantine_ratio, 4)),
        bool(conservation_passed),
        max_event_ts,
        freshness_lag_hours,
        run_status,
        now_utc.replace(tzinfo=None),
    )]
    return spark.createDataFrame(record, schema=build_audit_schema())


def main() -> None:
    spark = get_spark_session()
    run_id = f"run-{uuid4().hex[:12]}"
    pipeline_name = "silver_cloud_events_resilient"

    silver_table = resolve_schema_table_name(spark, "silver", "cloud_events_enriched")
    quarantine_table = resolve_schema_table_name(spark, "ops", "cloud_events_quarantine")
    audit_table = resolve_schema_table_name(spark, "ops", "pipeline_audit_log")

    dim_rows = [
        ("FIN-DATA-01", "Finance & Risk", "Lakehouse FinOps"),
        ("OPS-PLATFORM-01", "Platform Engineering", "Core Cloud Infra"),
    ]
    df_dim = spark.createDataFrame(dim_rows, schema=build_dim_schema())

    # Simulated batch with:
    # - valid mapped rows (evt-9101, evt-9102)
    # - unmapped cost_center (evt-9103 -> UNMAPPED_COST_CENTER)
    # - missing event_id (None -> MISSING_EVENT_ID)
    raw_rows = [
        (
            "evt-9101",
            "storage.object.created",
            "FIN-DATA-01",
            "eu-west-2",
            datetime(2026, 12, 22, 18, 30, 0, tzinfo=timezone.utc),
            datetime(2026, 12, 22, 18, 30, 4, tzinfo=timezone.utc),
        ),
        (
            "evt-9102",
            "compute.cluster.resized",
            "OPS-PLATFORM-01",
            "eu-west-2",
            datetime(2026, 12, 22, 18, 45, 0, tzinfo=timezone.utc),
            datetime(2026, 12, 22, 18, 45, 2, tzinfo=timezone.utc),
        ),
        (
            "evt-9103",
            "iam.role.assumed",
            "unassigned",
            "eu-west-2",
            datetime(2026, 12, 22, 18, 50, 0, tzinfo=timezone.utc),
            datetime(2026, 12, 22, 18, 50, 1, tzinfo=timezone.utc),
        ),
        (
            None,
            "storage.object.deleted",
            "FIN-DATA-01",
            "eu-west-2",
            datetime(2026, 12, 22, 19, 0, 0, tzinfo=timezone.utc),
            datetime(2026, 12, 22, 19, 0, 1, tzinfo=timezone.utc),
        ),
    ]
    df_incoming = spark.createDataFrame(raw_rows, schema=build_event_schema())

    df_aligned = align_event_contract(df_incoming)
    df_enriched, df_quarantine = route_valid_and_quarantine(df_aligned, df_dim, run_id=run_id)
    df_audit = build_reconciliation_record(
        spark=spark,
        df_aligned=df_aligned,
        df_enriched=df_enriched,
        df_quarantine=df_quarantine,
        run_id=run_id,
        pipeline_name=pipeline_name,
        target_table=silver_table,
        quarantine_table=quarantine_table,
    )

    # Persist enriched Silver, quarantine DLQ, and append-only audit log
    df_enriched.write.format("delta").mode("append").saveAsTable(silver_table)
    df_quarantine.write.format("delta").mode("append").saveAsTable(quarantine_table)
    df_audit.write.format("delta").mode("append").saveAsTable(audit_table)

    print("=== Enriched Silver Rows ===")
    df_enriched.show(truncate=False)

    print("=== Quarantine / Dead-Letter Rows ===")
    df_quarantine.show(truncate=False)

    print("=== Pipeline Audit Log Entry ===")
    spark.table(audit_table).orderBy(F.desc("recorded_at_utc")).show(truncate=False)


if __name__ == "__main__":
    main()
