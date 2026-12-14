"""Day 4 Lab: Explicit PySpark schemas, nested structs/arrays, coalesce, and groupBy."""

from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession, functions as F
from pyspark.sql.types import (
    ArrayType,
    StringType,
    StructField,
    StructType,
)


def get_spark_session(app_name: str = "day04-spark-schemas") -> SparkSession:
    """Return an active SparkSession in Databricks or create one locally."""
    active = SparkSession.getActiveSession()
    if active is not None:
        return active
    return SparkSession.builder.appName(app_name).getOrCreate()


def build_event_schema() -> StructType:
    """Define an explicit nested schema for raw cloud/lakehouse events."""
    return StructType([
        StructField("event_id", StringType(), nullable=False),
        StructField("event_type", StringType(), nullable=True),
        StructField(
            "metadata",
            StructType([
                StructField(
                    "actor",
                    StructType([
                        StructField("id", StringType(), nullable=True),
                    ]),
                    nullable=True,
                ),
            ]),
            nullable=True,
        ),
        StructField(
            "resources",
            ArrayType(
                StructType([
                    StructField("arn", StringType(), nullable=True),
                    StructField(
                        "tags",
                        StructType([
                            StructField("cost_center", StringType(), nullable=True),
                        ]),
                        nullable=True,
                    ),
                ]),
                containsNull=True,
            ),
            nullable=True,
        ),
    ])


def flatten_events(df_nested: DataFrame) -> DataFrame:
    """Flatten nested structs and safely read the first element of resources."""
    first_resource = F.try_element_at(F.col("resources"), F.lit(1))

    return df_nested.select(
        F.col("event_id"),
        F.col("event_type"),
        F.coalesce(F.col("metadata.actor.id"), F.lit("unknown-actor")).alias("actor_id"),
        first_resource.getField("arn").alias("primary_resource_arn"),
        F.coalesce(
            first_resource.getField("tags").getField("cost_center"),
            F.lit("unassigned"),
        ).alias("cost_center"),
    )


def summarize_by_cost_center(df_flat: DataFrame) -> DataFrame:
    """Aggregate flattened events by cost center."""
    return (
        df_flat.withColumn(
            "cost_center_clean",
            F.coalesce(F.col("cost_center"), F.lit("unassigned")),
        )
        .groupBy("cost_center_clean")
        .agg(
            F.count("*").alias("event_count"),
            F.countDistinct("actor_id").alias("distinct_actors"),
        )
        .orderBy(F.desc("event_count"), F.asc("cost_center_clean"))
    )


def main() -> None:
    spark = get_spark_session()

    sample_events = [
        (
            "evt-9001",
            "storage.object.created",
            {"actor": {"id": "svc-lakehouse-ingest"}},
            [
                {
                    "arn": "arn:aws:s3:::uk-lakehouse-bronze/events/dt=2026-12-11/part-000.parquet",
                    "tags": {"cost_center": "FIN-DATA-01"},
                }
            ],
        ),
        (
            "evt-9002",
            "compute.cluster.resized",
            None,
            [
                {
                    "arn": "arn:aws:emr:eu-west-2:123456789012:cluster/j-3A8K9L2M",
                    "tags": None,
                }
            ],
        ),
        (
            "evt-9003",
            "iam.role.assumed",
            {"actor": None},
            [],
        ),
        (
            "evt-9004",
            "billing.export.completed",
            {"actor": {"id": "svc-finops"}},
            [
                {
                    "arn": "arn:aws:s3:::uk-finops-billing/cur/2026-12.csv.gz",
                    "tags": {"cost_center": "FIN-DATA-01"},
                }
            ],
        ),
    ]

    schema = build_event_schema()
    df_nested = spark.createDataFrame(sample_events, schema=schema)

    print("=== Nested Input Schema ===")
    df_nested.printSchema()

    df_flat = flatten_events(df_nested)
    print("=== Flattened Events ===")
    df_flat.show(truncate=False)

    df_summary = summarize_by_cost_center(df_flat)
    print("=== Cost Center Summary ===")
    df_summary.show(truncate=False)


if __name__ == "__main__":
    main()
