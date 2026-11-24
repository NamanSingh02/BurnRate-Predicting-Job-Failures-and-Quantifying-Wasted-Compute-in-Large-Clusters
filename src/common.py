"""Shared constants and helpers for BurnRate.

Schema follows the Google ClusterData 2011 task_events table (13 columns, no header).
If you use the 2019 trace (BigQuery), export instance_events to the same 13 columns
(see docs/DATA.md) so the rest of the pipeline works unchanged.
"""
from pyspark.sql import SparkSession, types as T

EVENT_NAMES = {0: "SUBMIT", 1: "SCHEDULE", 2: "EVICT", 3: "FAIL",
               4: "FINISH", 5: "KILL", 6: "LOST"}

EVENT_SCHEMA = T.StructType([
    T.StructField("time", T.LongType()),          # microseconds since trace start
    T.StructField("missing_info", T.IntegerType()),
    T.StructField("job_id", T.LongType()),
    T.StructField("task_index", T.IntegerType()),
    T.StructField("machine_id", T.LongType()),
    T.StructField("event_type", T.IntegerType()),
    T.StructField("user", T.StringType()),
    T.StructField("sched_class", T.IntegerType()),
    T.StructField("priority", T.IntegerType()),
    T.StructField("cpu_req", T.DoubleType()),     # normalized to largest machine
    T.StructField("ram_req", T.DoubleType()),     # normalized
    T.StructField("disk_req", T.DoubleType()),    # normalized
    T.StructField("diff_machine", T.IntegerType()),
])

EVENT_COLS = [f.name for f in EVENT_SCHEMA.fields]
EVENT_DDL = ", ".join(f"{f.name} {f.dataType.simpleString()}" for f in EVENT_SCHEMA.fields)

# Features that are known at submit time (no leakage from what happens after).
FEATURES = ["sched_class", "priority", "cpu_req", "ram_req", "disk_req",
            "hour", "ram_per_cpu", "user_fail_rate"]


def get_spark(name="burnrate", mem="4g", shuffle_partitions=8):
    """No .master() on purpose: spark-submit --master yarn works, and plain python runs local[*]."""
    spark = (SparkSession.builder.appName(name)
             .config("spark.driver.memory", mem)
             .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
             .config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark
