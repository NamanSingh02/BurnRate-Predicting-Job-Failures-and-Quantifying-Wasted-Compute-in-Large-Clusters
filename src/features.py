from pyspark.sql import functions as F


def add_submit_features(df):
    """Adds submit-time features. Expects submit_time, cpu_req, ram_req, disk_req columns."""
    df = df.fillna({"cpu_req": 0.0, "ram_req": 0.0, "disk_req": 0.0,
                    "sched_class": 0, "priority": 0})
    return (df
            .withColumn("hour", (F.floor(F.col("submit_time") / F.lit(3.6e9)) % 24).cast("int"))
            .withColumn("ram_per_cpu", F.col("ram_req") / (F.col("cpu_req") + F.lit(1e-4))))
