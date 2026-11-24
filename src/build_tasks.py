"""task_events (one row per event) -> tasks table (one row per task) with a failure label.

label = 1 if the task ended with EVICT or FAIL, 0 if FINISH. KILL and LOST are dropped
(ambiguous: usually user or parent job decisions, not infrastructure failure).
"""
import argparse
from pyspark.sql import functions as F
from common import EVENT_SCHEMA, get_spark


def main(a):
    spark = get_spark("burnrate-build", a.mem)
    ev = spark.read.csv(a.events, schema=EVENT_SCHEMA)
    # time 0 = before trace window, 2^63-1 = after it. Both are unusable for runtimes.
    ev = ev.filter((F.col("time") > 0) & (F.col("time") < F.lit(2 ** 62)))

    sub = F.col("event_type") == 0
    sch = F.col("event_type") == 1
    term = F.col("event_type").isin(2, 3, 4, 5, 6)

    g = ev.groupBy("job_id", "task_index").agg(
        F.min(F.when(sub, F.struct("time", "user", "sched_class", "priority",
                                   "cpu_req", "ram_req", "disk_req"))).alias("s"),
        F.max(F.when(sch, F.col("time"))).alias("start_time"),
        F.max(F.when(term, F.struct("time", "event_type"))).alias("e"),
        F.sum(sub.cast("int")).alias("n_submits"),
    ).filter(F.col("s").isNotNull() & F.col("e").isNotNull() & F.col("start_time").isNotNull())

    t = g.select(
        F.concat_ws("-", "job_id", "task_index").alias("task_id"),
        "job_id", "task_index",
        F.col("s.time").alias("submit_time"), "start_time", F.col("e.time").alias("end_time"),
        F.col("e.event_type").alias("end_type"), "n_submits",
        F.col("s.user").alias("user"), F.col("s.sched_class").alias("sched_class"),
        F.col("s.priority").alias("priority"), F.col("s.cpu_req").alias("cpu_req"),
        F.col("s.ram_req").alias("ram_req"), F.col("s.disk_req").alias("disk_req"))

    t = (t.filter(F.col("end_type").isin(2, 3, 4))
         .withColumn("label", F.col("end_type").isin(2, 3).cast("int"))
         .withColumn("fail_kind", F.when(F.col("end_type") == 2, "EVICT")
                     .when(F.col("end_type") == 3, "FAIL").otherwise("FINISH"))
         .withColumn("runtime_sec", (F.col("end_time") - F.col("start_time")) / 1e6)
         .filter(F.col("runtime_sec") > 0))

    t.write.mode("overwrite").parquet(a.out)
    n = t.count()
    pos = t.agg(F.avg("label")).first()[0]
    print(f"tasks: {n:,}  failure/eviction rate: {pos:.2%}")
    t.groupBy("fail_kind").count().show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default="data/raw/*.csv")
    ap.add_argument("--out", default="data/processed/tasks")
    ap.add_argument("--mem", default="4g")
    main(ap.parse_args())
