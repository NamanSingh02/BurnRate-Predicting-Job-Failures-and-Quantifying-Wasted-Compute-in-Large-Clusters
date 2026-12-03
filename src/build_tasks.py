"""task_events (one row per event) -> tasks table (one row per task) with a failure label.

label = 1 if the task ended with EVICT or FAIL, 0 if FINISH. KILL and LOST are dropped
(ambiguous: usually user or parent job decisions, not infrastructure failure).
"""
import argparse, time
from pyspark.sql import functions as F
from common import EVENT_SCHEMA, get_spark, record_step, run_paths, write_json

AFTER_END = 2 ** 62   # the trace uses 2^63-1 for "after the trace window"


def main(a):
    t0 = time.time()
    p = run_paths(a.run)
    record_step(a.run, "build_tasks", a)
    spark = get_spark("burnrate-build", a.mem)
    raw = spark.read.csv(a.events, schema=EVENT_SCHEMA)

    ev_stats = raw.agg(F.count("*").alias("events_total"),
                       F.sum((F.col("time") == 0).cast("int")).alias("events_time0"),
                       F.sum((F.col("time") >= F.lit(AFTER_END)).cast("int")).alias("events_after_end"),
                       F.min(F.when(F.col("time") > 0, F.col("time"))).alias("t_min"),
                       F.max(F.when(F.col("time") < F.lit(AFTER_END), F.col("time"))).alias("t_max")).first()
    by_type = {str(r.event_type): r["count"] for r in raw.groupBy("event_type").count().collect()}

    # time 0 = before trace window, 2^63-1 = after it. Both are unusable for runtimes.
    ev = raw.filter((F.col("time") > 0) & (F.col("time") < F.lit(AFTER_END)))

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

    t.write.mode("overwrite").parquet(p["tasks"])
    t = spark.read.parquet(p["tasks"])
    n = t.count()
    kinds = {r.fail_kind: r["count"] for r in t.groupBy("fail_kind").count().collect()}
    pos = sum(v for k, v in kinds.items() if k != "FINISH")

    summary = {"events_total": ev_stats.events_total, "events_by_type": by_type,
               "events_time0": ev_stats.events_time0, "events_after_end": ev_stats.events_after_end,
               "window_hours": (ev_stats.t_max - ev_stats.t_min) / 3.6e9,
               "tasks": n, "label_counts": kinds, "label_rate": pos / n,
               "build_seconds": round(time.time() - t0, 1)}
    write_json(summary, p["data_summary"])
    print(f"tasks: {n:,}  failure/eviction rate: {pos / n:.2%}  labels: {kinds}")
    print(f"events: {ev_stats.events_total:,}  window: {summary['window_hours']:.1f} h  "
          f"build: {summary['build_seconds']} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--events", default="data/raw/*.csv")
    ap.add_argument("--mem", default="4g")
    main(ap.parse_args())
