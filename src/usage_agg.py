"""Measured CPU usage per task, from the trace's task_usage table (Spark).

task_usage has one row per task per measurement window (usually 5 minutes):
  column 1 start time, 2 end time (microseconds), 3 job ID, 4 task index,
  column 6 CPU rate = mean CPU used in that window, in the same normalized units as the CPU request
  (1.0 = the largest machine's cores).

Each window is assigned to the attempt (from build_tasks.py) whose [start, end) contains the window's
midpoint. Per task we then sum:
  usage_cpu_sec          measured CPU-seconds over all attempts (normalized; x cores_per_unit = core-seconds)
  usage_seconds          seconds of measurement windows over all attempts
  usage_wasted_cpu_sec   the same, only for attempts that ended in a "bad" way (EVICT/FAIL, + KILL with --include_kill)
  usage_wasted_seconds
cost.py turns these into a measured mean CPU rate per task (cpu_sec / seconds) and uses it in place of the
requested CPU; tasks without measurements keep the requested CPU.

  python src/usage_agg.py --run <run> --usage "data/raw/real/task_usage/*.csv.gz"
The usage parts must cover the same hours as the task_events parts (both are split by time).
"""
import argparse, json, time
from pyspark.sql import functions as F, types as T
from common import get_spark, record_step, run_paths, write_json

USAGE_SCHEMA = T.StructType(
    [T.StructField(n, t) for n, t in [
        ("start", T.LongType()), ("end", T.LongType()), ("job_id", T.LongType()), ("task_index", T.IntegerType()),
        ("machine_id", T.LongType()), ("cpu_rate", T.DoubleType())]] +
    [T.StructField(f"c{i}", T.StringType()) for i in range(7, 21)])     # other 14 columns, unused
EVICT, FAIL, KILL = 2, 3, 5


def main(a):
    t0 = time.time()
    P = run_paths(a.run)
    record_step(a.run, "usage_agg", a)
    ds = json.load(open(P["data_summary"]))
    bad_types = [EVICT, FAIL] + ([KILL] if ds.get("include_kill") else [])
    spark = get_spark("burnrate-usage", a.mem)

    u = spark.read.csv(a.usage, schema=USAGE_SCHEMA).select("start", "end", "job_id", "task_index", "cpu_rate")
    u = u.filter(F.col("cpu_rate").isNotNull() & (F.col("end") > F.col("start")))
    att = spark.read.parquet(P["attempts"])
    tasks = spark.read.parquet(P["tasks"]).select("task_id", "job_id", "task_index", "cpu_req", "total_runtime_sec",
                                                  "wasted_runtime_sec")

    key = ["job_id", "task_index"]
    w = (u.withColumn("mid", (F.col("start") + F.col("end")) / 2)
          .withColumn("win_sec", (F.col("end") - F.col("start")) / 1e6)
          .withColumn("cpu_sec", F.col("cpu_rate") * F.col("win_sec")))
    m = (w.join(att.select(*key, F.col("start").alias("a_start"), F.col("end").alias("a_end"), "end_type"), key)
          .filter((F.col("mid") >= F.col("a_start")) & (F.col("mid") < F.col("a_end"))))
    bad = F.col("end_type").isin(bad_types)
    per_task = m.groupBy(*key).agg(
        F.sum("cpu_sec").alias("usage_cpu_sec"), F.sum("win_sec").alias("usage_seconds"),
        F.sum(F.when(bad, F.col("cpu_sec")).otherwise(0.0)).alias("usage_wasted_cpu_sec"),
        F.sum(F.when(bad, F.col("win_sec")).otherwise(0.0)).alias("usage_wasted_seconds"),
        F.count("*").alias("usage_windows"))
    out = tasks.join(per_task, key, "inner").select("task_id", *key, "usage_cpu_sec", "usage_seconds",
                                                    "usage_wasted_cpu_sec", "usage_wasted_seconds", "usage_windows")
    out.write.mode("overwrite").parquet(P["usage"])

    # Coverage and sanity numbers.
    out = spark.read.parquet(P["usage"])
    rows_read, rows_matched = u.count(), m.count()
    j = tasks.join(out, ["task_id", *key], "left")
    s = j.agg(F.count("*").alias("tasks"), F.count("usage_cpu_sec").alias("tasks_with_usage"),
              F.sum("total_runtime_sec").alias("rt"), F.sum("usage_seconds").alias("measured"),
              F.sum("wasted_runtime_sec").alias("wrt"), F.sum("usage_wasted_seconds").alias("wmeasured"),
              F.sum(F.when(F.col("wasted_runtime_sec") > 0, 1).otherwise(0)).alias("tasks_with_waste"),
              F.sum(F.when((F.col("wasted_runtime_sec") > 0) & (F.col("usage_wasted_seconds") > 0), 1)
                    .otherwise(0)).alias("waste_tasks_with_usage"),
              # measured vs requested CPU over the same measured seconds
              F.sum(F.when(F.col("cpu_req").isNotNull(), F.col("usage_cpu_sec"))).alias("cpu_actual"),
              F.sum(F.col("cpu_req") * F.col("usage_seconds")).alias("cpu_requested")).first()
    summary = {"usage_files": a.usage, "usage_rows_read": rows_read,
               "usage_rows_matched_to_attempts": rows_matched,
               "bad_types_for_waste": bad_types,
               "tasks": s.tasks, "tasks_with_usage": s.tasks_with_usage,
               "share_tasks_with_usage": s.tasks_with_usage / s.tasks,
               "share_runtime_measured": (s.measured or 0) / s.rt if s.rt else None,
               "tasks_with_waste": s.tasks_with_waste, "waste_tasks_with_usage": s.waste_tasks_with_usage,
               "share_wasted_runtime_measured": (s.wmeasured or 0) / s.wrt if s.wrt else None,
               "actual_over_requested_cpu": s.cpu_actual / s.cpu_requested if s.cpu_requested else None,
               "seconds": round(time.time() - t0, 1)}
    write_json(summary, P["usage_summary"])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--usage", required=True, help="task_usage part files covering the same hours as task_events")
    ap.add_argument("--mem", default="6g")
    main(ap.parse_args())
