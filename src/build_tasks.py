"""task_events (one row per event) -> tasks table (one row per task) with a failure label.

A task can run several times: SUBMIT -> SCHEDULE -> EVICT -> SUBMIT -> SCHEDULE -> FINISH.
Each SCHEDULE is paired with the next ending event (EVICT, FAIL, FINISH, KILL, LOST) of the same
task using a window ordered by time; one pair = one attempt. Per task we then sum:
  n_attempts, n_evicts, n_fails, n_kills, n_lost, total_runtime_sec,
  wasted_runtime_sec (runtime of attempts that ended in EVICT or FAIL).

label = 1 if any attempt ended in EVICT or FAIL (and KILL too with --include_kill),
        0 if the task's last event is FINISH and nothing bad happened.
By default KILL is not "bad": it is usually a user or parent-job decision. --include_kill counts it as
bad (label and wasted runtime) so results can be reported both ways.
Tasks with neither (still running or still pending at the end of the window, or ending in
KILL/LOST without any EVICT/FAIL) have no usable label and are dropped; data_summary.json counts them.

crashloop_job = 1 for jobs whose tasks fail over and over: on average at least
--crashloop_fails_per_task FAIL events per task, and at least --crashloop_min_fails in total.
It is computed from outcomes, so it is never a model feature; train.py uses it only to report
results with and without these jobs.

Features come from the task's FIRST submit only, so nothing after submission leaks in.
Tasks that already existed when the trace began (any event at time 0) have no real submit time;
they are excluded and counted.
"""
import argparse, time
from pyspark.sql import Window, functions as F
from common import EVENT_SCHEMA, get_spark, record_step, run_paths, write_json

AFTER_END = 2 ** 62   # the trace uses 2^63-1 for "after the trace window"
SUBMIT, SCHEDULE, EVICT, FAIL, FINISH, KILL, LOST = 0, 1, 2, 3, 4, 5, 6
ENDINGS = [EVICT, FAIL, FINISH, KILL, LOST]


def main(a):
    t0 = time.time()
    p = run_paths(a.run)
    record_step(a.run, "build_tasks", a)
    bad_types = [EVICT, FAIL] + ([KILL] if a.include_kill else [])
    spark = get_spark("burnrate-build", a.mem)
    raw = spark.read.csv(a.events, schema=EVENT_SCHEMA)

    ev_stats = raw.agg(F.count("*").alias("events_total"),
                       F.sum((F.col("time") == 0).cast("int")).alias("events_time0"),
                       F.sum((F.col("time") >= F.lit(AFTER_END)).cast("int")).alias("events_after_end"),
                       F.min(F.when(F.col("time") > 0, F.col("time"))).alias("t_min"),
                       F.max(F.when(F.col("time") < F.lit(AFTER_END), F.col("time"))).alias("t_max")).first()
    by_type = {str(r.event_type): r["count"] for r in raw.groupBy("event_type").count().collect()}

    key = ["job_id", "task_index"]
    # Lifecycle events only (codes 7/8 are attribute updates). Events after the window are dropped,
    # so a task whose ending falls after the window counts as "no ending".
    ev = raw.filter(F.col("event_type").between(SUBMIT, LOST) & (F.col("time") < F.lit(AFTER_END)))

    # Tasks already present at trace start: no real submit time, exclude whole task.
    time0_tasks = ev.filter(F.col("time") == 0).select(*key).distinct()
    ev = ev.join(time0_tasks, key, "left_anti")

    # ---- attempts: each SCHEDULE paired with the next ending event of the same task ----
    # Tie-break inside one microsecond: ending first, then SUBMIT, then SCHEDULE.
    rank = (F.when(F.col("event_type").isin(ENDINGS), 0)
            .when(F.col("event_type") == SUBMIT, 1).otherwise(2))
    sched_end = ev.filter(F.col("event_type").isin([SCHEDULE] + ENDINGS)).withColumn("rk", rank)
    w = Window.partitionBy(*key).orderBy("time", "rk")
    paired = (sched_end
              .withColumn("next_type", F.lead("event_type").over(w))
              .withColumn("next_time", F.lead("time").over(w))
              .filter(F.col("event_type") == SCHEDULE))
    attempts = paired.filter(F.col("next_type").isin(ENDINGS)).select(
        *key, F.col("time").alias("start"), F.col("next_time").alias("end"),
        F.col("next_type").alias("end_type"),
        ((F.col("next_time") - F.col("time")) / 1e6).alias("runtime_sec"))
    # Saved so usage_agg.py can assign measured CPU usage to attempts.
    attempts.write.mode("overwrite").parquet(p["attempts"])
    open_attempts = (paired.filter(F.col("next_type").isNull())          # still running at window end
                     .groupBy(*key).agg(F.lit(1).alias("has_open_attempt")))

    wasted = F.col("end_type").isin(bad_types)
    att = attempts.groupBy(*key).agg(
        F.count("*").alias("n_attempts"),
        F.sum("runtime_sec").alias("total_runtime_sec"),
        F.sum(F.when(wasted, F.col("runtime_sec")).otherwise(0.0)).alias("wasted_runtime_sec"),
        F.max_by("runtime_sec", "end").alias("last_attempt_runtime_sec"),
        F.max_by("end_type", "end").alias("last_attempt_end_type"))

    # ---- per-task event counts, first submit, last event ----
    et = F.col("event_type")
    sub_struct = F.struct("time", "user", "sched_class", "priority", "cpu_req", "ram_req", "disk_req")
    per_task = ev.groupBy(*key).agg(
        F.min(F.when(et == SUBMIT, sub_struct)).alias("s"),
        F.sum((et == SUBMIT).cast("int")).alias("n_submits"),
        # EVICT/FAIL/KILL counted over all events: a few happen while the task is still pending.
        F.sum((et == EVICT).cast("int")).alias("n_evicts"),
        F.sum((et == FAIL).cast("int")).alias("n_fails"),
        F.sum((et == KILL).cast("int")).alias("n_kills"),
        F.sum((et == LOST).cast("int")).alias("n_lost"),
        F.max_by("event_type", F.struct("time", rank.alias("r"))).alias("last_type"),
        F.max("time").alias("last_time"))

    t = (per_task.filter(F.col("s").isNotNull())        # must have an in-window submit
         .join(att, key, "left").join(open_attempts, key, "left")
         .fillna({"n_attempts": 0, "total_runtime_sec": 0.0, "wasted_runtime_sec": 0.0,
                  "has_open_attempt": 0}))
    n_bad = F.col("n_evicts") + F.col("n_fails") + (F.col("n_kills") if a.include_kill else F.lit(0))
    t = t.withColumn("label", F.when(n_bad > 0, 1)
                     .when(F.col("last_type") == FINISH, 0))     # null = no usable label

    n_seen = t.count()
    no_label = t.filter(F.col("label").isNull())
    drop_counts = {"tasks_no_label_still_running": no_label.filter(F.col("has_open_attempt") == 1).count(),
                   "tasks_no_label_ended_kill_or_lost": no_label.filter(F.col("last_type").isin(KILL, LOST)).count()}
    # the rest: last event is a SUBMIT, i.e. waiting to be scheduled when the window ends
    drop_counts["tasks_no_label_pending"] = no_label.count() - sum(drop_counts.values())

    t = (t.filter(F.col("label").isNotNull())
         .select(F.concat_ws("-", "job_id", "task_index").alias("task_id"), *key,
                 F.col("s.time").alias("submit_time"), F.col("last_time").alias("end_time"),
                 F.col("last_type").alias("end_type"), "n_submits", "n_attempts",
                 "n_evicts", "n_fails", "n_kills", "n_lost", "has_open_attempt",
                 "total_runtime_sec", "wasted_runtime_sec", "last_attempt_runtime_sec", "last_attempt_end_type",
                 F.col("s.user").alias("user"), F.col("s.sched_class").alias("sched_class"),
                 F.col("s.priority").alias("priority"), F.col("s.cpu_req").alias("cpu_req"),
                 F.col("s.ram_req").alias("ram_req"), F.col("s.disk_req").alias("disk_req"), "label")
         # What went wrong: EVICT only, FAIL only, BOTH, or FINISH (nothing).
         .withColumn("fail_kind", F.when((F.col("n_evicts") > 0) & (F.col("n_fails") > 0), "BOTH")
                     .when(F.col("n_evicts") > 0, "EVICT")
                     .when(F.col("n_fails") > 0, "FAIL")
                     .when(F.col("label") == 1, "KILL")          # only possible with --include_kill
                     .otherwise("FINISH"))
         # Priority bands from the trace documentation: 0-1 "free", 9-11 "production", 2-8 in between.
         .withColumn("priority_band", F.when(F.col("priority").isNull(), "unknown")
                     .when(F.col("priority") <= 1, "free")
                     .when(F.col("priority") <= 8, "middle").otherwise("production"))
         # Kept for cost.py: runtime_sec = compute used across all attempts.
         .withColumn("runtime_sec", F.col("total_runtime_sec")))

    # Crash-looping jobs (an evaluation filter, not a feature: it uses outcomes).
    jobs = t.groupBy("job_id").agg(F.count("*").alias("job_tasks"), F.sum("n_fails").alias("job_fails"))
    jobs = jobs.withColumn("crashloop_job", ((F.col("job_fails") >= a.crashloop_min_fails) &
                                             (F.col("job_fails") / F.col("job_tasks") >= a.crashloop_fails_per_task)).cast("int"))
    t = t.join(jobs.select("job_id", "crashloop_job"), "job_id", "left")

    t.write.mode("overwrite").parquet(p["tasks"])
    t = spark.read.parquet(p["tasks"])
    n = t.count()
    kinds = {r.fail_kind: r["count"] for r in t.groupBy("fail_kind").count().collect()}
    pos = sum(v for k, v in kinds.items() if k != "FINISH")
    s = t.agg(F.sum("n_attempts").alias("attempts"), F.sum("total_runtime_sec").alias("rt"),
              F.sum("wasted_runtime_sec").alias("wrt"),
              # what the old code counted: only the final attempt, and only if it ended in EVICT/FAIL
              F.sum(F.when(F.col("last_attempt_end_type").isin(bad_types),
                           F.col("last_attempt_runtime_sec"))).alias("final_bad_rt"),
              F.sum((F.col("n_attempts") > 1).cast("int")).alias("multi"),
              F.sum("crashloop_job").alias("cl_tasks"),
              F.countDistinct(F.when(F.col("crashloop_job") == 1, F.col("job_id"))).alias("cl_jobs"),
              F.sum(F.when(F.col("crashloop_job") == 1, F.col("n_fails"))).alias("cl_fails"),
              F.sum("n_fails").alias("fails")).first()

    summary = {"label_definition": "EVICT/FAIL/KILL" if a.include_kill else "EVICT/FAIL",
               "include_kill": a.include_kill,
               "events_total": ev_stats.events_total, "events_by_type": by_type,
               "events_time0": ev_stats.events_time0, "events_after_end": ev_stats.events_after_end,
               "window_hours": (ev_stats.t_max - ev_stats.t_min) / 3.6e9,
               "tasks_time0_excluded": time0_tasks.count(),
               "tasks_with_submit_in_window": n_seen, **drop_counts,
               "tasks": n, "label_counts": kinds, "label_rate": pos / n,
               "attempts": s.attempts, "tasks_with_multiple_attempts": s.multi,
               "runtime_hours_all_attempts": s.rt / 3600, "wasted_runtime_hours_all_attempts": s.wrt / 3600,
               "wasted_runtime_hours_final_attempt_only": (s.final_bad_rt or 0) / 3600,
               "crashloop_rule": {"min_fails_per_task": a.crashloop_fails_per_task, "min_fails": a.crashloop_min_fails},
               "crashloop_jobs": s.cl_jobs, "crashloop_tasks": s.cl_tasks,
               "crashloop_share_of_fail_events": (s.cl_fails or 0) / s.fails if s.fails else None,
               "build_seconds": round(time.time() - t0, 1)}
    write_json(summary, p["data_summary"])
    print(f"tasks: {n:,}  failure/eviction rate: {pos / n:.2%}  labels: {kinds}")
    print(f"events: {ev_stats.events_total:,}  window: {summary['window_hours']:.1f} h  "
          f"build: {summary['build_seconds']} s")
    print({k: summary[k] for k in ["tasks_time0_excluded", "tasks_with_submit_in_window", *drop_counts,
                                   "attempts", "tasks_with_multiple_attempts", "crashloop_jobs", "crashloop_tasks",
                                   "crashloop_share_of_fail_events",
                                   "wasted_runtime_hours_all_attempts", "wasted_runtime_hours_final_attempt_only"]})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--events", default="data/raw/*.csv")
    ap.add_argument("--include_kill", action="store_true",
                    help="count KILL as bad (label 1, and its runtime as waste)")
    ap.add_argument("--crashloop_fails_per_task", type=float, default=1.0)
    ap.add_argument("--crashloop_min_fails", type=int, default=3)
    ap.add_argument("--mem", default="4g")
    main(ap.parse_args())
