"""Shared constants and helpers for BurnRate.

Schema follows the Google ClusterData 2011 task_events table (13 columns, no header).
If you use the 2019 trace (BigQuery), export instance_events to the same 13 columns
(see docs/DATA.md) so the rest of the pipeline works unchanged.
"""
import glob, json, os
from pyspark.sql import SparkSession, types as T

# Codes 7 and 8 are attribute updates, not lifecycle events; they never affect labels.
EVENT_NAMES = {0: "SUBMIT", 1: "SCHEDULE", 2: "EVICT", 3: "FAIL",
               4: "FINISH", 5: "KILL", 6: "LOST", 7: "UPDATE_PENDING", 8: "UPDATE_RUNNING"}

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

# Spark 4 needs Java 17 or 21. Use Homebrew's openjdk@17 when it is installed, so the
# pipeline works from shells that do not load ~/.zshrc. Other machines keep their own JAVA_HOME.
JAVA17_CANDIDATES = ["/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home",
                     "/usr/local/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home"]

RUNS_DIR = "runs"
PROCESSED_DIR = "data/processed"


def ensure_java17():
    for p in JAVA17_CANDIDATES:
        if os.path.isdir(p):
            os.environ["JAVA_HOME"] = p
            os.environ["PATH"] = f"{p}/bin:" + os.environ.get("PATH", "")
            return p
    return os.environ.get("JAVA_HOME")


def get_spark(name="burnrate", mem="4g", shuffle_partitions=8):
    """No .master() on purpose: spark-submit --master yarn works, and plain python runs local[*]."""
    ensure_java17()
    spark = (SparkSession.builder.appName(name)
             .config("spark.driver.memory", mem)
             .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
             .config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


# ---------- run folders ----------
# Small outputs (json, csv, figures, README) -> runs/<run>/            (tracked in git)
# Large outputs (tasks, predictions, model)  -> data/processed/<run>/  (ignored by git)

def run_paths(run):
    d, p = os.path.join(RUNS_DIR, run), os.path.join(PROCESSED_DIR, run)
    return {"dir": d, "figures": os.path.join(d, "figures"), "proc": p,
            "tasks": os.path.join(p, "tasks"), "preds": os.path.join(p, "test_preds"),
            "model": os.path.join(p, "model_gbt"), "rates": os.path.join(p, "user_rates"),
            "config": os.path.join(d, "config.json"), "data_summary": os.path.join(d, "data_summary.json"),
            "metrics": os.path.join(d, "metrics.json"), "cost_summary": os.path.join(d, "cost_summary.json"),
            "cost_curve": os.path.join(d, "cost_curve.csv"), "calibration": os.path.join(d, "calibration.csv"),
            "val_preds": os.path.join(p, "val_preds"), "calibrator": os.path.join(p, "calibrator_isotonic"),
            "sensitivity": os.path.join(d, "sensitivity.csv"),
            "attempts": os.path.join(p, "attempts"), "usage": os.path.join(p, "usage_per_task"),
            "usage_summary": os.path.join(d, "usage_summary.json")}


def list_runs():
    """Run folder names, newest first (names start with YYYY-MM-DD_HHMM)."""
    if not os.path.isdir(RUNS_DIR):
        return []
    return sorted((r for r in os.listdir(RUNS_DIR) if os.path.isfile(os.path.join(RUNS_DIR, r, "config.json"))),
                  reverse=True)


def latest_run():
    runs = list_runs()
    if not runs:
        raise SystemExit("No runs found in runs/. Run ./run_all.sh first.")
    return runs[0]


def record_step(run, step, args):
    """Adds this step's arguments to runs/<run>/config.json, so every run says how it was made."""
    path = run_paths(run)["config"]
    cfg = json.load(open(path)) if os.path.exists(path) else {"run": run}
    cfg.setdefault("steps", {})[step] = {k: v for k, v in vars(args).items()}
    json.dump(cfg, open(path, "w"), indent=2)


def write_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(obj, open(path, "w"), indent=2, default=float)


def expand_files(pattern):
    """Local glob expansion for config.json; remote paths (hdfs://, gs://) are recorded as given."""
    if "://" in pattern:
        return [pattern]
    return sorted(glob.glob(pattern))
