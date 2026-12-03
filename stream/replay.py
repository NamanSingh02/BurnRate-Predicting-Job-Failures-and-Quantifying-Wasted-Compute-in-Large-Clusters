"""Replays SUBMIT events from the test window as a live feed.

  file mode  : drops small CSV files into stream_in/ (no extra infrastructure)
  kafka mode : sends one CSV line per event to a Kafka topic (pip install kafka-python)
"""
import argparse, glob, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pandas as pd
from common import latest_run, run_paths

COLS = ["time", "missing_info", "job_id", "task_index", "machine_id", "event_type", "user",
        "sched_class", "priority", "cpu_req", "ram_req", "disk_req", "diff_machine"]


def main(a):
    run = a.run or latest_run()
    cut = json.load(open(run_paths(run)["metrics"]))["split_time_us"]
    print(f"replaying test-window submits of run {run}")
    parts = sorted(glob.glob(a.events))[: a.max_files]
    df = pd.concat([pd.read_csv(p, header=None, names=COLS, usecols=range(13)) for p in parts])
    df = df[(df.event_type == 0) & (df.time > cut)].sort_values("time").head(a.limit)
    df[["sched_class", "priority", "task_index", "diff_machine"]] = df[["sched_class", "priority", "task_index", "diff_machine"]].astype("Int64")  # keep ints as ints in CSV
    print(f"replaying {len(df):,} submit events, {a.batch} per batch, every {a.every}s")
    if a.kafka:
        from kafka import KafkaProducer
        prod = KafkaProducer(bootstrap_servers=a.kafka)
    else:
        os.makedirs(a.out, exist_ok=True)
    for i in range(0, len(df), a.batch):
        chunk = df.iloc[i:i + a.batch]
        if a.kafka:
            for line in chunk.to_csv(header=False, index=False).strip().split("\n"):
                prod.send(a.topic, line.encode())
            prod.flush()
        else:
            tmp = os.path.join(a.out, f".tmp_{i}")
            chunk.to_csv(tmp, header=False, index=False)
            os.rename(tmp, os.path.join(a.out, f"batch_{i // a.batch:05d}.csv"))
        time.sleep(a.every)
    print("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="run folder name in runs/ (default: newest)")
    ap.add_argument("--events", default="data/raw/*.csv")
    ap.add_argument("--out", default="stream_in")
    ap.add_argument("--limit", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--every", type=float, default=3.0)
    ap.add_argument("--max_files", type=int, default=3, help="read only this many part files")
    ap.add_argument("--kafka", default=None, help="host:port, e.g. localhost:9092")
    ap.add_argument("--topic", default="task_submits")
    main(ap.parse_args())
