"""Continuously replay and score a saved run, publishing a small dashboard snapshot."""

import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import urllib.request

import boto3
from botocore.exceptions import ClientError

from start_dashboard import extract_archive


ROOT = Path.cwd()
RUN = os.environ["BURNRATE_STREAM_RUN"]
BUCKET = os.environ["BURNRATE_S3_BUCKET"]
STATUS_KEY = "live/status.json"
EVENTS = ROOT / "data" / "raw" / "real" / "task_events"
BASE = "https://storage.googleapis.com/clusterdata-2011-2"
REPLAY_THRESHOLD = "0.17"


class ReplayStopped(Exception):
    pass


def publish(state, **details):
    payload = {"run": RUN, "state": state, "updated_at": datetime.now(timezone.utc).isoformat(), **details}
    s3 = boto3.client("s3")
    body = json.dumps(payload).encode()
    if payload.get("top"):
        s3.put_object(
            Bucket=BUCKET, Key=f"live/runs/{RUN}.json", Body=body,
            ContentType="application/json",
        )
    s3.put_object(
        Bucket=BUCKET, Key=STATUS_KEY, Body=body,
        ContentType="application/json",
    )


def load_progress():
    try:
        response = boto3.client("s3").get_object(Bucket=BUCKET, Key=STATUS_KEY)
    except ClientError as error:
        if error.response["Error"]["Code"] not in ("NoSuchKey", "404"):
            raise
        response = None
    snapshot = json.load(response["Body"]) if response else {}
    if snapshot.get("run") != RUN:
        snapshot = {}
    rows = snapshot.get("batches", [])
    totals = snapshot.get("totals", {
        "batches": len(rows),
        "tasks": sum(int(row["tasks"]) for row in rows),
        "flagged": sum(int(row["flagged"]) for row in rows),
    })
    return {"batches": rows[-50:], "top": snapshot.get("top", []), "totals": totals}


def download_events():
    EVENTS.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"{BASE}/MD5SUM", timeout=60) as response:
        checksums = {}
        for line in response.read().decode("ascii").splitlines():
            checksum, name = line.split(maxsplit=1)
            checksums[name.lstrip("*")] = checksum
    for index in range(10):
        name = f"part-{index:05d}-of-00500.csv.gz"
        target = EVENTS / name
        with urllib.request.urlopen(f"{BASE}/task_events/{name}", timeout=120) as response, target.open("wb") as file:
            while chunk := response.read(1024 * 1024):
                file.write(chunk)
        with target.open("rb") as file:
            if hashlib.file_digest(file, "md5").hexdigest() != checksums[f"task_events/{name}"]:
                raise ValueError(f"Checksum mismatch: {name}")


def read_complete_csv(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as file:
        lines = file.readlines()
    if lines and not lines[-1].endswith("\n"):
        lines.pop()
    return list(csv.DictReader(lines))


def replay_cycle(progress):
    log = ROOT / "runs" / RUN / "stream_log.csv"
    top = ROOT / "runs" / RUN / "stream_top.csv"
    log.unlink(missing_ok=True)
    top.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix="burnrate-stream-") as temp:
        input_dir = Path(temp) / "input"
        checkpoint = Path(temp) / "checkpoint"
        scorer = subprocess.Popen([
            "python", "-u", "stream/stream_score.py", "--run", RUN,
            "--input", str(input_dir), "--checkpoint", str(checkpoint), "--threshold", REPLAY_THRESHOLD,
        ], start_new_session=True)
        replay = None
        try:
            replay = subprocess.Popen([
                "python", "-u", "stream/replay.py", "--run", RUN,
                "--events", str(EVENTS / "*.csv.gz"), "--out", str(input_dir),
                "--limit", "3000", "--batch", "500", "--every", "5", "--max_files", "10",
            ], start_new_session=True)
            deadline = time.monotonic() + 300
            processed = 0
            while time.monotonic() < deadline:
                if scorer.poll() is not None:
                    raise RuntimeError(f"Scorer exited unexpectedly: {scorer.returncode}")
                if replay.poll() not in (None, 0):
                    raise RuntimeError(f"Replay failed: {replay.returncode}")
                rows = read_complete_csv(log)
                tasks = sum(int(row["tasks"]) for row in rows)
                if len(rows) < processed:
                    raise RuntimeError("Scored batch log was unexpectedly truncated")
                if len(rows) > processed:
                    for row in rows[processed:]:
                        progress["totals"]["batches"] += 1
                        progress["totals"]["tasks"] += int(row["tasks"])
                        progress["totals"]["flagged"] += int(row["flagged"])
                        progress["batches"].append({**row, "batch": progress["totals"]["batches"]})
                    progress["batches"] = progress["batches"][-50:]
                    progress["top"] = read_complete_csv(top)
                    publish("running", **progress)
                    processed = len(rows)
                if replay.poll() == 0 and tasks >= 3000:
                    return
                time.sleep(5)
            raise TimeoutError("Replay did not score 3,000 tasks within five minutes")
        finally:
            for process in (replay, scorer):
                if process is not None and process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()


def main():
    progress = None
    try:
        def stop_handler(_signum, _frame):
            raise ReplayStopped()

        signal.signal(signal.SIGTERM, stop_handler)
        progress = load_progress()
        publish("starting", **progress)
        with tempfile.TemporaryDirectory(prefix="burnrate-archive-") as temp:
            archive = Path(temp) / "run.zip"
            boto3.client("s3").download_file(BUCKET, os.environ["BURNRATE_S3_KEY"], str(archive))
            extract_archive(archive, ROOT)
        for path in (ROOT / "runs" / RUN / "metrics.json", ROOT / "data" / "processed" / RUN / "model_gbt"):
            if not path.exists():
                raise FileNotFoundError(f"Saved run is missing {path}")
        download_events()
        while True:
            replay_cycle(progress)
    except ReplayStopped:
        if progress is not None:
            publish("stopped", **progress)
    except Exception as error:
        if progress is not None:
            publish("failed", error=f"{type(error).__name__}: {error}", **progress)
        raise


if __name__ == "__main__":
    main()
