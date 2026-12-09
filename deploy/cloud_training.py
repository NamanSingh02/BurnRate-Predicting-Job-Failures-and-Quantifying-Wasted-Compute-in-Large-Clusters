"""Run the real-data pipeline in an ECS task and save its outputs to S3."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

import boto3

if __package__:
    from .run_archives import create_archive
else:
    from run_archives import create_archive


BASE = "https://storage.googleapis.com/clusterdata-2011-2"


def record_snapshot(root, run, name, commit):
    if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
        raise ValueError("BURNRATE_SOURCE_COMMIT must be a full lowercase Git SHA")
    config = root / "runs" / run / "config.json"
    with config.open() as file:
        data = json.load(file)
    if data["git_commit"] is not None or data["git_dirty"]:
        raise ValueError("Expected a clean Git archive without repository metadata")
    data["git_commit"] = commit
    data["source_snapshot"] = "git archive"
    data["command"] = (f'RUN={name} EVENTS="data/raw/real/task_events/*.csv.gz" '
                       'USAGE="data/raw/real/task_usage/*.csv.gz" ./run_all.sh')
    with config.open("w") as file:
        json.dump(data, file, indent=2)
    subprocess.run(["python", "src/runlog.py", "finish", "--run", run], cwd=root, check=True)


def download_inputs(root):
    with urllib.request.urlopen(f"{BASE}/MD5SUM", timeout=60) as response:
        checksums = {}
        for line in response.read().decode("ascii").splitlines():
            checksum, name = line.split(maxsplit=1)
            checksums[name.lstrip("*")] = checksum
    for table in ("task_events", "task_usage"):
        directory = root / "data" / "raw" / "real" / table
        directory.mkdir(parents=True, exist_ok=True)
        for index in range(10):
            name = f"part-{index:05d}-of-00500.csv.gz"
            key = f"{table}/{name}"
            target = directory / name
            print(f"Downloading {key}", flush=True)
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(f"{BASE}/{key}", timeout=120) as response, target.open("xb") as file:
                        shutil.copyfileobj(response, file)
                    break
                except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                    target.unlink(missing_ok=True)
                    if attempt == 2:
                        raise
                    print(f"Download failed for {key}: {error}; retrying", flush=True)
                    time.sleep(2 ** attempt)
            with target.open("rb") as file:
                actual = hashlib.file_digest(file, "md5").hexdigest()
            if actual != checksums[key]:
                raise ValueError(f"Checksum mismatch: {key}")
            print(f"Verified {key}", flush=True)


def main():
    root = Path.cwd()
    bucket = os.environ["BURNRATE_S3_BUCKET"]
    job = os.environ["BURNRATE_JOB_ID"]
    if not job.isdigit():
        raise ValueError("BURNRATE_JOB_ID must contain only digits")
    download_inputs(root)
    name = f"cloud_{job}"
    env = os.environ.copy()
    env.update(RUN=name, EVENTS="data/raw/real/task_events/*.csv.gz",
               USAGE="data/raw/real/task_usage/*.csv.gz")
    start = time.monotonic()
    subprocess.run(["bash", "run_all.sh"], env=env, check=True, timeout=7200)
    print(f"Pipeline completed in {time.monotonic() - start:.1f} seconds", flush=True)
    runs = list((root / "runs").glob(f"*_{name}"))
    if len(runs) != 1:
        raise RuntimeError(f"Expected one output run for {name}, found {len(runs)}")
    run = runs[0].name
    record_snapshot(root, run, name, os.environ["BURNRATE_SOURCE_COMMIT"])
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        for directory in (Path("runs") / run, Path("data") / "processed" / run):
            destination = temp / directory
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(root / directory, destination)
        shutil.copytree(root / "data" / "raw" / "real" / "task_events",
                        temp / "data" / "processed" / run / "raw_task_events")
        archive = temp / "run.zip"
        create_archive(temp, archive)
        key = f"runs/history/cloud-{job}.zip"
        with archive.open("rb") as file:
            boto3.client("s3").put_object(Bucket=bucket, Key=key, Body=file, IfNoneMatch="*")
        print(f"Saved {run} to s3://{bucket}/{key}", flush=True)


if __name__ == "__main__":
    main()
