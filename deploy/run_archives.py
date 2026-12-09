"""Build and merge saved-run archives without replacing existing runs."""

import argparse
import filecmp
from pathlib import Path
import shutil
import tempfile
import zipfile

import boto3

if __package__:
    from .start_dashboard import extract_archive
else:
    from start_dashboard import extract_archive


def create_archive(root, output):
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for directory in (root / "runs", root / "data"):
            for path in sorted(directory.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(root).as_posix())
    with tempfile.TemporaryDirectory() as temp:
        extract_archive(output, Path(temp))


def add_runs(destination, source):
    for run_dir in sorted((source / "runs").iterdir()):
        if not run_dir.is_dir():
            continue
        processed = source / "data" / "processed" / run_dir.name
        if not ((run_dir / "config.json").is_file()
                and (run_dir / "metrics.json").is_file()
                and (processed / "test_preds").is_dir()):
            raise ValueError(f"Run {run_dir.name} is missing config, metrics, or predictions")
        for old, new in ((run_dir, destination / "runs" / run_dir.name),
                         (processed, destination / "data" / "processed" / run_dir.name)):
            if new.exists():
                old_files = {p.relative_to(old) for p in old.rglob("*") if p.is_file()}
                new_files = {p.relative_to(new) for p in new.rglob("*") if p.is_file()}
                if old_files != new_files or any(
                    not filecmp.cmp(old / name, new / name, shallow=False) for name in old_files
                ):
                    raise ValueError(f"Run {run_dir.name} already exists with different files")
            else:
                new.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(old, new)


def publish(bucket, run_key):
    s3 = boto3.client("s3")
    key = "runs/burnrate.zip"
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        current = temp / "current.zip"
        response = s3.get_object(Bucket=bucket, Key=key)
        with current.open("wb") as file:
            shutil.copyfileobj(response["Body"], file)
        root = temp / "results"
        extract_archive(current, root)
        keys = [run_key]
        paginator = s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=bucket, Prefix="runs/imports/"):
            keys.extend(item["Key"] for item in page.get("Contents", [])
                        if item["Key"].endswith(".zip"))
        for index, object_key in enumerate(keys):
            archive = temp / f"source-{index}.zip"
            source = temp / f"source-{index}"
            s3.download_file(bucket, object_key, str(archive))
            extract_archive(archive, source)
            add_runs(root, source)
        output = temp / "updated.zip"
        create_archive(root, output)
        with output.open("rb") as file:
            s3.put_object(Bucket=bucket, Key=key, Body=file, IfMatch=response["ETag"])
        print(f"Published {len(keys)} archive(s) to s3://{bucket}/{key}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--run-key", required=True)
    args = parser.parse_args()
    publish(args.bucket, args.run_key)
