"""Download a saved run and start the dashboard without retraining."""

import os
from pathlib import Path, PurePosixPath
import stat
import tempfile
import zipfile

import boto3


def extract_archive(archive_path, destination):
    with zipfile.ZipFile(archive_path) as archive:
        for item in archive.infolist():
            path = PurePosixPath(item.filename)
            if (
                not item.filename
                or "\\" in item.filename
                or path.is_absolute()
                or ".." in path.parts
                or not path.parts
                or path.parts[0] not in {"data", "runs"}
                or stat.S_ISLNK(item.external_attr >> 16)
            ):
                raise ValueError(f"Unsafe or unexpected ZIP entry: {item.filename}")
        bad_file = archive.testzip()
        if bad_file:
            raise ValueError(f"Corrupt ZIP entry: {bad_file}")
        archive.extractall(destination)

    runs = Path(destination) / "runs"
    processed = Path(destination) / "data" / "processed"
    if not runs.is_dir() or not any(
        (run / "config.json").is_file()
        and (run / "metrics.json").is_file()
        and (processed / run.name / "test_preds").is_dir()
        for run in runs.iterdir()
        if run.is_dir()
    ):
        raise ValueError("ZIP must contain a run's config, metrics, and test predictions")


def main():
    bucket = os.environ["BURNRATE_S3_BUCKET"]
    key = os.environ["BURNRATE_S3_KEY"]
    if not bucket or not key:
        raise ValueError("BURNRATE_S3_BUCKET and BURNRATE_S3_KEY must not be empty")

    with tempfile.TemporaryDirectory() as temp_dir:
        archive_path = Path(temp_dir) / "run.zip"
        print(f"Loading saved results from s3://{bucket}/{key}", flush=True)
        boto3.client("s3").download_file(bucket, key, str(archive_path))
        extract_archive(archive_path, Path.cwd())

    print("Starting dashboard with saved results", flush=True)
    os.execvp(
        "streamlit",
        [
            "streamlit", "run", "src/dashboard.py",
            "--server.address", "0.0.0.0",
            "--server.port", "8501",
            "--server.headless", "true",
            "--browser.gatherUsageStats", "false",
        ],
    )


if __name__ == "__main__":
    main()
