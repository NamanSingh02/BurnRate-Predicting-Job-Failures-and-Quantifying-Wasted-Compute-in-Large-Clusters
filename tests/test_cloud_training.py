import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from deploy.cloud_training import download_inputs, main, record_snapshot


class CloudTrainingTests(unittest.TestCase):
    def test_downloads_and_checks_all_twenty_input_parts(self):
        body = b"sample data"
        digest = hashlib.md5(body).hexdigest()
        names = [f"{table}/part-{i:05d}-of-00500.csv.gz"
                 for table in ("task_events", "task_usage") for i in range(10)]
        manifest = "\n".join(f"{digest} *{name}" for name in names).encode()

        def response(url, timeout):
            return io.BytesIO(manifest if url.endswith("/MD5SUM") else body)

        with tempfile.TemporaryDirectory() as temp, patch("deploy.cloud_training.urllib.request.urlopen", side_effect=response):
            root = Path(temp)
            download_inputs(root)
            for name in names:
                self.assertEqual((root / "data" / "raw" / "real" / name).read_bytes(), body)

    def test_rejects_bad_input_checksum(self):
        manifest = b"00000000000000000000000000000000 *task_events/part-00000-of-00500.csv.gz"

        def response(url, timeout):
            return io.BytesIO(manifest if url.endswith("/MD5SUM") else b"corrupt")

        with tempfile.TemporaryDirectory() as temp, patch("deploy.cloud_training.urllib.request.urlopen", side_effect=response):
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                download_inputs(Path(temp))

    def test_records_clean_snapshot_and_usage_command(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = "2026-01-01_cloud_123"
            directory = root / "runs" / run
            directory.mkdir(parents=True)
            config = directory / "config.json"
            config.write_text(json.dumps({"git_commit": None, "git_dirty": False}))
            with patch("deploy.cloud_training.subprocess.run") as finish:
                record_snapshot(root, run, "cloud_123", "a" * 40)
            data = json.loads(config.read_text())
            self.assertEqual(data["git_commit"], "a" * 40)
            self.assertEqual(data["source_snapshot"], "git archive")
            self.assertIn("USAGE=", data["command"])
            finish.assert_called_once()

    def test_rejects_invalid_source_commit_without_changing_config(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            directory = root / "runs" / "example"
            directory.mkdir(parents=True)
            config = directory / "config.json"
            config.write_text('{"git_commit": null, "git_dirty": false}')
            with self.assertRaisesRegex(ValueError, "full lowercase Git SHA"):
                record_snapshot(root, "example", "cloud_123", "bad")
            self.assertIsNone(json.loads(config.read_text())["git_commit"])

    def test_run_archive_contains_original_raw_event_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = "2026-01-01_cloud_123"
            run_dir = root / "runs" / run
            predictions = root / "data" / "processed" / run / "test_preds"
            raw = root / "data" / "raw" / "real" / "task_events"
            run_dir.mkdir(parents=True)
            predictions.mkdir(parents=True)
            raw.mkdir(parents=True)
            (run_dir / "config.json").write_text("{}")
            (run_dir / "metrics.json").write_text("{}")
            (predictions / "part.parquet").write_bytes(b"predictions")
            (raw / "part-00000-of-00500.csv.gz").write_bytes(b"original-event-file")
            s3 = unittest.mock.Mock()
            archived = {}
            s3.put_object.side_effect = lambda **kwargs: archived.update(
                key=kwargs["Key"], data=kwargs["Body"].read()
            )
            with patch("deploy.cloud_training.Path.cwd", return_value=root), \
                 patch.dict("os.environ", {"BURNRATE_S3_BUCKET": "bucket", "BURNRATE_JOB_ID": "123",
                                          "BURNRATE_SOURCE_COMMIT": "a" * 40}), \
                 patch("deploy.cloud_training.download_inputs"), \
                 patch("deploy.cloud_training.subprocess.run"), \
                 patch("deploy.cloud_training.record_snapshot"), \
                 patch("deploy.cloud_training.boto3.client", return_value=s3):
                main()
            with zipfile.ZipFile(io.BytesIO(archived["data"])) as archive:
                path = f"data/processed/{run}/raw_task_events/part-00000-of-00500.csv.gz"
                self.assertEqual(archive.read(path), b"original-event-file")
            self.assertEqual(archived["key"], "runs/history/cloud-123.zip")


if __name__ == "__main__":
    unittest.main()
