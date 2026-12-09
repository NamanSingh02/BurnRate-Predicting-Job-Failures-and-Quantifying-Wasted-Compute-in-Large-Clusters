import io
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from deploy.run_archives import add_runs, create_archive, publish
from deploy.start_dashboard import extract_archive


def make_run(root, name, value):
    run = root / "runs" / name
    preds = root / "data" / "processed" / name / "test_preds"
    run.mkdir(parents=True)
    preds.mkdir(parents=True)
    (run / "config.json").write_text("{}")
    (run / "metrics.json").write_text(value)
    (preds / "part.parquet").write_text(value)


class RunArchiveTests(unittest.TestCase):
    def test_merges_complete_runs_and_retains_existing_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dest, source = root / "dest", root / "source"
            make_run(dest, "old", "old")
            make_run(source, "new", "new")
            raw = source / "data" / "processed" / "new" / "raw_task_events"
            raw.mkdir()
            (raw / "part.csv.gz").write_bytes(b"raw-events")
            add_runs(dest, source)
            archive = root / "merged.zip"
            create_archive(dest, archive)
            output = root / "output"
            extract_archive(archive, output)
            self.assertEqual((output / "runs" / "old" / "metrics.json").read_text(), "old")
            self.assertEqual((output / "runs" / "new" / "metrics.json").read_text(), "new")
            self.assertEqual((output / "data" / "processed" / "new" / "raw_task_events" /
                              "part.csv.gz").read_bytes(), b"raw-events")

    def test_rejects_incomplete_import(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dest, source = root / "dest", root / "source"
            make_run(dest, "old", "old")
            (source / "runs" / "incomplete").mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "missing config"):
                add_runs(dest, source)

    def test_rejects_replacement_of_a_different_run(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dest, source = root / "dest", root / "source"
            make_run(dest, "same", "original")
            make_run(source, "same", "changed")
            with self.assertRaisesRegex(ValueError, "already exists"):
                add_runs(dest, source)
            self.assertEqual((dest / "runs" / "same" / "metrics.json").read_text(), "original")

    def test_accepts_identical_run_twice(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dest, source = root / "dest", root / "source"
            make_run(dest, "same", "identical")
            make_run(source, "same", "identical")
            add_runs(dest, source)

    def test_publish_keeps_existing_and_imported_runs_with_conditional_write(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            files = {}
            for name in ("old", "new", "team"):
                directory = root / name
                make_run(directory, name, name)
                files[name] = root / f"{name}.zip"
                create_archive(directory, files[name])

            class Paginator:
                def paginate(self, **kwargs):
                    return [{"Contents": [{"Key": "runs/imports/team.zip"}]}]

            class S3:
                def get_object(self, **kwargs):
                    return {"Body": io.BytesIO(files["old"].read_bytes()), "ETag": '"original"'}

                def get_paginator(self, operation):
                    return Paginator()

                def download_file(self, bucket, key, destination):
                    shutil.copyfile(files["team" if "imports" in key else "new"], destination)

                def put_object(self, **kwargs):
                    self.etag = kwargs["IfMatch"]
                    self.archive = kwargs["Body"].read()

            s3 = S3()
            with patch("deploy.run_archives.boto3.client", return_value=s3):
                publish("bucket", "runs/history/new.zip")
            self.assertEqual(s3.etag, '"original"')
            merged = root / "merged.zip"
            merged.write_bytes(s3.archive)
            extract_archive(merged, root / "output")
            for name in ("old", "new", "team"):
                self.assertEqual((root / "output" / "runs" / name / "metrics.json").read_text(), name)


if __name__ == "__main__":
    unittest.main()
