import tempfile
import unittest
import zipfile
from pathlib import Path

from deploy.start_dashboard import extract_archive


class SavedRunArchiveTests(unittest.TestCase):
    def test_extracts_a_complete_run(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / "run.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("runs/example/config.json", "{}")
                z.writestr("runs/example/metrics.json", "{}")
                z.writestr("data/processed/example/test_preds/part.parquet", "data")
            extract_archive(archive, root / "output")
            self.assertTrue((root / "output/data/processed/example/test_preds/part.parquet").is_file())

    def test_rejects_traversal_before_extracting_anything(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / "run.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("runs/example/config.json", "{}")
                z.writestr("runs/../../escape", "data")
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                extract_archive(archive, root / "output")
            self.assertFalse((root / "output/runs/example/config.json").exists())

    def test_rejects_missing_predictions(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / "run.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("runs/example/config.json", "{}")
                z.writestr("runs/example/metrics.json", "{}")
            with self.assertRaisesRegex(ValueError, "test predictions"):
                extract_archive(archive, root / "output")


if __name__ == "__main__":
    unittest.main()
