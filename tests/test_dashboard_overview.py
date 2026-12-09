import json
import importlib.util
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from datetime import datetime, timezone

HAS_DASHBOARD_DEPS = all(importlib.util.find_spec(name) for name in ("pandas", "pyarrow", "pyspark", "streamlit"))
if HAS_DASHBOARD_DEPS:
    import pandas as pd
    from streamlit.testing.v1 import AppTest


DASHBOARD = Path(__file__).resolve().parents[1] / "src" / "dashboard.py"


@unittest.skipUnless(HAS_DASHBOARD_DEPS, "dashboard dependencies are not installed")
class DashboardOverviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.previous_cwd = os.getcwd()
        os.chdir(self.temp.name)

    def tearDown(self):
        os.chdir(self.previous_cwd)
        self.temp.cleanup()

    def make_run(self, name, predictions):
        run = Path("runs") / name
        run.mkdir(parents=True)
        files = {
            "config.json": {"run": name, "n_files": 2, "git_commit": "a" * 40},
            "data_summary.json": {"events_total": 10, "tasks": 2, "label_rate": 0.5},
            "metrics.json": {"n_train": 2, "n_test": 2, "test_pos_rate": 0.5,
                             "gbt": {"auc_roc": 0.8, "auc_pr": 0.7}},
            "cost_summary.json": {"best_threshold": 0.5, "test_window_wasted_usd": 21,
                                  "cpu_source": "measured usage where available, else requested"},
        }
        for filename, data in files.items():
            (run / filename).write_text(json.dumps(data))
        if predictions:
            path = Path("data") / "processed" / name / "test_preds"
            path.mkdir(parents=True)
            pd.DataFrame({
                "label": [1, 0], "prob": [0.8, 0.1], "cpu_req": [0.5, 0.25],
                "runtime_sec": [360000, 360000], "wasted_runtime_sec": [360000, 0],
            }).to_parquet(path / "part.parquet")

    def test_interactive_estimate_and_saved_cost_stay_separate(self):
        self.make_run("with_predictions", predictions=True)
        app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
        self.assertFalse(app.exception)
        waste = [metric.value for metric in app.metric if metric.label == "Test-window waste"]
        self.assertEqual(waste, ["$64", "$21"])
        price = next(item for item in app.number_input if item.label == "$ per core-hour")
        price.set_value(0.08).run()
        self.assertFalse(app.exception)
        waste = [metric.value for metric in app.metric if metric.label == "Test-window waste"]
        self.assertEqual(waste, ["$128", "$21"])
        threshold = next(item for item in app.slider if item.label.startswith("Flag a task"))
        threshold.set_value(0.9).run()
        flagged = next(item.value for item in app.metric if item.label == "Tasks flagged")
        self.assertEqual(flagged, "0%")

    def test_overview_and_model_are_available_without_predictions(self):
        self.make_run("without_predictions", predictions=False)
        app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Test predictions are not available" in item.value for item in app.warning))
        self.assertTrue(any(item.label == "Labeled tasks" and item.value == "2" for item in app.metric))
        self.assertEqual(len(app.dataframe), 1)

    def test_cloud_stream_displays_shared_scoring_results(self):
        self.make_run("with_predictions", predictions=True)
        snapshot = {
            "run": "with_predictions", "state": "running",
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "batches": [{"batch": "0", "tasks": "500", "flagged": "12"}],
            "totals": {"batches": 20, "tasks": 10000, "flagged": 240},
            "top": [{"job_id": "42", "risk": "0.9"}],
        }
        client = mock.Mock()
        client.get_object.side_effect = lambda **kwargs: {"Body": io.BytesIO(json.dumps(snapshot).encode())}
        with mock.patch.dict(os.environ, {"BURNRATE_S3_BUCKET": "example"}), \
             mock.patch("boto3.client", return_value=client):
            app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
            with mock.patch("cloud_stream_control.start_replay", return_value=True) as start:
                app.run()
                start.assert_not_called()
                next(button for button in app.button if button.label == "Update replay").click().run()
                start.assert_called_once_with("example")
        self.assertFalse(app.exception)
        self.assertTrue(any(m.label == "Tasks scored" and m.value == "10,000" for m in app.metric))
        self.assertEqual(client.get_object.call_args.kwargs["Key"], "live/status.json")


if __name__ == "__main__":
    unittest.main()
