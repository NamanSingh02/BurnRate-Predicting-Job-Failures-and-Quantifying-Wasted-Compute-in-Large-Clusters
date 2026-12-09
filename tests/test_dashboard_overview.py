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
        self.assertEqual(flagged, "50.0%")
        flagged = [item.value for item in app.metric if item.label == "Tasks flagged"]
        self.assertEqual(flagged, ["50.0%", "0.0%"])
        precision = [item.value for item in app.metric if item.label == "Precision"]
        self.assertEqual(precision, ["100.0%", "n/a"])

    def test_confusion_matrix_uses_saved_threshold_and_scenario_shows_overhead(self):
        self.make_run("with_predictions", predictions=True)
        app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
        self.assertFalse(app.exception)
        matrix = app.table[0].value
        self.assertEqual(matrix.loc["Flagged", "Actually failed or evicted"], 1)
        self.assertEqual(matrix.loc["Flagged", "Actually not labeled as failed or evicted"], 0)
        self.assertEqual(matrix.loc["Not flagged", "Actually not labeled as failed or evicted"], 1)
        values = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(values["Waste avoided"], "$32")
        self.assertEqual(values["Intervention overhead"], "$3")
        self.assertEqual(values["Net savings"], "$29")
        policies = next(table.value for table in app.table if table.value.index.name == "Policy")
        self.assertAlmostEqual(policies.loc["Selected threshold", "Net savings"], 28.8)
        self.assertAlmostEqual(policies.loc["Flag all", "Net savings"], 27.2)
        self.assertEqual(policies.loc["Flag none", "Net savings"], 0)
        threshold = next(item for item in app.slider if item.label.startswith("Flag a task"))
        threshold.set_value(0.1).run()
        self.assertEqual(app.table[0].value.loc["Flagged", "Actually failed or evicted"], 1)
        self.assertEqual(app.table[0].value.loc["Flagged", "Actually not labeled as failed or evicted"], 0)
        self.assertTrue(any("flags every test task" in item.value for item in app.warning))

    def test_overview_and_model_are_available_without_predictions(self):
        self.make_run("without_predictions", predictions=False)
        app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Test predictions are not available" in item.value for item in app.warning))
        self.assertTrue(any(item.label == "Labeled tasks" and item.value == "2" for item in app.metric))
        self.assertEqual(len(app.dataframe), 1)
        self.assertTrue(any("raw input files recorded for this run are not available" in item.value
                            for item in app.info))
        self.assertTrue(any("processed task table is not available" in item.value for item in app.info))

    def test_pipeline_shows_bounded_real_samples_from_each_available_stage(self):
        self.make_run("pipeline_samples", predictions=True)
        run = Path("runs") / "pipeline_samples"
        config = json.loads((run / "config.json").read_text())
        config["events"] = str(Path("events") / "*.csv")
        (run / "config.json").write_text(json.dumps(config))
        Path("events").mkdir()
        rows = [[1000 + i, 0, 42, 0 if i == 1 else i, 0, 1 if i == 1 else 0,
                 "user", 1, 2, 0.5, 0.2, 0.1, 0]
                for i in range(12)]
        pd.DataFrame(rows).to_csv(Path("events") / "part.csv", index=False, header=False)
        task_path = Path("data") / "processed" / "pipeline_samples" / "tasks"
        task_path.mkdir()
        pd.DataFrame({"task_id": ["42-0"], "job_id": [42], "task_index": [0],
                      "n_attempts": [2], "label": [1],
                      "wasted_runtime_sec": [12.5]}).to_parquet(task_path / "part.parquet")
        app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
        self.assertFalse(app.exception)
        frames = [frame.value for frame in app.dataframe]
        events = next(frame for frame in frames if "event_name" in frame.columns)
        tasks = next(frame for frame in frames if "n_attempts" in frame.columns)
        predictions = next(frame for frame in frames if "predicted_risk" in frame.columns)
        self.assertEqual(len(events), 8)
        self.assertEqual(events.iloc[0]["event_name"], "SUBMIT")
        self.assertEqual(tasks.iloc[0]["wasted_runtime_sec"], 12.5)
        self.assertEqual(predictions.iloc[0]["predicted_risk"], 0.8)
        self.assertIn("observed_label", predictions.columns)
        self.assertTrue(any("independent examples" in item.value for item in app.markdown))
        next(button for button in app.button if button.label == "Find matching raw events").click().run()
        self.assertFalse(app.exception)
        matched = next(frame.value for frame in app.dataframe
                       if "event_name" in frame.value.columns and "priority" not in frame.value.columns)
        self.assertEqual(matched["event_name"].tolist(), ["SUBMIT", "SCHEDULE"])
        self.assertTrue(any("alongside the same processed task" in item.value for item in app.caption))

    def test_sensitivity_and_best_model_come_from_saved_run(self):
        self.make_run("sensitivity_example", predictions=True)
        run = Path("runs") / "sensitivity_example"
        metrics = json.loads((run / "metrics.json").read_text())
        metrics["n_val"] = 1
        metrics["baseline_user_rate"] = {"auc_roc": 0.9, "auc_pr": 0.85}
        (run / "metrics.json").write_text(json.dumps(metrics))
        pd.DataFrame({"recovery": [0.25, 0.5], "overhead": [0.05, 0.05],
                      "net_savings_share_of_waste": [-0.2, 0.1]}).to_csv(run / "sensitivity.csv", index=False)
        app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertTrue(any("User-rate baseline (0.850)" in item.value for item in app.info))
        sensitivity = next(table.value for table in app.table if table.value.index.name == "Recovery")
        self.assertAlmostEqual(sensitivity.loc["25%", "5%"], -0.2)
        self.assertAlmostEqual(sensitivity.loc["50%", "5%"], 0.1)

    def test_nearly_all_flagged_is_not_displayed_as_all(self):
        self.make_run("nearly_all", predictions=True)
        path = Path("data") / "processed" / "nearly_all" / "test_preds" / "part.parquet"
        pd.DataFrame({
            "label": [1] * 10001, "prob": [0.8] * 10000 + [0.1], "cpu_req": [0.5] * 10001,
            "runtime_sec": [1] * 10001, "wasted_runtime_sec": [1] * 10001,
        }).to_parquet(path)
        app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
        self.assertFalse(app.exception)
        flagged = [item.value for item in app.metric if item.label == "Tasks flagged"]
        self.assertEqual(flagged, ["<100%", "<100%"])
        self.assertFalse(any("every test task" in item.value for item in app.warning))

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
        self.assertTrue(any("Last status update:" in item.value for item in app.caption))
        self.assertEqual(client.get_object.call_args.kwargs["Key"], "live/status.json")

    def test_local_replay_displays_file_update_without_claiming_scorer_is_running(self):
        self.make_run("with_predictions", predictions=True)
        (Path("runs") / "with_predictions" / "stream_log.csv").write_text(
            "batch,tasks,flagged\n0,2,1\n", encoding="utf-8"
        )
        app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertTrue(any("does not indicate whether the scorer is running" in item.value
                            for item in app.caption))
        self.assertTrue(any("may include repeated events" in item.value for item in app.caption))


if __name__ == "__main__":
    unittest.main()
