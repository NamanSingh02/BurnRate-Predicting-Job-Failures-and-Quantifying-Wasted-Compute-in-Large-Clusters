import json
import importlib.util
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from datetime import datetime, timezone
from botocore.exceptions import ClientError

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
        self.assertEqual(flagged, "0.0%")

    def test_report_comparisons_and_validation_are_driven_by_run_data(self):
        self.make_run("report_comparison", predictions=True)
        run = Path("runs") / "report_comparison"
        summary = json.loads((run / "data_summary.json").read_text())
        summary.update({"wasted_runtime_hours_all_attempts": 60,
                        "wasted_runtime_hours_final_attempt_only": 20})
        (run / "data_summary.json").write_text(json.dumps(summary))
        metrics = json.loads((run / "metrics.json").read_text())
        metrics["n_val"] = 1
        (run / "metrics.json").write_text(json.dumps(metrics))
        cost = json.loads((run / "cost_summary.json").read_text())
        cost["threshold_chosen_on"] = "validation"
        (run / "cost_summary.json").write_text(json.dumps(cost))
        pd.DataFrame({"recovery": [0.25, 0.5], "overhead": [0.05, 0.05],
                      "net_savings_share_of_waste": [-0.2, 0.1]}).to_csv(run / "sensitivity.csv", index=False)
        app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
        self.assertFalse(app.exception)
        values = {item.label: item.value for item in app.metric}
        self.assertEqual(values["All attempts"], "60 h")
        self.assertEqual(values["Final attempt only"], "20 h")
        self.assertEqual(values["Fit tasks"], "2")
        self.assertEqual(values["Validation tasks"], "1")
        self.assertEqual(values["Test tasks"], "2")
        self.assertTrue(any("3.00×" in item.value for item in app.caption))
        self.assertTrue(any("not strictly point-in-time" in item.value for item in app.caption))
        self.assertTrue(any("Spark SQL → Parquet" in item.value for item in app.caption))
        self.assertTrue(any("Spark MLlib" in item.value and "train" in item.value for item in app.caption))
        policies = next(table.value for table in app.table if table.value.index.name == "Policy")
        self.assertAlmostEqual(policies.loc["Selected threshold", "Net savings"], 28.8)
        self.assertAlmostEqual(policies.loc["Flag all", "Net savings"], 27.2)
        sensitivity = next(table.value for table in app.table if table.value.index.name == "Recovery")
        self.assertAlmostEqual(sensitivity.loc["25%", "5%"], -0.2)
        self.assertTrue(any("re-selected on validation" in item.value for item in app.caption))
        next(item for item in app.number_input if item.label == "$ per core-hour").set_value(0.08).run()
        policies = next(table.value for table in app.table if table.value.index.name == "Policy")
        self.assertAlmostEqual(policies.loc["Flag all", "Net savings"], 54.4)
        sensitivity = next(table.value for table in app.table if table.value.index.name == "Recovery")
        self.assertAlmostEqual(sensitivity.loc["25%", "5%"], -0.2)

    def test_overview_and_model_are_available_without_predictions(self):
        self.make_run("without_predictions", predictions=False)
        app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Test predictions are not available" in item.value for item in app.warning))
        self.assertTrue(any(item.label == "Labeled tasks" and item.value == "2" for item in app.metric))
        self.assertEqual(len(app.dataframe), 1)

    def test_local_replay_shows_the_threshold_used_for_scoring(self):
        self.make_run("local_replay", predictions=True)
        pd.DataFrame({"batch": [0], "tasks": [500], "flagged": [160],
                      "threshold": [0.12]}).to_csv(Path("runs") / "local_replay" / "stream_log.csv", index=False)
        app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Latest replay threshold: 0.12" in c.value for c in app.caption))

    def test_pipeline_shows_bounded_samples_and_matching_events(self):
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
        events = next(frame.value for frame in app.dataframe if "event_name" in frame.value.columns)
        self.assertEqual(len(events), 8)
        self.assertEqual(events.iloc[0]["event_name"], "SUBMIT")
        self.assertTrue(any("Independent examples" in item.value for item in app.markdown))
        next(button for button in app.button if button.label == "02 · Processed tasks").click().run()
        tasks = next(frame.value for frame in app.dataframe if "n_attempts" in frame.value.columns)
        self.assertEqual(tasks.iloc[0]["wasted_runtime_sec"], 12.5)
        next(button for button in app.button if button.label == "Find matching raw events").click().run()
        self.assertFalse(app.exception)
        matched = next(frame.value for frame in app.dataframe
                       if "event_name" in frame.value.columns and "priority" not in frame.value.columns)
        self.assertEqual(matched["event_name"].tolist(), ["SUBMIT", "SCHEDULE"])
        next(button for button in app.button if button.label == "03 · Predictions").click().run()
        predictions = next(frame.value for frame in app.dataframe if "predicted_risk" in frame.value.columns)
        self.assertEqual(predictions.iloc[0]["predicted_risk"], 0.8)
        self.assertIn("observed_label", predictions.columns)
        self.assertFalse(any("n_attempts" in frame.value.columns for frame in app.dataframe))
        next(button for button in app.button if button.label == "04 · Cost analysis").click().run()
        self.assertTrue(any(item.label == "Saved test-window waste" for item in app.metric))
        next(button for button in app.button if button.label == "05 · Historical replay").click().run()
        self.assertTrue(any("No replay sample has been saved" in item.value for item in app.info))
        next(button for button in app.button if button.label == "01 · Raw events").click().run()
        self.assertTrue(any("event_name" in frame.value.columns for frame in app.dataframe))

    def test_pipeline_uses_run_archived_raw_files_when_original_path_is_missing(self):
        self.make_run("archived_raw", predictions=True)
        run = Path("runs") / "archived_raw"
        config = json.loads((run / "config.json").read_text())
        config["events"] = "missing/*.csv.gz"
        (run / "config.json").write_text(json.dumps(config))
        raw = Path("data") / "processed" / "archived_raw" / "raw_task_events"
        raw.mkdir(parents=True)
        pd.DataFrame([[1000, 0, 42, 0, 0, 0, "user", 1, 2, 0.5, 0.2, 0.1, 0]]).to_csv(
            raw / "part-00000-of-00500.csv.gz", index=False, header=False
        )
        tasks = Path("data") / "processed" / "archived_raw" / "tasks"
        tasks.mkdir()
        pd.DataFrame({"task_id": ["42-0"], "job_id": [42], "task_index": [0]}).to_parquet(
            tasks / "part.parquet"
        )
        app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
        self.assertFalse(app.exception)
        events = next(frame.value for frame in app.dataframe if "event_name" in frame.value.columns)
        self.assertEqual(events.iloc[0]["event_name"], "SUBMIT")
        next(button for button in app.button if button.label == "02 · Processed tasks").click().run()
        next(button for button in app.button if button.label == "Find matching raw events").click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("alongside the same processed task" in item.value for item in app.caption))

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
            with mock.patch("cloud_stream_control.start_replay", return_value=True) as start, \
                 mock.patch("cloud_stream_control.stop_replay", return_value=True) as stop:
                app.run()
                start.assert_not_called()
                stop.assert_not_called()
                next(button for button in app.button if button.label == "05 · Historical replay").click().run()
                replay = next(frame.value for frame in app.dataframe if "risk" in frame.value.columns)
                self.assertEqual(replay.iloc[0]["job_id"], "42")
                self.assertTrue(any("Replay tasks scored: 10,000" in c.value for c in app.caption))
                start.assert_not_called()
                next(button for button in app.button if button.label == "Update replay").click().run()
                start.assert_called_once_with("example")
                next(button for button in app.button if button.label == "Stop replay").click().run()
                stop.assert_called_once_with("example")
        self.assertFalse(app.exception)
        self.assertTrue(any(m.label == "Tasks scored" and m.value == "10,000" for m in app.metric))
        self.assertEqual(client.get_object.call_args.kwargs["Key"], "live/status.json")

    def test_cloud_stream_shows_zero_counts_before_first_replay(self):
        self.make_run("demo_run", predictions=True)
        snapshot = {
            "run": "demo_run", "state": "stopped",
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "batches": [], "top": [], "totals": {"batches": 0, "tasks": 0, "flagged": 0},
        }
        client = mock.Mock()
        client.get_object.side_effect = lambda **kwargs: {"Body": io.BytesIO(json.dumps(snapshot).encode())}
        with mock.patch.dict(os.environ, {"BURNRATE_S3_BUCKET": "example"}), \
             mock.patch("boto3.client", return_value=client), \
             mock.patch("cloud_stream_control.start_replay") as start:
            app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
            start.assert_not_called()
        self.assertFalse(app.exception)
        values = {item.label: item.value for item in app.metric}
        self.assertEqual(values["Batches scored"], "0")
        self.assertEqual(values["Tasks scored"], "0")
        self.assertEqual(values["Tasks flagged"], "0")
        self.assertTrue(any("Waiting for the first scored batch" in item.value for item in app.info))

    def test_cloud_clear_button_requires_stop_and_shows_reset(self):
        self.make_run("demo_run", predictions=True)
        snapshot = {
            "run": "demo_run", "state": "running", "updated_at": datetime.now(timezone.utc).isoformat(),
            "batches": [{"batch": 1, "tasks": 500, "flagged": 20}],
            "totals": {"batches": 1, "tasks": 500, "flagged": 20}, "top": [],
        }
        client = mock.Mock()
        client.get_object.side_effect = lambda **kwargs: {"Body": io.BytesIO(json.dumps(snapshot).encode())}
        with mock.patch.dict(os.environ, {"BURNRATE_S3_BUCKET": "example"}), \
             mock.patch("boto3.client", return_value=client):
            app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
            with mock.patch("cloud_stream_control.clear_replay", return_value=False) as clear:
                next(button for button in app.button if button.label == "Clear live stream").click().run()
                clear.assert_called_once_with("example", "demo_run")
                self.assertTrue(any("Stop the replay" in item.value for item in app.info))
                def reset(bucket, run):
                    snapshot.update(state="stopped", batches=[], top=[],
                                    totals={"batches": 0, "tasks": 0, "flagged": 0})
                    return True
                clear.side_effect = reset
                next(button for button in app.button if button.label == "Clear live stream").click().run()
        self.assertFalse(app.exception)
        values = {item.label: item.value for item in app.metric}
        self.assertEqual([values[key] for key in ("Batches scored", "Tasks scored", "Tasks flagged")],
                         ["0", "0", "0"])

    def test_cloud_pipeline_does_not_show_another_runs_replay(self):
        self.make_run("selected_run", predictions=True)
        snapshot = {"run": "different_run", "top": [{"job_id": "wrong"}]}
        client = mock.Mock()
        client.get_object.side_effect = lambda **kwargs: {"Body": io.BytesIO(json.dumps(snapshot).encode())}
        with mock.patch.dict(os.environ, {"BURNRATE_S3_BUCKET": "example"}), \
             mock.patch("boto3.client", return_value=client):
            app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
            next(button for button in app.button if button.label == "05 · Historical replay").click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("cloud replay uses run different_run" in item.value for item in app.info))
        self.assertFalse(any("job_id" in frame.value.columns for frame in app.dataframe))

    def test_cloud_pipeline_prefers_saved_sample_for_selected_run(self):
        self.make_run("selected_run", predictions=True)
        client = mock.Mock()
        def get_object(**kwargs):
            if kwargs["Key"] == "live/runs/selected_run.json":
                snapshot = {"run": "selected_run", "top": [{"job_id": "42", "risk": "0.9"}]}
            else:
                snapshot = {"run": "different_run", "top": [{"job_id": "wrong"}]}
            return {"Body": io.BytesIO(json.dumps(snapshot).encode())}
        client.get_object.side_effect = get_object
        with mock.patch.dict(os.environ, {"BURNRATE_S3_BUCKET": "example"}), \
             mock.patch("boto3.client", return_value=client):
            app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
            next(button for button in app.button if button.label == "05 · Historical replay").click().run()
        self.assertFalse(app.exception)
        replay = next(frame.value for frame in app.dataframe if "risk" in frame.value.columns)
        self.assertEqual(replay.iloc[0]["job_id"], "42")

    def test_cloud_pipeline_falls_back_to_legacy_shared_snapshot(self):
        self.make_run("selected_run", predictions=True)
        client = mock.Mock()
        def get_object(**kwargs):
            if kwargs["Key"] != "live/status.json":
                raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
            return {"Body": io.BytesIO(json.dumps({
                "run": "selected_run", "state": "completed",
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "top": [{"job_id": "42", "risk": "0.9"}],
            }).encode())}
        client.get_object.side_effect = get_object
        with mock.patch.dict(os.environ, {"BURNRATE_S3_BUCKET": "example"}), \
             mock.patch("boto3.client", return_value=client):
            app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
            next(button for button in app.button if button.label == "05 · Historical replay").click().run()
        self.assertFalse(app.exception)
        replay = next(frame.value for frame in app.dataframe if "risk" in frame.value.columns)
        self.assertEqual(replay.iloc[0]["job_id"], "42")


if __name__ == "__main__":
    unittest.main()
