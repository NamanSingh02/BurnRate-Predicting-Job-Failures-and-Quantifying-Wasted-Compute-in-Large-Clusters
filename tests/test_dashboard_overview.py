import json
import base64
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
        self.assertIn("Cores per CPU unit", [item.label for item in app.sidebar.number_input])
        self.assertIn("Share of doomed compute saved when flagged",
                      [item.label for item in app.sidebar.slider])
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
        self.assertTrue(any("This policy is effectively flag-all." in item.value for item in app.warning))

    def test_overview_and_model_are_available_without_predictions(self):
        self.make_run("without_predictions", predictions=False)
        app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Test predictions are not available" in item.value for item in app.info))
        self.assertTrue(any(item.label == "Labeled tasks" and item.value == "2" for item in app.metric))
        self.assertEqual(len(app.dataframe), 1)
        self.assertTrue(any("raw input files recorded for this run are not available" in item.value
                            for item in app.info))
        app.radio[0].set_value("Processed tasks").run()
        self.assertTrue(any("processed task table is not available" in item.value for item in app.info))

    def test_slide_run_is_preferred_and_falls_back_to_newest(self):
        self.make_run("2026-12-05_newer", predictions=False)
        self.make_run("2026-12-03_0238_after_issue7_validation_cost", predictions=False)
        app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
        self.assertFalse(app.exception)
        run_selector = app.sidebar.selectbox[0]
        self.assertEqual(run_selector.value, "2026-12-03_0238_after_issue7_validation_cost")
        self.assertIn("used in slides", run_selector.options[1])
        self.assertTrue(all("2026-12-03_0238_after_issue7_validation_cost" in badge.value
                            for badge in app.get("badge")))
        (Path("runs") / "2026-12-03_0238_after_issue7_validation_cost" / "metrics.json").unlink()
        app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
        self.assertEqual(app.sidebar.selectbox[0].value, "2026-12-05_newer")

    def test_findings_use_run_data_and_verify_flag_all_comparison(self):
        self.make_run("findings_case", predictions=False)
        run = Path("runs") / "findings_case"
        summary = json.loads((run / "data_summary.json").read_text())
        summary.update({"wasted_runtime_hours_all_attempts": 60,
                        "wasted_runtime_hours_final_attempt_only": 20})
        (run / "data_summary.json").write_text(json.dumps(summary))
        cost = json.loads((run / "cost_summary.json").read_text())
        cost.update({"flagged_share_at_best": 0.99, "test_window_wasted_usd": 100,
                     "test_window_total_compute_usd": 200, "net_savings_usd_at_best": 39.5,
                     "assumptions": {"recovery": 0.5, "overhead": 0.05}})
        (run / "cost_summary.json").write_text(json.dumps(cost))
        app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
        self.assertFalse(app.exception)
        text = "\n".join(item.value for item in app.markdown)
        self.assertIn("1.4× the test base rate", text)
        self.assertIn("savings are close to flag-all", text)
        self.assertIn("3.00×", text)

        self.make_run("different_savings", predictions=False)
        different = Path("runs") / "different_savings" / "cost_summary.json"
        cost["net_savings_usd_at_best"] = 10
        different.write_text(json.dumps(cost))
        app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
        app.sidebar.selectbox[0].select("different_savings").run()
        self.assertTrue(any("savings differ from flag-all" in item.value for item in app.markdown))

    def test_available_model_figures_offer_enlargement(self):
        self.make_run("figure_example", predictions=False)
        figures = Path("runs") / "figure_example" / "figures"
        figures.mkdir()
        image = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/lX8AAAAASUVORK5CYII="
        )
        for name in ("02_pr_roc.png", "03_model_comparison.png", "07_calibration.png"):
            (figures / name).write_bytes(image)
        app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
        self.assertFalse(app.exception)
        labels = {button.label for button in app.button}
        self.assertIn("Enlarge precision-recall and ROC curves", labels)
        self.assertIn("Enlarge model comparison", labels)
        self.assertIn("Enlarge calibration", labels)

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
        self.assertEqual(len(events), 8)
        self.assertEqual(events.iloc[0]["event_name"], "SUBMIT")
        self.assertTrue(any("Independent examples" in item.value for item in app.markdown))
        app.radio[0].set_value("Processed tasks").run()
        tasks = next(frame.value for frame in app.dataframe if "n_attempts" in frame.value.columns)
        self.assertEqual(tasks.iloc[0]["wasted_runtime_sec"], 12.5)
        next(button for button in app.button if button.label == "Find matching raw events").click().run()
        self.assertFalse(app.exception)
        matched = next(frame.value for frame in app.dataframe
                       if "event_name" in frame.value.columns and "priority" not in frame.value.columns)
        self.assertEqual(matched["event_name"].tolist(), ["SUBMIT", "SCHEDULE"])
        self.assertTrue(any("alongside the same processed task" in item.value for item in app.caption))
        app.radio[0].set_value("Predictions").run()
        predictions = next(frame.value for frame in app.dataframe if "predicted_risk" in frame.value.columns)
        self.assertEqual(predictions.iloc[0]["predicted_risk"], 0.8)
        self.assertIn("observed_label", predictions.columns)
        self.assertFalse(any("n_attempts" in frame.value.columns for frame in app.dataframe))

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

    def test_model_views_handle_missing_fields_and_use_recorded_cold_start(self):
        self.make_run("model_details", predictions=False)
        path = Path("runs") / "model_details" / "metrics.json"
        metrics = json.loads(path.read_text())
        metrics.update({
            "extra_model": {"auc_pr": 0.4},
            "subsets": {"new_users_only": {"gbt": {"auc_roc": 0.3}}},
            "validation": {"gbt": {"auc_pr": 0.9}},
            "train_pos_rate": 0.1, "val_pos_rate": 0.2,
        })
        path.write_text(json.dumps(metrics))
        app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
        self.assertFalse(app.exception)
        model_table = next(item.value for item in app.dataframe if "Brier" in item.value.columns)
        self.assertIn("Extra Model", model_table["Model"].tolist())
        self.assertTrue(pd.isna(model_table.loc[model_table["Model"] == "Extra Model", "AUC-ROC"].iloc[0]))
        comparison = next(item.value for item in app.dataframe if "Validation AUC-PR" in item.value.columns)
        self.assertEqual(comparison.loc[comparison["Model"] == "Gradient-boosted trees",
                                        "Validation AUC-PR"].iloc[0], 0.9)
        self.assertTrue(any("Below chance for unseen users" in item.value for item in app.caption))

    def test_top_risk_and_oracle_policies_use_the_same_cost_formula(self):
        self.make_run("policy_example", predictions=True)
        path = Path("data") / "processed" / "policy_example" / "test_preds" / "part.parquet"
        predictions = pd.read_parquet(path)
        predictions["prob"] = [0.8, 0.8]
        predictions.to_parquet(path)
        app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
        self.assertFalse(app.exception)
        policies = next(table.value for table in app.table if table.value.index.name == "Policy")
        self.assertEqual(policies.loc["Top 1%", "Tasks flagged"], "50.0%")
        self.assertAlmostEqual(policies.loc["Top 1%", "Waste avoided"], 32)
        self.assertAlmostEqual(policies.loc["Top 1%", "Overhead"], 3.2)
        self.assertAlmostEqual(policies.loc["Top 1%", "Net savings"], 28.8)
        self.assertAlmostEqual(policies.loc["Oracle", "Net savings"], 28.8)
        self.assertAlmostEqual(policies.loc["Flag all", "Net savings"], 27.2)
        top = next(item for item in app.slider if item.label.startswith("Flag the top"))
        top.set_value(60).run()
        policies = next(table.value for table in app.table if table.value.index.name == "Policy")
        self.assertEqual(policies.loc["Selected top 60%", "Tasks flagged"], "100.0%")
        self.assertAlmostEqual(policies.loc["Selected top 60%", "Net savings"], 27.2)

    def test_incomplete_or_nonfinite_predictions_show_explanations(self):
        self.make_run("incomplete", predictions=True)
        path = Path("data") / "processed" / "incomplete" / "test_preds" / "part.parquet"
        predictions = pd.read_parquet(path)
        predictions.drop(columns=["cpu_req"]).to_parquet(path)
        app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertTrue(any("missing columns required" in item.value for item in app.info))
        self.make_run("nonfinite", predictions=True)
        path = Path("data") / "processed" / "nonfinite" / "test_preds" / "part.parquet"
        predictions.loc[0, "prob"] = float("nan")
        predictions.to_parquet(path)
        app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertTrue(any("non-finite scores" in item.value for item in app.warning))
        self.assertFalse(any(table.value.index.name == "Policy" for table in app.table))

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

    def test_local_replay_empty_state_has_commands_and_kafka_caveat(self):
        self.make_run("empty_replay", predictions=False)
        app = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertTrue(any("No replay batches are available yet" in item.value for item in app.info))
        self.assertTrue(any("File-based replay; Kafka path written but untested." in item.value
                            for item in app.caption))
        commands = "\n".join(item.value for item in app.code)
        self.assertIn("stream/stream_score.py --run empty_replay", commands)
        self.assertIn("stream/replay.py --run empty_replay", commands)
        self.assertIn("data/raw/real/task_events/*.csv.gz", commands)


if __name__ == "__main__":
    unittest.main()
