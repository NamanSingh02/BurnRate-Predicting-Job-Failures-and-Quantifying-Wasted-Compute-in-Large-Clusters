import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy"))
with mock.patch.dict(os.environ, {"BURNRATE_STREAM_RUN": "test-run", "BURNRATE_S3_BUCKET": "test-bucket"}):
    spec = importlib.util.spec_from_file_location("cloud_stream", ROOT / "deploy" / "cloud_stream.py")
    cloud_stream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cloud_stream)


class CloudStreamTests(unittest.TestCase):
    def test_reads_only_complete_batch_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "log.csv"
            path.write_text("batch,tasks,flagged\n0,500,40\n1,50", encoding="utf-8")
            self.assertEqual(cloud_stream.read_complete_csv(path),
                             [{"batch": "0", "tasks": "500", "flagged": "40"}])

    def test_publishes_run_and_status(self):
        client = mock.Mock()
        with mock.patch.object(cloud_stream.boto3, "client", return_value=client):
            cloud_stream.publish("running", batches=[])
        args = client.put_object.call_args.kwargs
        self.assertEqual(args["Bucket"], "test-bucket")
        self.assertEqual(args["Key"], "live/status.json")
        payload = json.loads(args["Body"])
        self.assertEqual(payload["run"], "test-run")
        self.assertEqual(payload["state"], "running")
        self.assertIn("updated_at", payload)

    def test_persists_nonempty_replay_sample_by_run(self):
        client = mock.Mock()
        with mock.patch.object(cloud_stream.boto3, "client", return_value=client):
            cloud_stream.publish("completed", top=[{"job_id": "42", "risk": "0.9"}])
        calls = client.put_object.call_args_list
        self.assertEqual([call.kwargs["Key"] for call in calls],
                         ["live/runs/test-run.json", "live/status.json"])
        self.assertEqual(json.loads(calls[0].kwargs["Body"])["top"][0]["job_id"], "42")

    def test_keeps_previous_results_until_the_next_cycle_has_batches(self):
        scorer = mock.Mock()
        scorer.poll.return_value = None
        replay = mock.Mock()
        replay.poll.return_value = 0
        with tempfile.TemporaryDirectory() as temp, \
             mock.patch.object(cloud_stream, "ROOT", Path(temp)), \
             mock.patch.object(cloud_stream.subprocess, "Popen", side_effect=[scorer, replay]) as popen, \
             mock.patch.object(cloud_stream, "read_complete_csv",
                               side_effect=[[], [{"batch": "0", "tasks": "3000", "flagged": "12"}], []]), \
             mock.patch.object(cloud_stream, "publish") as publish, \
             mock.patch.object(cloud_stream.time, "sleep"), \
             mock.patch.object(cloud_stream.os, "killpg"):
            progress = {"batches": [{"batch": 1, "tasks": "500", "flagged": "3"}],
                        "top": [], "totals": {"batches": 1, "tasks": 500, "flagged": 3}}
            cloud_stream.replay_cycle(progress)
        self.assertEqual(progress["totals"], {"batches": 2, "tasks": 3500, "flagged": 15})
        self.assertEqual([row["batch"] for row in progress["batches"]], [1, 2])
        command = popen.call_args_list[0].args[0]
        self.assertEqual(command[command.index("--threshold") + 1], "0.17")
        publish.assert_called_once_with("running", **progress)

    def test_restores_progress_and_bounds_recent_batches(self):
        batches = [{"batch": n, "tasks": "500", "flagged": "1"} for n in range(60)]
        snapshot = {"run": "test-run", "batches": batches, "top": [{"risk": "0.9"}],
                    "totals": {"batches": 60, "tasks": 30000, "flagged": 60}}
        client = mock.Mock()
        client.get_object.return_value = {"Body": io.BytesIO(json.dumps(snapshot).encode())}
        with mock.patch.object(cloud_stream.boto3, "client", return_value=client):
            progress = cloud_stream.load_progress()
        self.assertEqual(progress["totals"], snapshot["totals"])
        self.assertEqual(len(progress["batches"]), 50)
        self.assertEqual(progress["batches"][0]["batch"], 10)
        self.assertEqual(progress["top"], snapshot["top"])

    def test_worker_repeats_until_stopped_and_persists_last_results(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "runs" / "test-run").mkdir(parents=True)
            (root / "runs" / "test-run" / "metrics.json").write_text("{}")
            (root / "data" / "processed" / "test-run" / "model_gbt").mkdir(parents=True)
            progress = {"batches": [], "top": [], "totals": {"batches": 0, "tasks": 0, "flagged": 0}}
            with mock.patch.object(cloud_stream, "ROOT", root), \
                 mock.patch.dict(os.environ, {"BURNRATE_S3_KEY": "runs/archive.zip"}), \
                 mock.patch.object(cloud_stream, "load_progress", return_value=progress), \
                 mock.patch.object(cloud_stream, "publish") as publish, \
                 mock.patch.object(cloud_stream.boto3, "client"), \
                 mock.patch.object(cloud_stream, "extract_archive"), \
                 mock.patch.object(cloud_stream, "download_events"), \
                 mock.patch.object(cloud_stream.signal, "signal") as signal_handler, \
                 mock.patch.object(cloud_stream, "replay_cycle",
                                   side_effect=[None, None, cloud_stream.ReplayStopped()]) as replay:
                cloud_stream.main()
            self.assertEqual(replay.call_count, 3)
            self.assertEqual(signal_handler.call_args.args[0], cloud_stream.signal.SIGTERM)
            with self.assertRaises(cloud_stream.ReplayStopped):
                signal_handler.call_args.args[1](None, None)
            self.assertEqual([call.args[0] for call in publish.call_args_list], ["starting", "stopped"])
            self.assertEqual(publish.call_args.kwargs, progress)


if __name__ == "__main__":
    unittest.main()
