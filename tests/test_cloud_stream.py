import importlib.util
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
        import json
        payload = json.loads(args["Body"])
        self.assertEqual(payload["run"], "test-run")
        self.assertEqual(payload["state"], "running")
        self.assertIn("updated_at", payload)

    def test_keeps_previous_results_until_the_next_cycle_has_batches(self):
        scorer = mock.Mock()
        scorer.poll.return_value = None
        replay = mock.Mock()
        replay.poll.return_value = 0
        with tempfile.TemporaryDirectory() as temp, \
             mock.patch.object(cloud_stream, "ROOT", Path(temp)), \
             mock.patch.object(cloud_stream.subprocess, "Popen", side_effect=[scorer, replay]), \
             mock.patch.object(cloud_stream, "read_complete_csv",
                               side_effect=[[], [{"tasks": "3000"}], []]), \
             mock.patch.object(cloud_stream, "publish") as publish, \
             mock.patch.object(cloud_stream.time, "sleep"), \
             mock.patch.object(cloud_stream.os, "killpg"):
            cloud_stream.replay_cycle()
        publish.assert_called_once_with("running", batches=[{"tasks": "3000"}], top=[])


if __name__ == "__main__":
    unittest.main()
