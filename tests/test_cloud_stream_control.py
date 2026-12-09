import importlib.util
import io
import json
from pathlib import Path
import unittest
from unittest import mock

from botocore.exceptions import ClientError


path = Path(__file__).resolve().parents[1] / "src" / "cloud_stream_control.py"
spec = importlib.util.spec_from_file_location("cloud_stream_control", path)
control = importlib.util.module_from_spec(spec)
spec.loader.exec_module(control)


class CloudStreamControlTests(unittest.TestCase):
    def test_starts_one_task_with_conditional_lock(self):
        s3, ecs = mock.Mock(), mock.Mock()
        s3.get_object.side_effect = ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
        s3.put_object.side_effect = [{"ETag": '"lease"'}, {}]
        ecs.list_tasks.return_value = {"taskArns": []}
        ecs.describe_services.return_value = {
            "failures": [], "services": [{"taskDefinition": "task-definition",
                                          "networkConfiguration": {"awsvpcConfiguration": {}}}],
        }
        ecs.run_task.return_value = {"failures": [], "tasks": [{"taskArn": "task-1"}]}
        with mock.patch.object(control.boto3, "client", side_effect=[s3, ecs]):
            self.assertTrue(control.start_replay("bucket"))
        first, second = s3.put_object.call_args_list
        self.assertEqual(first.kwargs["IfNoneMatch"], "*")
        self.assertEqual(second.kwargs["IfMatch"], '"lease"')
        self.assertEqual(json.loads(second.kwargs["Body"])["task_arn"], "task-1")
        ecs.run_task.assert_called_once()

    def test_existing_running_task_is_not_restarted(self):
        s3, ecs = mock.Mock(), mock.Mock()
        s3.get_object.return_value = {
            "ETag": '"old"', "Body": io.BytesIO(json.dumps({
                "task_arn": "task-1", "requested_at": "2026-01-01T00:00:00+00:00",
            }).encode()),
        }
        ecs.describe_tasks.return_value = {"failures": [], "tasks": [{"lastStatus": "RUNNING"}]}
        with mock.patch.object(control.boto3, "client", side_effect=[s3, ecs]):
            self.assertFalse(control.start_replay("bucket"))
        ecs.run_task.assert_not_called()
        s3.put_object.assert_not_called()

    def test_concurrent_request_does_not_start_another_task(self):
        s3, ecs = mock.Mock(), mock.Mock()
        s3.get_object.side_effect = ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
        s3.put_object.side_effect = ClientError({"Error": {"Code": "PreconditionFailed"}}, "PutObject")
        with mock.patch.object(control.boto3, "client", side_effect=[s3, ecs]):
            self.assertFalse(control.start_replay("bucket"))
        ecs.run_task.assert_not_called()

    def test_completed_task_can_be_updated(self):
        s3, ecs = mock.Mock(), mock.Mock()
        s3.get_object.return_value = {
            "ETag": '"old"', "Body": io.BytesIO(json.dumps({
                "task_arn": "old-task", "requested_at": "2026-01-01T00:00:00+00:00",
            }).encode()),
        }
        s3.put_object.side_effect = [{"ETag": '"lease"'}, {}]
        ecs.describe_tasks.return_value = {"failures": [], "tasks": [{"lastStatus": "STOPPED"}]}
        ecs.list_tasks.return_value = {"taskArns": []}
        ecs.describe_services.return_value = {
            "failures": [], "services": [{"taskDefinition": "task-definition",
                                          "networkConfiguration": {"awsvpcConfiguration": {}}}],
        }
        ecs.run_task.return_value = {"failures": [], "tasks": [{"taskArn": "new-task"}]}
        with mock.patch.object(control.boto3, "client", side_effect=[s3, ecs]):
            self.assertTrue(control.start_replay("bucket"))
        self.assertEqual(s3.put_object.call_args_list[0].kwargs["IfMatch"], '"old"')
        self.assertEqual(json.loads(s3.put_object.call_args_list[1].kwargs["Body"])["task_arn"], "new-task")

    def test_expired_missing_task_checks_for_other_running_replays(self):
        s3, ecs = mock.Mock(), mock.Mock()
        s3.get_object.return_value = {
            "ETag": '"old"', "Body": io.BytesIO(json.dumps({
                "task_arn": "old-task", "requested_at": "2026-01-01T00:00:00+00:00",
            }).encode()),
        }
        s3.put_object.side_effect = [{"ETag": '"lease"'}, {}]
        ecs.describe_tasks.return_value = {
            "failures": [{"arn": "old-task", "reason": "MISSING"}], "tasks": [],
        }
        ecs.list_tasks.return_value = {"taskArns": ["running-task"]}
        with mock.patch.object(control.boto3, "client", side_effect=[s3, ecs]):
            self.assertFalse(control.start_replay("bucket"))
        ecs.run_task.assert_not_called()
        self.assertEqual(json.loads(s3.put_object.call_args_list[1].kwargs["Body"])["task_arn"], "running-task")

    def test_recent_missing_task_is_not_restarted(self):
        from datetime import datetime, timezone
        s3, ecs = mock.Mock(), mock.Mock()
        s3.get_object.return_value = {
            "ETag": '"old"', "Body": io.BytesIO(json.dumps({
                "task_arn": "old-task", "requested_at": datetime.now(timezone.utc).isoformat(),
            }).encode()),
        }
        ecs.describe_tasks.return_value = {
            "failures": [{"arn": "old-task", "reason": "MISSING"}], "tasks": [],
        }
        with mock.patch.object(control.boto3, "client", side_effect=[s3, ecs]):
            self.assertFalse(control.start_replay("bucket"))
        s3.put_object.assert_not_called()
        ecs.run_task.assert_not_called()

    def test_expired_missing_task_can_start_a_new_replay(self):
        s3, ecs = mock.Mock(), mock.Mock()
        s3.get_object.return_value = {
            "ETag": '"old"', "Body": io.BytesIO(json.dumps({
                "task_arn": "old-task", "requested_at": "2026-01-01T00:00:00+00:00",
            }).encode()),
        }
        s3.put_object.side_effect = [{"ETag": '"lease"'}, {}]
        ecs.describe_tasks.return_value = {
            "failures": [{"arn": "old-task", "reason": "MISSING"}], "tasks": [],
        }
        ecs.list_tasks.return_value = {"taskArns": []}
        ecs.describe_services.return_value = {
            "failures": [], "services": [{"taskDefinition": "task-definition",
                                          "networkConfiguration": {"awsvpcConfiguration": {}}}],
        }
        ecs.run_task.return_value = {"failures": [], "tasks": [{"taskArn": "new-task"}]}
        with mock.patch.object(control.boto3, "client", side_effect=[s3, ecs]):
            self.assertTrue(control.start_replay("bucket"))
        ecs.run_task.assert_called_once()

    def test_stops_running_replay(self):
        s3, ecs = mock.Mock(), mock.Mock()
        s3.get_object.return_value = {"Body": io.BytesIO(json.dumps({"task_arn": "task-1"}).encode())}
        ecs.describe_tasks.return_value = {"failures": [], "tasks": [{"lastStatus": "RUNNING"}]}
        with mock.patch.object(control.boto3, "client", side_effect=[s3, ecs]):
            self.assertTrue(control.stop_replay("bucket"))
        ecs.stop_task.assert_called_once_with(cluster="default", task="task-1",
                                              reason="Stopped from the BurnRate dashboard")

    def test_stop_does_not_claim_to_stop_an_unassigned_or_stopped_task(self):
        s3, ecs = mock.Mock(), mock.Mock()
        s3.get_object.return_value = {"Body": io.BytesIO(b'{}')}
        with mock.patch.object(control.boto3, "client", return_value=s3):
            self.assertFalse(control.stop_replay("bucket"))
        s3.get_object.return_value = {"Body": io.BytesIO(b'{"task_arn": "task-1"}')}
        ecs.describe_tasks.return_value = {"failures": [], "tasks": [{"lastStatus": "STOPPED"}]}
        with mock.patch.object(control.boto3, "client", side_effect=[s3, ecs]):
            self.assertFalse(control.stop_replay("bucket"))
        ecs.stop_task.assert_not_called()

    def test_stop_surfaces_unexpected_ecs_errors(self):
        s3, ecs = mock.Mock(), mock.Mock()
        s3.get_object.return_value = {"Body": io.BytesIO(b'{"task_arn": "task-1"}')}
        ecs.describe_tasks.return_value = {"failures": [{"arn": "task-1", "reason": "OTHER"}], "tasks": []}
        with mock.patch.object(control.boto3, "client", side_effect=[s3, ecs]):
            with self.assertRaisesRegex(RuntimeError, "Unable to check replay task"):
                control.stop_replay("bucket")
        ecs.stop_task.assert_not_called()

    def test_clear_resets_shared_status_but_preserves_control_and_samples(self):
        s3, ecs = mock.Mock(), mock.Mock()
        old = json.dumps({"task_arn": "old-task", "requested_at": "2026-01-01T00:00:00+00:00"}).encode()
        s3.get_object.side_effect = [
            {"ETag": '"old"', "Body": io.BytesIO(old)},
            {"ETag": '"status"', "Body": io.BytesIO(b'{"run":"demo","totals":{"tasks":500}}')},
        ]
        s3.put_object.side_effect = [{"ETag": '"lease"'}, {}, {}]
        ecs.describe_tasks.return_value = {"failures": [], "tasks": [{"lastStatus": "STOPPED"}]}
        ecs.list_tasks.return_value = {"taskArns": []}
        with mock.patch.object(control.boto3, "client", side_effect=[s3, ecs]):
            self.assertTrue(control.clear_replay("bucket", "demo"))
        lease, status, release = s3.put_object.call_args_list
        self.assertEqual(lease.kwargs["IfMatch"], '"old"')
        self.assertEqual(status.kwargs["Key"], "live/status.json")
        self.assertEqual(status.kwargs["IfMatch"], '"status"')
        result = json.loads(status.kwargs["Body"])
        self.assertEqual(result["totals"], {"batches": 0, "tasks": 0, "flagged": 0})
        self.assertEqual((result["run"], result["state"], result["batches"], result["top"]),
                         ("demo", "stopped", [], []))
        self.assertEqual(release.kwargs["IfMatch"], '"lease"')
        self.assertEqual(release.kwargs["Body"], old)
        ecs.run_task.assert_not_called()

    def test_clear_requires_stopped_task(self):
        s3, ecs = mock.Mock(), mock.Mock()
        s3.get_object.return_value = {
            "ETag": '"old"', "Body": io.BytesIO(b'{"task_arn":"task-1","requested_at":"2026-01-01T00:00:00+00:00"}'),
        }
        ecs.describe_tasks.return_value = {"failures": [], "tasks": [{"lastStatus": "STOPPING"}]}
        with mock.patch.object(control.boto3, "client", side_effect=[s3, ecs]):
            self.assertFalse(control.clear_replay("bucket", "demo"))
        s3.put_object.assert_not_called()
        ecs.stop_task.assert_not_called()

    def test_clear_rejects_concurrent_start_and_releases_lock(self):
        s3, ecs = mock.Mock(), mock.Mock()
        s3.get_object.side_effect = ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
        s3.put_object.side_effect = [{"ETag": '"lease"'}, {}]
        ecs.list_tasks.return_value = {"taskArns": ["running-task"]}
        with mock.patch.object(control.boto3, "client", side_effect=[s3, ecs]):
            self.assertFalse(control.clear_replay("bucket", "demo"))
        self.assertEqual([x.kwargs["Key"] for x in s3.put_object.call_args_list],
                         ["live/control.json", "live/control.json"])
        self.assertEqual(json.loads(s3.put_object.call_args_list[-1].kwargs["Body"])["requested_at"],
                         "1970-01-01T00:00:00+00:00")

    def test_clear_does_not_overwrite_a_different_run(self):
        s3, ecs = mock.Mock(), mock.Mock()
        s3.get_object.side_effect = [
            ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject"),
            {"ETag": '"status"', "Body": io.BytesIO(b'{"run":"another"}')},
        ]
        s3.put_object.side_effect = [{"ETag": '"lease"'}, {}]
        ecs.list_tasks.return_value = {"taskArns": []}
        with mock.patch.object(control.boto3, "client", side_effect=[s3, ecs]):
            with self.assertRaisesRegex(RuntimeError, "replay run changed"):
                control.clear_replay("bucket", "demo")
        self.assertEqual([x.kwargs["Key"] for x in s3.put_object.call_args_list],
                         ["live/control.json", "live/control.json"])


if __name__ == "__main__":
    unittest.main()
