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


if __name__ == "__main__":
    unittest.main()
