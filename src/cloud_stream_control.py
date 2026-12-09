"""Start and stop the shared cloud replay without overlapping requests."""

import argparse
from datetime import datetime, timezone
import json
import uuid

import boto3
from botocore.exceptions import ClientError


CONTROL_KEY = "live/control.json"
CLUSTER = "default"
SERVICE = "burnrate-stream"


def read_control(s3, bucket):
    try:
        return s3.get_object(Bucket=bucket, Key=CONTROL_KEY)
    except ClientError as error:
        if error.response["Error"]["Code"] not in ("NoSuchKey", "404"):
            raise
        return None


def start_replay(bucket):
    s3 = boto3.client("s3")
    ecs = boto3.client("ecs")
    current = read_control(s3, bucket)

    now = datetime.now(timezone.utc)
    if current:
        control = json.load(current["Body"])
        if control.get("task_arn"):
            result = ecs.describe_tasks(cluster=CLUSTER, tasks=[control["task_arn"]])
            missing = (not result["tasks"] and len(result["failures"]) == 1
                       and result["failures"][0].get("arn") == control["task_arn"]
                       and result["failures"][0].get("reason") == "MISSING")
            if missing:
                if (now - datetime.fromisoformat(control["requested_at"])).total_seconds() < 900:
                    return False
            elif result["failures"] or len(result["tasks"]) != 1:
                raise RuntimeError(f"Unable to check previous replay task: {result['failures']}")
            elif result["tasks"][0]["lastStatus"] != "STOPPED":
                return False
        elif (now - datetime.fromisoformat(control["requested_at"])).total_seconds() < 900:
            return False

    request_id = uuid.uuid4().hex
    control = {"request_id": request_id, "requested_at": now.isoformat()}
    condition = {"IfMatch": current["ETag"]} if current else {"IfNoneMatch": "*"}
    try:
        lease = s3.put_object(Bucket=bucket, Key=CONTROL_KEY, Body=json.dumps(control).encode(),
                              ContentType="application/json", **condition)
    except ClientError as error:
        if error.response["Error"]["Code"] in ("PreconditionFailed", "ConditionalRequestConflict", "412", "409"):
            return False
        raise

    existing = ecs.list_tasks(cluster=CLUSTER, family="burnrate-stream", desiredStatus="RUNNING")
    if existing["taskArns"]:
        control["task_arn"] = existing["taskArns"][0]
        started = False
    else:
        result = ecs.describe_services(cluster=CLUSTER, services=[SERVICE])
        if result["failures"] or len(result["services"]) != 1:
            raise RuntimeError(f"Unable to find the replay service: {result['failures']}")
        service = result["services"][0]
        result = ecs.run_task(
            cluster=CLUSTER, taskDefinition=service["taskDefinition"], launchType="FARGATE",
            networkConfiguration=service["networkConfiguration"], clientToken=request_id,
        )
        if result["failures"] or len(result["tasks"]) != 1:
            raise RuntimeError(f"Unable to start the replay task: {result['failures']}")
        control["task_arn"] = result["tasks"][0]["taskArn"]
        started = True
    s3.put_object(Bucket=bucket, Key=CONTROL_KEY, Body=json.dumps(control).encode(),
                  ContentType="application/json", IfMatch=lease["ETag"])
    return started


def stop_replay(bucket):
    s3 = boto3.client("s3")
    current = read_control(s3, bucket)
    if current is None:
        return False
    control = json.load(current["Body"])
    task = control.get("task_arn")
    if not task:
        return False
    ecs = boto3.client("ecs")
    result = ecs.describe_tasks(cluster=CLUSTER, tasks=[task])
    missing = (not result["tasks"] and len(result["failures"]) == 1
               and result["failures"][0].get("arn") == task
               and result["failures"][0].get("reason") == "MISSING")
    if missing:
        return False
    if result["failures"] or len(result["tasks"]) != 1:
        raise RuntimeError(f"Unable to check replay task: {result['failures']}")
    if result["tasks"][0]["lastStatus"] in ("STOPPED", "STOPPING"):
        return False
    ecs.stop_task(cluster=CLUSTER, task=task, reason="Stopped from the BurnRate dashboard")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bucket", required=True)
    args = parser.parse_args()
    if start_replay(args.bucket):
        print("Started one cloud replay.")
    else:
        print("A cloud replay is already starting or running.")
