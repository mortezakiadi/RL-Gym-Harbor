"""Runner step 4: collect the trial into S3, Harbor-style, then delete the message.

Layout in S3 (one folder per trial, the same files Harbor writes in jobs/<trial>/):
  <suite>/trials/<task>/trial-NN/agent/trajectory.json
  <suite>/trials/<task>/trial-NN/gym/state_before.json, state_after.json
  <suite>/trials/<task>/trial-NN/verifier/reward.json
plus one small summary line per trial, which the metrics exporter and the
Stage 3 trainer read instead of opening every trajectory:
  <suite>/results/<task>__NN.json
"""
import json
import os
from pathlib import Path

import boto3

LOGS = Path(os.environ.get("LOGS_DIR", "/logs"))
BUCKET = os.environ["BUCKET"]
QUEUE_URL = os.environ["QUEUE_URL"]


def collect(task, result):
    s3 = boto3.client("s3")
    base = f"{task['suite']}/trials/{task['task_id']}/trial-{task['trial']:02d}"
    for f in LOGS.rglob("*.json"):
        rel = f.relative_to(LOGS).as_posix()
        if rel.startswith(".runner"):
            continue
        s3.upload_file(str(f), BUCKET, f"{base}/{rel}")
    summary = {**result, "suite": task["suite"], "task_id": task["task_id"], "trial": task["trial"],
               "model": task["model"], "policy_version": task.get("policy_version", 0),
               "group": task.get("group", task["task_id"]), "pod": os.environ.get("HOSTNAME")}
    s3.put_object(Bucket=BUCKET, Key=f"{task['suite']}/results/{task['task_id']}__{task['trial']:02d}.json",
                  Body=json.dumps(summary).encode())
    receipt = json.loads((LOGS / ".runner" / "message.json").read_text())["receipt"]
    boto3.client("sqs").delete_message(QueueUrl=QUEUE_URL, ReceiptHandle=receipt)
    print(f"[collect] uploaded s3://<bucket>/{base}/ and deleted the queue message")
