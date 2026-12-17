"""Runner step 1 (first init container): take ONE trial off the SQS queue.

Writes /logs/task.json for the gym and the agent. Keeps the SQS receipt
handle in /logs/.runner/ so the collect step can delete the message once the
results are safely in S3. If the pod dies before that, the message becomes
visible again after the visibility timeout and another pod runs the trial.
"""
import json
import os
from pathlib import Path

import boto3

LOGS = Path(os.environ.get("LOGS_DIR", "/logs"))
QUEUE_URL = os.environ["QUEUE_URL"]
INSTRUCTIONS = json.loads(Path("/app/instructions.json").read_text())

sqs = boto3.client("sqs")
msgs = []
for _ in range(3):                                   # KEDA may start a pod a moment early
    msgs = sqs.receive_message(QueueUrl=QUEUE_URL, MaxNumberOfMessages=1,
                               WaitTimeSeconds=10).get("Messages", [])
    if msgs:
        break
(LOGS / ".runner").mkdir(parents=True, exist_ok=True)
if not msgs:
    (LOGS / "task.json").write_text(json.dumps({"skip": True, "order_id": "none"}))
    print("queue empty: this pod will do nothing")
else:
    m = msgs[0]
    work = json.loads(m["Body"])
    task = {**work, **INSTRUCTIONS[work["task_id"]]}
    (LOGS / "task.json").write_text(json.dumps(task, indent=1))
    (LOGS / ".runner" / "message.json").write_text(json.dumps({"receipt": m["ReceiptHandle"]}))
    print(f"[fetch] suite={task['suite']} task={task['task_id']} trial={task['trial']} model={task['model']}")
