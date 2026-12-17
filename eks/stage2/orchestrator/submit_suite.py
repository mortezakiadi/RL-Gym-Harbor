"""The orchestrator for Stage 2: fills the queue. One SQS message = one trial.

It does not start any pods. It only says WHAT should run. KEDA watches the
queue depth and starts sandbox Jobs to drain it. That split ("what should run"
versus "what is running") gives retries, backpressure and priorities for free.

Example: 100 eval tasks x 5 trials each = 500 messages, one submission.
  python submit_suite.py --suite eval-base --split eval --trials 5 --model Qwen/Qwen2.5-0.5B-Instruct
"""
import argparse
import json
import os
from pathlib import Path

import boto3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--split", default="eval")
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--hint", default="", help="optional system prompt for the agent (harness variant)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N tasks (0 = all)")
    args = ap.parse_args()

    tasks = json.loads(Path("/app/instructions.json").read_text())
    ids = [t for t, v in tasks.items() if v["split"] == args.split]
    if args.limit:
        ids = ids[:args.limit]
    sqs = boto3.client("sqs")
    url = os.environ["QUEUE_URL"]
    batch, sent = [], 0
    for tid in ids:
        for trial in range(args.trials):
            body = {"suite": args.suite, "task_id": tid, "trial": trial, "model": args.model,
                    "group": tid, "policy_version": 0}
            if args.hint:
                body["system_hint"] = args.hint
            batch.append({"Id": str(len(batch)), "MessageBody": json.dumps(body)})
            if len(batch) == 10:
                sqs.send_message_batch(QueueUrl=url, Entries=batch)
                sent, batch = sent + 10, []
    if batch:
        sqs.send_message_batch(QueueUrl=url, Entries=batch)
        sent += len(batch)
    print(f"submitted {sent} trials ({len(ids)} tasks x {args.trials}) for suite {args.suite}")


if __name__ == "__main__":
    main()
