"""One trial pod = one episode + one grading. This is the runner's job on EKS.

The pod is started by a Kubernetes Job that the GRPO controller creates.
It does exactly what Harbor does for one trial:
  1. read the current policy (the "model") from S3
  2. set up a clean gym world and let the policy act in it
  3. run the verifier on the evidence
  4. upload the trajectory and the reward, in Harbor's jobs/ layout, to S3

Inputs come from arguments and from JOB_COMPLETION_INDEX, which Kubernetes
sets for each pod of an Indexed Job (0..7 for a group of 8).
"""
import argparse
import hashlib
import json
import os
import socket
import sys

import boto3
import numpy as np

sys.path.insert(0, "/app/lab")                 # the lab's part1 code
from gym_mini import TASKS                      # noqa: E402
from harbor_mini import run_trial               # noqa: E402
from policy import TablePolicy                  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--run", required=True)          # e.g. run-001
    ap.add_argument("--iteration", type=int, required=True)
    ap.add_argument("--task", required=True)          # e.g. ship-O-2
    args = ap.parse_args()

    index = int(os.environ.get("JOB_COMPLETION_INDEX", "0"))
    s3 = boto3.client("s3")

    # 1. The policy this trial must use: the version the controller just wrote.
    policy_key = f"{args.run}/policy/v{args.iteration:04d}.json"
    saved = json.loads(s3.get_object(Bucket=args.bucket, Key=policy_key)["Body"].read())

    # Every pod needs its own random seed, or all 8 episodes in a group would
    # be identical and GRPO would learn nothing from the group.
    seed = int(hashlib.sha256(f"{args.run}/{args.iteration}/{args.task}/{index}"
                              .encode()).hexdigest()[:8], 16)
    policy = TablePolicy(seed=seed)
    policy.logits = {obs: np.array(v) for obs, v in saved["logits"].items()}

    # 2 + 3. One episode and its grade, using the lab's own runner and verifier.
    task = next(t for t in TASKS if t["id"] == args.task)
    out_dir = "/tmp/trial"
    result = run_trial(policy, task, out_dir=out_dir)

    # 4. Upload. Same file names as Harbor's jobs/<trial>/ folder ...
    prefix = (f"{args.run}/rollouts/iter-{args.iteration:04d}/"
              f"{args.task}/trial-{index:02d}")
    for rel in ("agent/trajectory.json", "verifier/reward.json"):
        s3.upload_file(f"{out_dir}/{rel}", args.bucket, f"{prefix}/{rel}")

    # ... plus one training record: the same steps WITH the probabilities the
    # policy used, so the trainer can compute GRPO gradients without re-running.
    record = {
        "policy_version": saved["version"],
        "task": args.task,
        "trial": index,
        "pod": socket.gethostname(),
        "reward": result["reward"],
        "reason": result["reason"],
        "trajectory": [{"observation": t["observation"], "action": t["action"],
                        "tool": t["tool"], "probs": [float(p) for p in t["probs"]]}
                       for t in result["trajectory"]],
    }
    s3.put_object(Bucket=args.bucket, Key=f"{prefix}/rollout.json",
                  Body=json.dumps(record).encode())

    tools = " -> ".join(t["tool"] for t in result["trajectory"])
    print(f"[trial] iter={args.iteration} task={args.task} trial={index} "
          f"policy=v{saved['version']} tools=[{tools}] reward={result['reward']} "
          f"({result['reason']})")


if __name__ == "__main__":
    main()
