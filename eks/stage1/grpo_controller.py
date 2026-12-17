"""The GRPO controller: orchestrator AND trainer for Stage 1.

It runs as one pod inside the cluster. Each GRPO iteration it:
  1. writes the current policy to S3 as policy/vNNNN.json
  2. creates one Indexed Job per task; each Job runs GROUP_SIZE trial pods
     (one pod = one episode), so one Job = one GRPO group
  3. waits until every trial of every group has uploaded rollout.json to S3
  4. runs the lab's GRPO math on those groups and gets a new policy

The GRPO math is the lab's own function (grpo_update_from_groups), unchanged.
Only the plumbing differs from the laptop: episodes run as pods, and results
travel through S3 instead of a Python list.
"""
import copy
import csv
import io
import json
import os
import sys
import time

import boto3
import numpy as np
import yaml
from kubernetes import client, config

sys.path.insert(0, "/app/lab")
from gym_mini import TASKS                              # noqa: E402
from grpo import grpo_update_from_groups                # noqa: E402
from harbor_mini import run_trial                       # noqa: E402
from policy import ACTIONS, OBSERVATIONS, TablePolicy   # noqa: E402

BUCKET = os.environ["BUCKET"]
RUN = os.environ.get("RUN_ID", "stage1-run")
IMAGE = os.environ["IMAGE"]
NAMESPACE = os.environ.get("NAMESPACE", "rl-lab")
ITERATIONS = int(os.environ.get("ITERATIONS", "400"))
GROUP_SIZE = int(os.environ.get("GROUP_SIZE", "8"))
LR = float(os.environ.get("LR", "0.4"))
EVAL_EVERY = int(os.environ.get("EVAL_EVERY", "50"))
WAIT_SECONDS = int(os.environ.get("WAIT_SECONDS", "240"))

s3 = boto3.client("s3")
config.load_incluster_config()
batch = client.BatchV1Api()
with open("/app/manifests/trial-job.yaml") as f:
    TEMPLATE = yaml.safe_load(f)


def put(key, body):
    s3.put_object(Bucket=BUCKET, Key=f"{RUN}/{key}", Body=body.encode())


def save_policy(policy, version):
    put(f"policy/v{version:04d}.json", json.dumps(
        {"version": version, "logits": {o: v.tolist() for o, v in policy.logits.items()}}))


def submit_group(iteration, task_id):
    """One Indexed Job = one GRPO group = GROUP_SIZE trial pods for one task."""
    job = copy.deepcopy(TEMPLATE)
    job["metadata"]["generateName"] = f"trial-{task_id.lower()}-i{iteration:04d}-"
    job["metadata"]["labels"].update({"iteration": str(iteration), "task": task_id})
    job["spec"]["completions"] = GROUP_SIZE
    job["spec"]["parallelism"] = GROUP_SIZE
    c = job["spec"]["template"]["spec"]["containers"][0]
    c["image"] = IMAGE
    c["args"] = ["--bucket", BUCKET, "--run", RUN,
                 "--iteration", str(iteration), "--task", task_id]
    return batch.create_namespaced_job(NAMESPACE, job).metadata.name


def collect_groups(iteration):
    """Wait for every rollout.json of this iteration, then load them."""
    prefix = f"{RUN}/rollouts/iter-{iteration:04d}/"
    want = GROUP_SIZE * len(TASKS)
    deadline = time.time() + WAIT_SECONDS
    keys = []
    while time.time() < deadline:
        keys = []
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix):
            keys += [o["Key"] for o in page.get("Contents", []) if o["Key"].endswith("rollout.json")]
        if len(keys) >= want:
            break
        time.sleep(0.5)
    groups = {t["id"]: [] for t in TASKS}
    for k in keys:
        rec = json.loads(s3.get_object(Bucket=BUCKET, Key=k)["Body"].read())
        groups[rec["task"]].append(rec)
    return groups, want - len(keys)


def evaluate(policy, n):
    """Fresh episodes with no learning, run inside this pod (same as the laptop)."""
    return float(np.mean([run_trial(policy, TASKS[i % len(TASKS)])["reward"] for i in range(n)]))


def policy_table(policy):
    lines = ["observation".ljust(12) + "".join(a.rjust(11) for a in ACTIONS)]
    for obs in OBSERVATIONS:
        lines.append(obs.ljust(12) + "".join(f"{p:11.2f}" for p in policy.probs(obs)))
    return "\n".join(lines)


def main():
    policy = TablePolicy(seed=0)
    metrics = []
    t_start = time.time()
    print("=" * 70)
    print(f"GRPO on EKS: {ITERATIONS} updates, {len(TASKS)} tasks, group size {GROUP_SIZE}")
    print(f"one pod per episode, one Indexed Job per group; results in s3://<bucket>/{RUN}/")
    print("=" * 70)
    print(f"before training: eval average reward {evaluate(policy, 200):.2f}", flush=True)

    for it in range(1, ITERATIONS + 1):
        t0 = time.time()
        save_policy(policy, it)                                     # 1
        jobs = [submit_group(it, t["id"]) for t in TASKS]           # 2
        groups, missing = collect_groups(it)                        # 3
        recs = [r for g in groups.values() for r in g]
        staleness = max(it - r["policy_version"] for r in recs) if recs else -1
        zero_var = sum(1 for g in groups.values()
                       if len(g) > 1 and np.std([r["reward"] for r in g]) < 1e-8)
        usable = [g for g in groups.values() if len(g) >= 2]
        batch_mean = grpo_update_from_groups(policy, usable, lr=LR)  # 4
        row = {"iteration": it, "batch_mean_reward": round(batch_mean, 4),
               "trials": len(recs), "missing_trials": missing,
               "zero_variance_groups": zero_var, "max_staleness": staleness,
               "seconds": round(time.time() - t0, 2), "eval_reward": ""}
        if it % EVAL_EVERY == 0 or it == ITERATIONS:
            row["eval_reward"] = round(evaluate(policy, 120), 4)
            print(f"  after {it:4d} updates: eval average reward {row['eval_reward']:.2f}"
                  f"   (last batch {batch_mean:.2f}, {len(recs)} pods, "
                  f"{row['seconds']:.1f}s/iteration)", flush=True)
        elif it % 10 == 0:
            print(f"  iter {it:4d}: batch reward {batch_mean:.2f}  pods {len(recs)}  "
                  f"missing {missing}  zero-var groups {zero_var}  staleness {staleness}  "
                  f"{row['seconds']:.1f}s  last job {jobs[-1]}", flush=True)
        metrics.append(row)
        if it % 10 == 0 or it == ITERATIONS:
            buf = io.StringIO()
            w = csv.DictWriter(buf, fieldnames=list(row))
            w.writeheader()
            w.writerows(metrics)
            put("metrics.csv", buf.getvalue())

    save_policy(policy, ITERATIONS + 1)
    final = evaluate(policy, 200)
    table = policy_table(policy)
    pods = sum(m["trials"] for m in metrics)
    minutes = round((time.time() - t_start) / 60, 1)
    print("=" * 70)
    print(f"AFTER TRAINING: eval average reward {final:.2f}")
    print(f"total wall time {minutes} min, {pods} trial pods")
    print("The learned policy, printed as P(tool | observation):")
    print(table, flush=True)
    put("summary.json", json.dumps({"final_eval_reward": final, "iterations": ITERATIONS,
                                    "group_size": GROUP_SIZE, "trial_pods": pods,
                                    "wall_minutes": minutes, "policy_table": table}, indent=2))


if __name__ == "__main__":
    main()
