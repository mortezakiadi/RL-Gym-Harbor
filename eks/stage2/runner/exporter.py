"""Metrics exporter: turns trial results in S3 into Prometheus metrics.

In RL infrastructure the reward metrics ARE the health metrics. This pod reads
the small per-trial summary files every 20 seconds and serves on :9100/metrics:

  rl_trials_total{suite}                    trials finished
  rl_mean_reward{suite}                     mean verifier reward
  rl_pass_rate{suite}                       share of trials with reward 1.0
  rl_mean_reward_by_weight{suite,bucket}    mean reward for light / medium / heavy orders
  rl_parse_error_rate{suite}                share of trials that ended on a broken tool call
  rl_lookup_first_rate{suite}               share of trials that called get_order first
  rl_zero_variance_group_share{suite}       share of groups where every trial scored the same
Stage 3 training metrics (written by the trainer under stage3/metrics/):
  rl_train_step, rl_train_mean_reward, rl_train_zero_variance_share,
  rl_policy_staleness, rl_weight_sync_seconds, rl_train_kl
"""
import json
import os
import time
from collections import defaultdict

import boto3
from prometheus_client import Gauge, start_http_server

BUCKET = os.environ["BUCKET"]
TRUTH = json.load(open("/app/ground_truth.json"))
s3 = boto3.client("s3")
seen, rows = set(), defaultdict(list)

G = {name: Gauge(name, doc, labels) for name, doc, labels in [
    ("rl_trials_total", "trials finished", ["suite"]),
    ("rl_mean_reward", "mean verifier reward", ["suite"]),
    ("rl_pass_rate", "share of trials with reward 1.0", ["suite"]),
    ("rl_mean_reward_by_weight", "mean reward by order weight bucket", ["suite", "bucket"]),
    ("rl_parse_error_rate", "share of trials ending on a broken tool call", ["suite"]),
    ("rl_lookup_first_rate", "share of trials that called get_order first", ["suite"]),
    ("rl_zero_variance_group_share", "share of groups where all trials scored the same", ["suite"]),
]}
T = {name: Gauge(name, doc) for name, doc in [
    ("rl_train_step", "latest GRPO step"), ("rl_train_mean_reward", "mean reward of the latest training batch"),
    ("rl_train_zero_variance_share", "zero-variance groups in the latest batch"),
    ("rl_policy_staleness", "trainer version minus the version that produced the rollouts"),
    ("rl_weight_sync_seconds", "seconds to publish and load the new weights into vLLM"),
    ("rl_train_kl", "KL to the base model in the latest step"),
]}


def bucket(w):
    return "light" if w <= 5 else "medium" if w <= 10 else "heavy"


def scan():
    pager = s3.get_paginator("list_objects_v2")
    newest_metrics = None
    for page in pager.paginate(Bucket=BUCKET):
        for o in page.get("Contents", []):
            k = o["Key"]
            if "/results/" in k and k not in seen:
                seen.add(k)
                if k.startswith("stage3/rollouts/"):
                    continue               # training rollouts: the trainer reports those
                r = json.loads(s3.get_object(Bucket=BUCKET, Key=k)["Body"].read())
                rows[r["suite"]].append(r)
            elif k.startswith("stage3/metrics/step-"):
                newest_metrics = max(newest_metrics or k, k)
    for suite, rs in rows.items():
        n = len(rs)
        G["rl_trials_total"].labels(suite).set(n)
        G["rl_mean_reward"].labels(suite).set(sum(r["reward"] for r in rs) / n)
        G["rl_pass_rate"].labels(suite).set(sum(r["reward"] == 1.0 for r in rs) / n)
        G["rl_parse_error_rate"].labels(suite).set(sum(r["parse_error"] for r in rs) / n)
        G["rl_lookup_first_rate"].labels(suite).set(sum(r["looked_up_first"] for r in rs) / n)
        by_b, groups = defaultdict(list), defaultdict(list)
        for r in rs:
            by_b[bucket(TRUTH[r["task_id"]]["weight_kg"])].append(r["reward"])
            groups[r["group"]].append(r["reward"])
        for b, v in by_b.items():
            G["rl_mean_reward_by_weight"].labels(suite, b).set(sum(v) / len(v))
        full = [g for g in groups.values() if len(g) > 1]
        if full:
            G["rl_zero_variance_group_share"].labels(suite).set(
                sum(1 for g in full if max(g) == min(g)) / len(full))
    if newest_metrics:
        m = json.loads(s3.get_object(Bucket=BUCKET, Key=newest_metrics)["Body"].read())
        T["rl_train_step"].set(m["step"])
        T["rl_train_mean_reward"].set(m["mean_reward"])
        T["rl_train_zero_variance_share"].set(m["zero_variance_share"])
        T["rl_policy_staleness"].set(m["max_staleness"])
        T["rl_weight_sync_seconds"].set(m["weight_sync_seconds"])
        T["rl_train_kl"].set(m.get("kl", 0.0))


if __name__ == "__main__":
    start_http_server(9100)
    while True:
        try:
            scan()
        except Exception as e:
            print("scan failed:", type(e).__name__, e, flush=True)
        time.sleep(20)
