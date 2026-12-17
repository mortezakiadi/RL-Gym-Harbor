"""Stage 3: the GRPO trainer that closes the loop.

The full RL loop on the cluster, one GRPO step at a time:
  1. publish   : save the current LoRA adapter to S3 and have vLLM load it
                 (Path A weight sync), as model "policy-vNNNN"
  2. rollouts  : put TASKS_PER_STEP x GROUP_SIZE trial messages on the SQS queue.
                 KEDA starts gVisor sandbox pods; each runs one multi-turn episode
                 (agent <-> gym over MCP, model calls to vLLM) and is graded by
                 the verifier. Results land in S3.
  3. learn     : read the graded trajectories, compute group-relative advantages,
                 and take one gradient step on exactly the tokens the model sampled.
  4. report    : write step metrics (reward, zero-variance groups, staleness,
                 weight-sync time, KL) to S3; the exporter puts them in Grafana.

The loop is synchronous: rollouts for step N always come from policy vN, so
staleness is 0 by design. We still measure it from the rollouts themselves,
because that is the number that breaks first when the loop is made asynchronous.

GRPO details (same idea as the lab's grpo.py, now on token log-probabilities):
  advantage A_i = (r_i - mean(r_group)) / (std(r_group) + eps)
  loss = - mean over sampled tokens of [ A_i * log p(token) ]  +  beta * KL(policy || base)
  One update per batch of fresh rollouts, so the PPO-style ratio is 1 and clipping
  never activates. KL uses the k3 estimator against the base model (LoRA disabled).
"""
import json
import os
import random
import time
import urllib.request

import boto3
import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

BUCKET = os.environ["BUCKET"]
QUEUE_URL = os.environ["QUEUE_URL"]
MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
STEPS = int(os.environ.get("STEPS", "30"))
TASKS_PER_STEP = int(os.environ.get("TASKS_PER_STEP", "8"))
GROUP_SIZE = int(os.environ.get("GROUP_SIZE", "8"))
LR = float(os.environ.get("LR", "5e-5"))
BETA = float(os.environ.get("BETA", "0.04"))
TEMPERATURE = float(os.environ.get("TEMPERATURE", "1.0"))
SYNC_URL = os.environ.get("SYNC_URL", "http://vllm-sync.rl-lab.svc:8001/sync")
WAIT_S = int(os.environ.get("WAIT_SECONDS", "900"))

s3, sqs = boto3.client("s3"), boto3.client("sqs")
INSTR = json.load(open("/app/instructions.json"))
TRAIN_TASKS = [t for t, v in INSTR.items() if v["split"] == "train"]
EVAL_TASKS = [t for t, v in INSTR.items() if v["split"] == "eval"]

tok = AutoTokenizer.from_pretrained(MODEL)
base = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).cuda()
model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, target_modules="all-linear",
                                        task_type="CAUSAL_LM"))
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)


def put_json(key, obj):
    s3.put_object(Bucket=BUCKET, Key=key, Body=json.dumps(obj, indent=1).encode())


def publish(version):
    """Path A weight sync: adapter -> S3 -> vLLM sidecar loads it."""
    t0 = time.time()
    d = f"/tmp/adapter-v{version:04d}"
    model.save_pretrained(d)
    for f in os.listdir(d):
        s3.upload_file(f"{d}/{f}", BUCKET, f"stage3/policy/v{version:04d}/{f}")
    req = urllib.request.Request(SYNC_URL, data=json.dumps({"version": version}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=300) as r:
        info = json.loads(r.read())
    return info["model"], round(time.time() - t0, 2)


def enqueue(suite, task_ids, trials, model_name, version):
    batch = []
    for tid in task_ids:
        for k in range(trials):
            batch.append({"Id": str(len(batch) % 10), "MessageBody": json.dumps(
                {"suite": suite, "task_id": tid, "trial": k, "model": model_name,
                 "policy_version": version, "group": tid, "temperature": TEMPERATURE})})
            if len(batch) == 10:
                sqs.send_message_batch(QueueUrl=QUEUE_URL, Entries=batch)
                batch = []
    if batch:
        sqs.send_message_batch(QueueUrl=QUEUE_URL, Entries=batch)


def wait_results(suite, want):
    prefix, deadline = f"{suite}/results/", time.time() + WAIT_S
    keys = []
    while time.time() < deadline:
        keys = [o["Key"] for p in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix)
                for o in p.get("Contents", [])]
        if len(keys) >= want:
            break
        time.sleep(3)
    return [json.loads(s3.get_object(Bucket=BUCKET, Key=k)["Body"].read()) for k in keys]


def load_traj(r):
    key = f"{r['suite']}/trials/{r['task_id']}/trial-{r['trial']:02d}/agent/trajectory.json"
    return json.loads(s3.get_object(Bucket=BUCKET, Key=key)["Body"].read())


def turn_tensors(traj, turn):
    """Rebuild exactly what vLLM saw (prompt) and what it sampled (completion ids)."""
    prompt_ids = tok.apply_chat_template(turn["prompt_messages"], tools=traj["tools"],
                                         add_generation_prompt=True, tokenize=True)
    return prompt_ids, turn["completion_token_ids"]


def grpo_step(results):
    groups = {}
    for r in results:
        groups.setdefault(r["group"], []).append(r)
    zero_var = sum(1 for g in groups.values() if len(g) > 1 and np.std([x["reward"] for x in g]) < 1e-8)
    work = []                                   # (trajectory, advantage)
    for g in groups.values():
        rw = np.array([x["reward"] for x in g])
        if len(g) < 2 or rw.std() < 1e-8:
            continue                            # no one beat anyone: no signal
        adv = (rw - rw.mean()) / (rw.std() + 1e-8)
        work += [(load_traj(x), a) for x, a in zip(g, adv)]
    model.train()
    opt.zero_grad()
    n_tok, kl_sum, mismatch, turns_seen = 0, 0.0, 0, 0
    total_tokens = sum(len(t["completion_token_ids"]) for tr, _ in work for t in tr["turns"]) or 1
    for traj, adv in work:
        for turn in traj["turns"]:
            p_ids, c_ids = turn_tensors(traj, turn)
            turns_seen += 1
            if turn.get("prompt_tokens") is not None and turn["prompt_tokens"] != len(p_ids):
                mismatch += 1                   # our rebuild differs from what vLLM saw
            if not c_ids:
                continue
            ids = torch.tensor([p_ids + c_ids], device="cuda")
            logits = model(ids).logits[0, len(p_ids) - 1:-1].float()
            logp = torch.log_softmax(logits, -1).gather(1, ids[0, len(p_ids):, None]).squeeze(1)
            with torch.no_grad(), model.disable_adapter():
                ref = torch.log_softmax(model(ids).logits[0, len(p_ids) - 1:-1].float(), -1)
                ref = ref.gather(1, ids[0, len(p_ids):, None]).squeeze(1)
            kl = torch.exp(ref - logp) - (ref - logp) - 1           # k3 estimator, per token
            loss = (-(float(adv) * logp) + BETA * kl).sum() / total_tokens
            loss.backward()
            n_tok += len(c_ids)
            kl_sum += kl.detach().sum().item()
    if work:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return {"zero_variance_share": zero_var / max(1, len(groups)), "trained_trajectories": len(work),
            "trained_tokens": n_tok, "kl": kl_sum / max(1, n_tok),
            "prompt_rebuild_mismatch": mismatch / max(1, turns_seen)}


def evaluate(suite, version, trials=5):
    name, _ = publish(version) if version else (MODEL, 0)
    enqueue(suite, EVAL_TASKS, trials, name, version)
    rs = wait_results(suite, len(EVAL_TASKS) * trials)
    return {"suite": suite, "model": name, "trials": len(rs),
            "mean_reward": float(np.mean([r["reward"] for r in rs])),
            "pass_rate": float(np.mean([r["reward"] == 1.0 for r in rs])),
            "lookup_first": float(np.mean([r["looked_up_first"] for r in rs]))}


def main():
    rng = random.Random(0)
    print(f"GRPO loop on EKS: {STEPS} steps x {TASKS_PER_STEP} tasks x {GROUP_SIZE} trials, "
          f"lr {LR}, beta {BETA}, temperature {TEMPERATURE}", flush=True)
    for step in range(1, STEPS + 1):
        t0 = time.time()
        name, sync_s = publish(step)                                          # 1
        suite = f"stage3/rollouts/step-{step:04d}"
        tasks = rng.sample(TRAIN_TASKS, TASKS_PER_STEP)
        enqueue(suite, tasks, GROUP_SIZE, name, step)                          # 2
        results = wait_results(suite, TASKS_PER_STEP * GROUP_SIZE)
        t_roll = time.time() - t0 - sync_s
        t1 = time.time()
        stats = grpo_step(results)                                             # 3
        m = {"step": step, "policy": name, "trials": len(results),
             "mean_reward": float(np.mean([r["reward"] for r in results])) if results else 0.0,
             "lookup_first": float(np.mean([r["looked_up_first"] for r in results])) if results else 0.0,
             "parse_error": float(np.mean([r["parse_error"] for r in results])) if results else 0.0,
             "max_staleness": max(step - r["policy_version"] for r in results) if results else -1,
             "weight_sync_seconds": sync_s, "rollout_seconds": round(t_roll, 1),
             "train_seconds": round(time.time() - t1, 1), **stats}
        put_json(f"stage3/metrics/step-{step:04d}.json", m)                    # 4
        print(f"step {step:3d}: reward {m['mean_reward']:.2f}  lookup-first {m['lookup_first']:.2f}  "
              f"parse-err {m['parse_error']:.2f}  zero-var {m['zero_variance_share']:.2f}  "
              f"staleness {m['max_staleness']}  sync {sync_s:.1f}s  rollouts {m['rollout_seconds']:.0f}s  "
              f"train {m['train_seconds']:.0f}s  kl {m['kl']:.4f}  rebuild-mismatch {m['prompt_rebuild_mismatch']:.2f}",
              flush=True)
    final = evaluate("eval-stage3-after", STEPS + 1)
    print("EVAL after training:", final, flush=True)
    put_json("stage3/eval-after.json", final)


if __name__ == "__main__":
    main()
