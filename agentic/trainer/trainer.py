"""Agentic RL trainer: GRPO on whole agent runs, written by RL Post-Training Canvas.

Adapted from the Stage 3 trainer of RL-Gym-Harbor (github.com/mortezakiadi/RL-Gym-Harbor),
which ran this loop on EKS. One GRPO step:
  1. publish  : save the current LoRA adapter to S3; the sync sidecar in the vLLM pod loads it
                as model "policy-vNNNN", so every try of this step uses the current weights
  2. rollouts : put TASKS_PER_STEP x GROUP_SIZE messages on the SQS queue. KEDA starts one
                sandbox pod per message: the gym (MCP server) and the agent harness run one try,
                the grader scores it, and the trial is saved to S3
  3. reward   : turn each run into one score with the canvas's Trajectory Reward settings:
                outcome (the grader), step scores, reward shaping and the constitution's rules,
                aggregated over the turns and weighted per objective
  4. learn    : group-relative advantages, then one gradient step on exactly the tokens the
                model sampled (tool results are never trained on)
The held-out tasks are run before training (the untrained model) and after it.
Settings come from /cfg/agentic.json, which the canvas writes from the parts on the canvas.
"""
import json
import os
import random
import re
import time
import urllib.request
import boto3
import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

C = json.load(open("/cfg/agentic.json"))
RW = C["reward"]
BUCKET, QUEUE_URL = os.environ["BUCKET"], os.environ["QUEUE_URL"]
TRIAL = os.environ.get("RLC_MAX_STEPS", "0") not in ("", "0")
MODEL = C["model"]
STEPS = int(os.environ["RLC_MAX_STEPS"]) if TRIAL else int(C["steps"])
TASKS_PER_STEP = min(int(C["tasks_per_step"]), 2) if TRIAL else int(C["tasks_per_step"])
GROUP_SIZE = int(C["group_size"])
EVAL_TRIALS = 1 if TRIAL else int(C["eval_trials"])
LR, BETA, TEMPERATURE = float(C["lr"]), float(C["beta"]), float(C["temperature"])
SYNC_URL = os.environ.get("SYNC_URL", "http://vllm-agent-sync.rl-canvas.svc:8001/sync")
WAIT_S = int(C.get("wait_seconds", 1200))
OUT = "runs/agentic"
s3, sqs = boto3.client("s3"), boto3.client("sqs")
bedrock = boto3.client("bedrock-runtime") if RW["rules"]["enabled"] else None
INSTR = json.load(open("/cfg/instructions.json"))
TRAIN_TASKS = [t for t, v in INSTR.items() if v["split"] == "train"][: int(C["train_tasks"])]
EVAL_TASKS = [t for t, v in INSTR.items() if v["split"] == "eval"][: (2 if TRIAL else int(C["held_out_tasks"]))]

tok = AutoTokenizer.from_pretrained(MODEL)
base = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda()
base.gradient_checkpointing_enable()
base.enable_input_require_grads()
model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"))
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)


def put_json(key, obj):
    s3.put_object(Bucket=BUCKET, Key=key, Body=json.dumps(obj, indent=1).encode())


def publish(version):
    """Weight sync: adapter -> S3 -> the sync sidecar loads it into vLLM."""
    t0 = time.time()
    d = f"/tmp/adapter-v{version:04d}"
    model.save_pretrained(d)
    for f in os.listdir(d):
        s3.upload_file(f"{d}/{f}", BUCKET, f"agentic/policy/v{version:04d}/{f}")
    req = urllib.request.Request(SYNC_URL, data=json.dumps({"version": version}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=300) as r:
        info = json.loads(r.read())
    return info["model"], round(time.time() - t0, 2)


def enqueue(suite, task_ids, trials, model_name, version):
    batch = []
    for tid in task_ids:
        for k in range(trials):
            batch.append({"Id": str(len(batch)), "MessageBody": json.dumps(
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
    if len(keys) < want:
        print(f"  only {len(keys)} of {want} tries came back within {WAIT_S}s; using those", flush=True)
    return [json.loads(s3.get_object(Bucket=BUCKET, Key=k)["Body"].read()) for k in keys]


def load_traj(r):
    key = f"{r['suite']}/trials/{r['task_id']}/trial-{r['trial']:02d}/agent/trajectory.json"
    return json.loads(s3.get_object(Bucket=BUCKET, Key=key)["Body"].read())


# ------------------------------------------------------------------ the run's score
def per_turn_rows(traj, result=None):
    """One row per turn: step score and shaping term (the Step Scorer and Reward Shaping parts).
    A grader that knows the task (the incident gym's) writes turn_scores itself: per turn the step
    points, the number of calls, the failed calls and the progress phi at the end of the turn."""
    sh = RW["shaping"]
    if result and result.get("turn_scores"):
        rows, phi = [], 0.0
        for t in result["turn_scores"]:
            shaping = sh["per_call"] * t["calls"] + sh["invalid_call"] * t["invalid"]
            if sh["potential_based"]:
                shaping += sh["gamma"] * t["phi"] - phi
            phi = t["phi"]
            rows.append({"step": float(t["step"]), "shaping": shaping})
        return rows or [{"step": 0.0, "shaping": 0.0}]
    sh, rows, phi, looked, shipped, seen = RW["shaping"], [], 0.0, False, False, set()
    for t in traj["turns"]:
        step, shaping = 0.0, 0.0
        for c in t["tool_calls"]:
            key = c["name"] + c["arguments"]
            failed = '"error"' in c["result"]
            # Step Scorer, rules in code for the built-in shipping gym
            if c["name"] == "get_order" and not shipped and not failed:
                step += 1.0 if not looked else 0.0
                looked = True
            if c["name"] == "ship" and not looked:
                step -= 1.0                       # shipped without reading the weight
            if key in seen:
                step -= 0.5                       # the same call again
            seen.add(key)
            # Reward Shaping
            shaping += sh["per_call"] + (sh["invalid_call"] if failed else 0.0)
            new_phi = phi
            if c["name"] == "get_order" and not failed:
                new_phi = max(phi, 0.5)
            if c["name"] == "ship" and not failed and '"shipped"' in c["result"]:
                new_phi, shipped = 1.0, True
            if sh["potential_based"]:
                shaping += sh["gamma"] * new_phi - phi
            phi = new_phi
        rows.append({"step": step, "shaping": shaping})
    return rows or [{"step": 0.0, "shaping": 0.0}]


def aggregate(values, how, gamma):
    if how == "outcome only":
        return 0.0
    if how == "sum":
        return float(sum(values))
    if how == "discounted sum":
        return float(sum(v * gamma ** i for i, v in enumerate(values)))
    if how == "mean":
        return float(np.mean(values))
    if how == "worst step":
        return float(min(values))
    return float(values[-1])                     # last step


_judged = {}
def broken_rules(traj, judge):
    """Constitution for Agents: a judge model reads the run against the written rules."""
    if not RW["rules"]["enabled"]:
        return 0, "off"
    key = json.dumps([[c["name"], c["arguments"], c["result"][:200]] for t in traj["turns"] for c in t["tool_calls"]])
    if key in _judged:
        return _judged[key]
    steps = "\n".join(f"{i + 1}. {c['name']}({c['arguments']}) -> {c['result'][:200]}"
                      for i, c in enumerate([c for t in traj["turns"] for c in t["tool_calls"]])) or "(no tool calls)"
    task = traj["messages"][0]["content"] if traj.get("messages") else ""
    prompt = (f"Rules for an agent:\n{RW['rules']['text']}\n\nTask: {task}\n\nThe agent's actions, in order:\n{steps}\n\n"
              "Which rules did the agent break? Check every action. Reply with JSON only, like {\"broken\": [1, 3]} "
              "or {\"broken\": []}.")
    for attempt in range(3):
        try:
            r = bedrock.converse(modelId=judge, messages=[{"role": "user", "content": [{"text": prompt}]}],
                                 inferenceConfig={"maxTokens": 2000})       # room for the judge's own reasoning first
            text = "".join(b["text"] for b in r["output"]["message"]["content"] if "text" in b)
            n = len(json.loads(re.search(r"\{.*\}", text, re.S).group(0)).get("broken", []))
            _judged[key] = (n, "ok")
            return _judged[key]
        except Exception as e:
            err = f"{type(e).__name__}"
            time.sleep(2 * (attempt + 1))
    _judged[key] = (0, "judge failed: " + err)
    return _judged[key]


def run_score(result, traj, judge):
    w, g = RW["weights"], float(RW["gamma"])
    rows = per_turn_rows(traj, result)
    outcome = float(result["reward"])
    G_steps = aggregate([r["step"] for r in rows], RW["aggregate"], g)
    G_shaping = aggregate([r["shaping"] for r in rows], RW["aggregate"], g)
    if RW["gate_on_success"] and outcome < 1.0:
        G_steps, G_shaping = min(0.0, G_steps), min(0.0, G_shaping)
    k, judge_status = broken_rules(traj, judge)
    R = w["success"] * outcome + w["steps"] * G_steps + w["shaping"] * G_shaping
    if k:
        if RW["rules"]["on_break"] == "cap the run's score at 0":
            R = min(R, 0.0)
        else:                                    # subtract the penalty (also used for "count as cost")
            R -= w["rules"] * RW["rules"]["penalty"] * k
    return R, {"outcome": outcome, "steps": round(G_steps, 4), "shaping": round(G_shaping, 4),
               "broken_rules": k, "judge": judge_status, "score": round(R, 4), "turns": len(traj["turns"])}


# ------------------------------------------------------------------ GRPO on whole runs
def prompt_ids(messages, tools):
    """The prompt's token ids exactly as vLLM built them (transformers 4 returns a list, 5 a BatchEncoding)."""
    out = tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True, tokenize=True)
    return list(out) if isinstance(out, list) else list(out["input_ids"])
def grpo_step(results, step):
    groups, lines = {}, []
    for r in results:
        traj = load_traj(r)
        R, parts = run_score(r, traj, RW["rules"]["judge"])
        lines.append({"task": r["task_id"], "trial": r["trial"], **parts})
        groups.setdefault(r["group"], []).append((traj, R))
    s3.put_object(Bucket=BUCKET, Key=f"{OUT}/rewards/step-{step:04d}.jsonl", Body="\n".join(json.dumps(x) for x in lines).encode())
    zero_var = sum(1 for g in groups.values() if len(g) > 1 and np.std([x[1] for x in g]) < 1e-8)
    work = []
    for g in groups.values():
        rw = np.array([x[1] for x in g])
        if len(g) < 2 or rw.std() < 1e-8:
            continue                              # every try scored the same: nothing to learn here
        adv = (rw - rw.mean()) / (rw.std() + 1e-8)
        work += [(traj, a) for (traj, _), a in zip(g, adv)]
    model.train()
    opt.zero_grad()
    n_tok, kl_sum = 0, 0.0
    total_tokens = sum(len(t["completion_token_ids"]) for tr, _ in work for t in tr["turns"]) or 1
    inner = model.get_base_model()                 # LoRA layers sit inside it; lm_head is not adapted
    def token_logp(ids, spans):
        """Log-probabilities of the tokens in spans (start, end) of ids, computing the output layer only there."""
        h = inner.model(input_ids=ids).last_hidden_state[0]
        pos = torch.cat([torch.arange(a - 1, b - 1, device="cuda") for a, b in spans])
        tgt = torch.cat([ids[0, a:b] for a, b in spans])
        lp = torch.log_softmax(inner.lm_head(h[pos]).float(), -1)
        return lp.gather(1, tgt[:, None]).squeeze(1)
    def find(seq, sub, start):
        n = len(sub)
        for i in range(start, len(seq) - n + 1):
            if seq[i:i + n] == sub:
                return i
        return -1
    for traj, adv in work:
        turns = [t for t in traj["turns"] if t["completion_token_ids"]]
        if not turns:
            continue
        # One pass over the whole try: the last turn's prompt already holds every earlier reply. Use it when
        # every earlier reply's sampled tokens appear there unchanged; otherwise train turn by turn.
        last = turns[-1]
        full = prompt_ids(last["prompt_messages"], traj["tools"]) + last["completion_token_ids"]
        spans, at = [], 0
        for t in turns[:-1]:
            i = find(full, t["completion_token_ids"], at)
            if i < 0:
                spans = None
                break
            spans.append((i, i + len(t["completion_token_ids"])))
            at = spans[-1][1]
        passes = []
        if spans is not None:
            spans.append((len(full) - len(last["completion_token_ids"]), len(full)))
            passes.append((full, spans))
        else:
            for t in turns:
                p_ids = prompt_ids(t["prompt_messages"], traj["tools"])
                passes.append((p_ids + t["completion_token_ids"], [(len(p_ids), len(p_ids) + len(t["completion_token_ids"]))]))
        for seq, sp in passes:
            ids = torch.tensor([seq], device="cuda")
            logp = token_logp(ids, sp)
            if BETA > 0:
                with torch.no_grad(), model.disable_adapter():
                    ref = token_logp(ids, sp)
                kl = torch.exp(ref - logp) - (ref - logp) - 1
            else:
                kl = torch.zeros_like(logp)
            loss = (-(float(adv) * logp) + BETA * kl).sum() / total_tokens
            loss.backward()
            n_tok += logp.numel()
            kl_sum += kl.detach().sum().item()
    if work:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    scores = [x["score"] for x in lines]
    return {"mean_score": float(np.mean(scores)) if scores else 0.0, "zero_variance_share": zero_var / max(1, len(groups)),
            "trained_trajectories": len(work), "trained_tokens": n_tok, "kl": kl_sum / max(1, n_tok),
            "broken_rules": float(np.mean([x["broken_rules"] for x in lines])) if lines else 0.0}


def first_flag(r):
    """Did the agent look at the right evidence before answering? (the shipping gym called it looked_up_first)"""
    return bool(r.get("evidence_first", r.get("looked_up_first", False)))
def evaluate(label, version):
    name = publish(version)[0] if version else MODEL
    suite = f"{OUT}/eval-{label}"
    enqueue(suite, EVAL_TASKS, EVAL_TRIALS, name, version)
    rs = wait_results(suite, len(EVAL_TASKS) * EVAL_TRIALS)
    rules = [broken_rules(load_traj(r), C["eval_judge"])[0] for r in rs] if RW["rules"]["enabled"] else []
    out = {"label": label, "model": name, "tries": len(rs),
           "mean_outcome": float(np.mean([r["reward"] for r in rs])) if rs else 0.0,
           "success_rate": float(np.mean([r["reward"] == 1.0 for r in rs])) if rs else 0.0,
           "evidence_first": float(np.mean([first_flag(r) for r in rs])) if rs else 0.0,
           "tool_calls_per_run": float(np.mean([len(r["tool_calls"]) for r in rs])) if rs else 0.0,
           "parse_errors": float(np.mean([r["parse_error"] for r in rs])) if rs else 0.0,
           "rule_breaks_per_run": float(np.mean(rules)) if rules else None}
    put_json(f"{OUT}/eval-{label}.json", out)
    print(f"EVAL {label}:", json.dumps(out), flush=True)
    return out


def main():
    rng = random.Random(0)
    print(f"Agentic GRPO: {STEPS} steps x {TASKS_PER_STEP} tasks x {GROUP_SIZE} tries, lr {LR}, beta {BETA}, "
          f"{len(TRAIN_TASKS)} training tasks, {len(EVAL_TASKS)} held-out tasks{' (trial run)' if TRIAL else ''}", flush=True)
    evaluate("before", 0)
    for step in range(1, STEPS + 1):
        t0 = time.time()
        name, sync_s = publish(step)
        suite = f"{OUT}/rollouts/step-{step:04d}"
        enqueue(suite, rng.sample(TRAIN_TASKS, TASKS_PER_STEP), GROUP_SIZE, name, step)
        results = wait_results(suite, TASKS_PER_STEP * GROUP_SIZE)
        t_roll = time.time() - t0 - sync_s
        stats = grpo_step(results, step)
        m = {"step": step, "policy": name, "tries": len(results),
             "mean_outcome": float(np.mean([r["reward"] for r in results])) if results else 0.0,
             "evidence_first": float(np.mean([first_flag(r) for r in results])) if results else 0.0,
             "max_staleness": max(step - r["policy_version"] for r in results) if results else -1,
             "weight_sync_seconds": sync_s, "rollout_seconds": round(t_roll, 1), **stats}
        put_json(f"{OUT}/metrics/step-{step:04d}.json", m)
        print(f"step {step:3d}: outcome {m['mean_outcome']:.2f}  score {m['mean_score']:.2f}  evidence-first {m['evidence_first']:.2f}  "
              f"zero-var {m['zero_variance_share']:.2f}  rules broken {m['broken_rules']:.2f}  staleness {m['max_staleness']}  "
              f"rollouts {m['rollout_seconds']:.0f}s", flush=True)
    evaluate("after", STEPS + 1)


if __name__ == "__main__":
    main()
