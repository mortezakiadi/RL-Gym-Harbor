# 5. GRPO, explained with the code that ran

GRPO stands for Group Relative Policy Optimization. It is the training algorithm that turns graded episodes into a better policy. This page explains it three times, each time on code that actually ran in this repository: the 40-line version on a table of numbers, the same math split across EKS pods, and the token-level version on a real language model.

## The idea in four steps

1. Pick one task. Run the current policy on it several times. That set of attempts is a **group** (8 attempts here).
2. Grade every attempt with the verifier. You get 8 rewards.
3. Give each attempt an **advantage**: how much better it did than its own group.
   `advantage = (reward - group mean) / (group standard deviation)`
4. Make every action from above-average attempts more likely, and every action from below-average attempts less likely.

There is no second network that predicts how good a state is (PPO needs one, called a critic). The group average is the baseline. That is the main difference from PPO, and the reason GRPO is cheaper to run.

A worked example with real numbers. Task: ship order O-2 (8 kg, best carrier ups). Eight attempts score `[1.0, 0.4, 0.0, 0.0, 1.0, 0.4, 0.0, 0.0]`. The mean is 0.35 and the standard deviation is about 0.41. The first attempt gets advantage (1.0 − 0.35) / 0.41 ≈ +1.6, so its actions are pushed up hard. A 0.4 attempt gets (0.4 − 0.35) / 0.41 ≈ +0.1, almost no push. A 0.0 attempt gets about −0.85, so its actions are pushed down.

**When every attempt in a group gets the same reward, the standard deviation is 0 and the group teaches nothing.** This "zero-variance group" problem explains more of the results on the [results page](06-results-and-analysis.md) than any other single thing.

## Version 1: a table of numbers (the laptop lab)

The policy in Part 1 is a table. For each of four observations (`start`, `w:light`, `w:medium`, `w:heavy`) it holds five numbers, one per tool. A softmax turns them into probabilities. The update is in [lab/part1/grpo.py](../lab/part1/grpo.py):

```python
for group in groups:
    rewards = np.array([g["reward"] for g in group])
    std = rewards.std()
    if std < 1e-8:
        continue                                   # zero-variance group: no signal
    advantages = (rewards - rewards.mean()) / (std + 1e-8)        # step 3
    for episode, adv in zip(group, advantages):                   # step 4
        for t in episode["trajectory"]:
            onehot = np.zeros(len(ACTIONS))
            onehot[t["action"]] = 1.0
            # gradient of log softmax(chosen action) with respect to the numbers
            grads[t["observation"]] += adv * (onehot - np.asarray(t["probs"])) / group_size
for obs in policy.logits:
    policy.logits[obs] += lr * grads[obs] / len(groups)
```

What each piece does:

- `onehot - probs` is the gradient of the log-probability of the chosen tool. It raises the chosen tool's number and lowers the others in proportion to their probability.
- Multiplying by `adv` sets the direction. A positive advantage makes the chosen tool more likely. A negative one makes it less likely.
- Every step of an episode gets the same advantage. That is how the first step (`get_order`) gets credit for a reward that only arrives after the second step.
- One update covers all three tasks, each with its own group. Advantages are computed inside each group, so an attempt is only compared with other attempts at the same task.

Nobody wrote "look first, then ship" anywhere. After 400 updates the table says `P(get_order | start) = 0.99`, followed by the right carrier for each weight bucket.

## Version 2: the same math on EKS (Stage 1)

On EKS the four steps are split across pods, but step 3 and 4 are the same function. The controller ([eks/stage1/grpo_controller.py](../eks/stage1/grpo_controller.py)) does:

```python
save_policy(policy, it)                                     # 1. policy -> S3 as vNNNN.json
jobs = [submit_group(it, t["id"]) for t in TASKS]           # 2. one Indexed Job per group
groups, missing = collect_groups(it)                        # 3. wait for 24 rollout.json files
batch_mean = grpo_update_from_groups(policy, usable, lr=LR) # 4. the lab's own function
```

Each trial pod ([eks/stage1/trial_entrypoint.py](../eks/stage1/trial_entrypoint.py)) runs one episode. Next to Harbor's `trajectory.json` and `reward.json` it uploads a `rollout.json` that also keeps the probabilities the policy used at each step. Those are the `probs` in `onehot - probs` above, so the controller can compute the gradient without re-running the episode.

Two details make the split safe:

- **Every pod gets its own random seed**, built from the run, update, task and pod index. Without that, all eight pods in a group would make identical choices, every group would have zero variance, and nothing would be learned.
- **Every rollout records the policy version it used.** The controller compares it with the version it is training (`staleness` in the log). It was 0 for all 9,600 pods.

## Version 3: tokens of a real language model (Stage 3)

With a language model, an action is a sequence of tokens and the policy is the model itself. The four steps stay the same. Only step 4 changes: instead of raising a number in a table, we raise the log-probability of each token the model sampled. The trainer is [eks/stage3/trainer/trainer.py](../eks/stage3/trainer/trainer.py).

**Steps 1 and 2: sample groups.** The trainer publishes the current LoRA adapter, then puts 8 tasks × 8 trials on the queue. Each trial is a multi-turn episode in a gVisor sandbox. The model, served by vLLM, calls the gym's tools over MCP until it stops, and the verifier grades the result.

**The agent records the exact tokens.** It asks vLLM for the sampled token ids, not just the text:

```python
r = llm.chat.completions.create(model=task["model"], messages=messages, tools=tools,
        temperature=..., logprobs=True, extra_body={"return_tokens_as_token_ids": True})
token_ids = [int(t.token.split(":", 1)[1]) for t in choice.logprobs.content]
```

It then sends the model's own raw text back as the assistant turn, so the next prompt is built from exactly what the model generated.

**Step 3: advantages per group**, the same formula as before:

```python
adv = (rw - rw.mean()) / (rw.std() + 1e-8)
```

**Step 4: the token-level loss.** For every turn of every trajectory, the trainer rebuilds the prompt with the same chat template vLLM used, appends the sampled tokens, and scores them under the current model:

```python
p_ids, c_ids = turn_tensors(traj, turn)       # prompt tokens, sampled completion tokens
ids = torch.tensor([p_ids + c_ids], device="cuda")
logp = log_softmax(model(ids).logits[0, len(p_ids)-1:-1]).gather(...)   # log p(sampled token)
with torch.no_grad(), model.disable_adapter():                          # the starting model
    ref = log_softmax(model(ids).logits[...]).gather(...)
kl = torch.exp(ref - logp) - (ref - logp) - 1                           # per-token KL estimate
loss = (-(adv * logp) + BETA * kl).sum() / total_tokens
loss.backward()
```

What each piece does:

- `-(adv * logp)` is the same push as `adv * (onehot - probs)` in the table version, now applied to every sampled token.
- `kl` with `BETA = 0.04` is a penalty for drifting away from the starting model (the LoRA adapter switched off). This is the safety rail Part 1 skipped. For a table, collapsing to 0.99 probabilities is harmless. For a language model, drifting too far damages everything else it knows.
- `/ total_tokens` averages over all trained tokens in the batch.
- **No clipping.** PPO-style methods clip the ratio between the new and the old policy. Here each batch of rollouts is used for exactly one update, so that ratio is always 1 and clipping would never activate.

**A check that the rebuilt prompts are exact.** The agent stores the prompt length vLLM reported. The trainer compares it with the length of its own rebuilt prompt and logs the share of turns that differ (`rebuild-mismatch`). If the two disagreed, the trainer would push up tokens in a context the model never saw. In every logged step this share was 0.00.

## The knobs, and what they did here

| Knob | Where | What it controls | What happened in this lab |
|---|---|---|---|
| Group size | `GROUP_SIZE`, `num_generations` | How many attempts share a baseline | 8 everywhere |
| Learning rate | `LR`, `learning_rate` | How far one update moves the policy | Part 2: 5e-6 barely moved the LoRA adapter. Stage 3: 5e-5 collapsed the model onto one answer in one step |
| Temperature | `TEMPERATURE`, `temperature` | How varied the sampled attempts are | At 1.0 the 0.5B model gave 8 identical answers in most Part 2 groups |
| KL weight | `BETA`, `beta` | How strongly the model is held near its start | 0.04 everywhere |
| Partial credit | the verifier | Whether near-misses give a signal | The 0.4 for "valid but pricier" keeps groups from being all zeros, and also creates a safe answer ("always fedex") to collapse onto |

The measured effect of each knob is on the [results page](06-results-and-analysis.md).
