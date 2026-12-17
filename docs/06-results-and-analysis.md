# 6. Results and analysis

Every number on this page comes from a file in [results/](../results/) or from a screenshot on the [walkthrough page](04-lab-walkthrough.md). Where a conclusion is my reading rather than a measurement, the text says so.

## Summary

| Run | What was trained | Reward before → after | What the policy learned |
|---|---|---|---|
| Part 1, laptop | Table policy, 400 updates | 0.30 → 0.99 | Look first, then the cheapest valid carrier |
| Stage 1, EKS | The same table policy, 9,600 trial pods | 0.30 → 0.96 | The same strategy, the same table |
| Part 2, EKS (7 notebook runs) | Qwen2.5-0.5B with LoRA, single-turn | about 0.3 → 0.38 to 0.77 during training | One fixed carrier for every order, in every run |
| Stage 2, EKS | Nothing (evaluation only) | 0.296 on 500 multi-turn trials | The untrained model never calls `get_order` |
| Stage 3, EKS | Qwen2.5-0.5B with LoRA, multi-turn, in the loop | 0.296 → 0.598 on the same 500 trials | Correct tool-call format, and "always fedex" |

The infrastructure worked at every stage: no lost trials, staleness 0, prompt rebuilds exact, weight sync in about one second. The learning only worked where the behaviour to be learned was something the policy already tried now and then. The rest of this page shows why.

<a id="stage-1"></a>
## Stage 1: the toy lab on EKS matches the laptop

![Stage 1 reward](charts/stage1-reward.png)

**Left: reward.** Both runs start at 0.30 and end at 0.96 to 0.99, and both end with the same table: `get_order` first with probability 0.99, then usps, ups or fedex for light, medium and heavy orders. The laptop run climbed past 0.9 around update 200. The EKS run stayed near 0.55 until about update 300, then climbed in about 50 updates.

My reading of the difference: it is chance, not the platform. Both runs use the same math. They differ only in random draws: the laptop uses one random generator, and each EKS pod draws from its own seed. The plateau at about 0.55 is the policy shipping with a reasonable carrier but not yet always looking first. Which update escapes it depends on lucky episodes. One run of each is not enough to say more; several runs with different seeds would be.

**Right: zero-variance groups and time per update.** The share of groups where all 8 episodes scored the same went from about 0.07 in the first 50 updates to 0.61 in the last 60. Late in training that is a good sign: nearly every episode scores 1.0, so groups agree because the task is solved. Early in a run the same number would be a warning: groups agree because every episode fails.

Each update took a median of 24 seconds for 24 pods, against microseconds on the laptop. Almost all of that is pod start-up and S3 round-trips. That is the price of running each episode in its own container, and it is why the guide moves to a queue and batching in Stage 2.

**Contract checks:** 9,600 of 9,600 trials returned (`missing 0` on every update), and every rollout reported the policy version that was being trained (staleness 0).

<a id="part-2-ablation"></a>
## Part 2: the notebook on EKS, and why its own check is misleading

The notebook trains Qwen2.5-0.5B-Instruct with TRL's GRPOTrainer. Each prompt states an order's weight, and the model must answer with one tool call, `ship(carrier="…")`. The verifier gives 1.0 for the cheapest valid carrier, 0.4 for a valid but pricier one, 0.15 for a carrier that refuses the weight, 0.05 for the right word in the wrong format and 0 otherwise.

Seven runs, each changing one thing from the run above it:

| Run | Change | Reward, first 30 steps → last 30 | Zero-variance share | Highest KL | What it answers after training |
|---|---|---|---|---|---|
| A | The notebook as written: learning rate 5e-6, temperature 1.0 | 0.30 → 0.38 | 0.95 | 0.0005 | "ups" (as before training) |
| B | Temperature 1.5 | 0.25 → 0.36 | 0.47 | 0.020 | "ups" |
| C | Learning rate 5e-5 | 0.30 → 0.38 | 0.97 | 0.005 | "ups" |
| D1 | Temperature 1.5 and learning rate 5e-5 | 0.64 → 0.77 | 0.81 | 0.53 | "fedex" for everything |
| D2 | The same as D1, run again | 0.28 → 0.38 | 0.86 | 0.14 | "ups" for everything |
| E | D, with balanced order weights | 0.46 → 0.49 | 0.85 | 0.22 | "ups" for everything |
| F | E, with 4 prompts per step and 300 steps | 0.48 → 0.50 | 0.93 | 0.29 | "ups" for everything |

![Part 2 ablation](charts/part2-ablation.png)

![Part 2 notebook groups](screenshots/part2-01-notebook-groups.png)

What the runs show:

1. **The untrained model gives the same answer eight times.** Section 4 of the notebook samples one group before training: eight completions for a 28 kg order, all `ship(carrier="ups")`, all 0.15. In run A, 95% of all groups during training looked like that. GRPO learns nothing from such a group, so run A barely moved (the highest KL to the starting model was 0.0005).

2. **Temperature fixes the variance; the learning rate makes it count.** Raising the temperature alone (B) halved the zero-variance share to 0.47, but at 5e-6 the LoRA adapter still hardly moved. Raising the learning rate alone (C) did nothing, because there was still almost no variance to learn from. Only both together (D) moved the model, with KL up to 0.53. This is the ablation grid from [02-agent-or-model.md](02-agent-or-model.md#when-two-things-change-at-once-the-ablation-grid) on a small scale: neither change alone explains the result.

3. **The same settings collapsed onto two different answers.** D1 ended answering "fedex" for every order. D2, identical settings, ended answering "ups" for every order. The model did not learn the rule. It learned one fixed answer, and which one depends on early random draws.

4. **The notebook's own "after training" check cannot tell.** Section 7 samples orders 0, 1 and 2 of the dataset, which weigh 28, 13 and 25 kg. All three are heavy, so "always fedex" scores a perfect 1.00 there (D1, middle of the screenshot). With the notebook's uniform weights of 1 to 28 kg, fedex is the right answer for 18 of the 28 possible weights, so "always fedex" also averages about 0.8 during training. That is why D1's training curve looks like success.

5. **A balanced check shows the real state.** The EKS runner adds one cell that scores 60 new orders, 20 per weight bucket. Runs D2, E and F all score 0.40 on light, 1.00 on medium and 0.15 on heavy: the signature of "always ups". Balancing the training weights (E) and showing four prompts per step (F) did not change that.

My reading of why: the 0.4 partial credit makes a single fixed answer a safe place to stop. Under balanced weights, "always ups" averages (0.4 + 1.0 + 0.15) / 3 ≈ 0.52 and "always fedex" averages (0.4 + 0.4 + 1.0) / 3 = 0.60. Moving from a fixed answer to the right rule requires the model to answer differently for different weights within one step, and at 0.5B parameters with this budget it did not find that. The README's exercise 4 says partial credit keeps the gradient alive. These runs show its other side: it also gives the model a comfortable answer to stop at.

<a id="stage-2"></a>
## Stage 2: what the untrained model does in a real multi-turn episode

Stage 2 runs 100 eval tasks × 5 trials = 500 multi-turn episodes. Unlike Part 2, the weight is not in the instruction: the agent has to call `get_order` to learn it.

![Stage 2 baseline](charts/stage2-baseline.png)

| Outcome of 500 trials | Count | Share |
|---|---|---|
| Cheapest valid carrier (reward 1.0) | 89 | 18% |
| Valid but pricier carrier (0.4) | 147 | 29% |
| A carrier refused the order (0) | 37 | 7% |
| `ship` call the gym rejected, so nothing shipped (0) | 206 | 41% |
| Broken tool call that could not be parsed (0) | 21 | 4% |

Mean reward 0.296; pass rate 0.178.

**The untrained model never looked first.** In 492 of 500 trials it called `ship` straight away and never called `get_order`. It only ever called `get_order` once, after a `ship` call. On heavy orders it did best (0.38), because guessing fedex happens to be right there.

**The biggest single failure is a rejected tool call.** 206 trials (41%) made a `ship` call that the gym's MCP server rejected against the tool's schema. 132 of them left out the carrier, for example `ship(order_id="O-0001")` (`carrier: Field required`). The other 74 invented a carrier: "freight" 40 times and "none" 34 times. In the trajectories read, the model answered the error with an apology instead of trying again. Under the table in [02-agent-or-model.md](02-agent-or-model.md#which-layer-needs-work-read-the-failures), malformed calls point at the harness first.

**One harness experiment (Activity 1).** The same model, the same 500 trials, with one system prompt added: "Always call get_order first to read the order's weight. Then call ship with both order_id and carrier, choosing the cheapest carrier whose weight limit is at least the order's weight." Only the harness changed.

| | Untrained | Untrained + hint prompt |
|---|---|---|
| Mean reward | 0.296 | 0.422 |
| Pass rate | 0.178 | 0.244 |
| Called `get_order` first | 0 of 500 | 0 of 500 |
| Rejected `ship` calls | 206 | 124 |
| Parse errors | 21 | 3 |

The prompt fixed part of the formatting problem and raised the score by 0.13. It did not make the model look first, even once. A 0.5B model does not follow that instruction here. That matters for Stage 3: GRPO can only make more likely what the model already does sometimes, and this model does not call `get_order` first at all.

**Throughput.** 500 trials took 24 minutes, at most 40 sandboxes at a time, about 20 trials a minute. One trial pod, measured from its container timestamps, took 54 seconds from creation to finish: 4 seconds to schedule, 5 seconds to take the message, 8 seconds to start the gym under gVisor, 17 seconds for the episode and 16 seconds for grading and uploading. Most of the time is container start-up, as the guide predicts.

<a id="stage-3"></a>
## Stage 3: the closed loop runs; the model learns the format and one fixed answer

Two training runs, each step 8 training tasks × 8 trials. The trainer publishes a LoRA adapter, vLLM loads it, the sandboxes produce 64 multi-turn episodes with that exact adapter, and the trainer takes one GRPO step on them.

![Stage 3 trainer log](screenshots/stage3-01-trainer-log.png)

![Stage 3 weight sync](screenshots/stage3-02-weight-sync.png)

![Stage 3 training](charts/stage3-training.png)

**The loop itself was healthy.** Across both runs:

- **Staleness 0** on every step: every rollout was produced by the adapter being trained.
- **Weight sync about 1.1 seconds** per step (download from S3 about 0.35 seconds, of a 33.6 MB adapter). Path A, the checkpoint relay, is more than fast enough at this size.
- **Prompt rebuild mismatch 0.00** on every step: the trainer scored exactly the token sequences vLLM had sampled.
- **About two minutes per step**: 55 to 90 seconds of rollouts, 20 to 60 seconds of training. One step took 15 minutes because of Problem 12 on the walkthrough page.

**Run 1 (learning rate 5e-5, temperature 1.0).** After one gradient step, every group in step 2 scored the same, and it stayed that way. The policy answered "fedex" to every order without looking. The run was stopped after 6 steps, because a step with zero variance in every group trains nothing.

**Run 2 (learning rate 1e-5, temperature 1.2).** The policy moved for 7 steps (KL rising from 0.001 to 0.013), then reached the same state: from step 8 on, all 8 groups had zero variance and no more training happened.

**After run 2, on the same 500 eval trials as Stage 2:**

| | Untrained | After Stage 3 run 2 |
|---|---|---|
| Mean reward | 0.296 | 0.598 |
| Pass rate | 0.178 | 0.330 |
| Light / medium / heavy | 0.25 / 0.26 / 0.38 | 0.40 / 0.40 / 1.00 |
| Rejected `ship` calls | 206 | 0 |
| Parse errors | 21 | 0 |
| Called `get_order` first | 0 | 0 |

Two things were learned, and one was not:

1. **The tool-call format was learned.** Rejected `ship` calls went from 206 to 0, and parse errors from 21 to 0. This is a real gain in the weights: no harness change was involved, and it holds on 100 tasks the trainer never saw.
2. **The decision collapsed onto "always fedex".** Light and medium orders now score exactly 0.40 and heavy orders exactly 1.00. That is the score of shipping everything with fedex, which is never refused. The mean, 0.598, matches the 0.60 you get by doing that on balanced weights.
3. **Looking first was never learned.** `get_order` first: 0 of 500, before and after.

My reading: this is the Part 1 README's reward-hacking exercise, found by the model on its own. Fedex is never refused and always earns at least 0.4. Once every attempt in a group says fedex, the group has zero variance and GRPO stops. The look-first strategy would beat it (1.0 on every order), but the model never sampled it, so there was nothing to reinforce. In Part 1 the table policy started by trying every tool with equal probability, so look-first happened by chance and could be rewarded.

What would likely change the outcome, none of which was run here:

- **A gym change:** make overpaying cost more (for example 0.1 instead of 0.4), so "always fedex" stops being a comfortable answer. This changes the ruler, so scores before and after the change cannot be compared.
- **A bigger or tool-tuned model** that sometimes looks first without being told.
- **More exploration:** larger groups or higher temperature only late in a run, so groups stop agreeing.
- **A short supervised warm-up** on a few look-first trajectories, so the behaviour exists for GRPO to reinforce.

<a id="milestones"></a>
## The guide's build order, checked

| Milestone | Status | Evidence |
|---|---|---|
| 1. Cluster and pools | Done | Spot gVisor pool and GPU pool with taints; Karpenter ran a 30-pod burst on a new node and removed it afterwards |
| 2. Toy loop | Done | Stage 1: reward 0.30 → 0.96, 9,600 trial pods |
| 3. Eval platform | Done | 500-trial suites from one submission, twice; per-suite and per-weight rewards in Grafana |
| 4. Isolation | Done | Trial pods run under gVisor; they reach vLLM and AWS APIs, and are blocked from Grafana, Prometheus and the Kubernetes API. Each pod's IAM role can write only its own S3 prefixes |
| 5. Training loop | Done for the infrastructure | The loop trains a real model with staleness graphed. The model learned the call format; it did not learn the full skill (above) |
| 6. Hardening | Partly | Two spot reclaims and one trainer stop were survived or recovered (Problems 7, 11, 12). Verifier tests and a cost per 1,000 trials were not done |

The dashboard after the runs:

![Grafana](screenshots/grafana-rl-lab.png)

Prometheus here has no persistent volume. When spot replaced its node, the history before that moment was lost, which is why the earlier Stage 2 run shows only from about 12:20. A real setup needs a persistent volume or remote storage for these metrics.

## What I take away

1. **The contract scales unchanged.** The lab's GRPO function ran unchanged on 9,600 pods. The gym, runner, verifier and trainer kept the same inputs and outputs from a laptop to a GPU cluster.
2. **Most of the work was ordinary platform problems.** Of the 12 problems on the walkthrough page, none was about RL math. They were GPU capacity, a renamed download, an environment variable clash, an add-on update dropping an IAM role, image pull limits, autoscaler side effects, and a network policy detail.
3. **Check the score with a balanced test, not the training curve.** The notebook's own check and the training curve both said success for a policy that gave one fixed answer.
4. **Zero-variance groups are the first number to watch.** In every run that failed to learn the rule, the share of zero-variance groups went to 1.0 before anything else showed a problem.
5. **RL reinforces; it does not invent.** GRPO made the tool-call format reliable, because the model got it right some of the time. It never produced look-first, because the model never tried it. Deciding which layer to work on, as page 2 says, starts with reading the failed trajectories.

<a id="teardown"></a>
## Teardown

[eks/teardown.sh](../eks/teardown.sh) deleted the cluster and everything created for it. Each kind of resource was then checked directly: no instances, volumes, network interfaces or launch templates left, the NAT gateway deleted, no VPC, no CloudFormation stacks, no IAM roles or policies, no queue, no image repositories, and the bucket gone (404). An empty line under a heading means nothing was found.

![Teardown](screenshots/teardown.png)

The tag search (`get-resources`) still lists terminated instances and deleted network interfaces for a while after deletion. Check each service directly, as above, before concluding something is still running.
