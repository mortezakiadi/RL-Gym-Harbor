# RL Gym and Harbor: from a laptop lab to a training loop on Amazon EKS

This repository is a hands-on research log. It explains what an RL gym and the Harbor runner are, then builds the infrastructure around them on Amazon EKS one layer at a time, from a toy that runs in seconds on a laptop to a real GRPO training loop on GPUs. Every command was run, every screenshot is real output, and every result is analysed, including the ones that did not work.

The gyms in this research are built with **a custom-developed gym framework**. The framework gives every gym the same folder shape and base code (world state, tools served over MCP, task folders, verifiers), so that one runner can execute any gym and scores can be compared. This repository does not contain that framework. It contains a small, self-contained lab that follows the same contracts, and the EKS infrastructure to run it at scale.

## What is in here

| Page | What it covers |
|---|---|
| [1. RL gyms and Harbor](docs/01-rl-gyms-and-harbor.md) | What a gym is, what Harbor does, who talks to whom in one episode, how grading works |
| [2. Agent or model?](docs/02-agent-or-model.md) | Which layer a score improvement belongs to: the harness, the model or the gym. Ablation grids |
| [3. RL infrastructure on EKS: the plan](docs/03-rl-infra-on-eks.md) | The four planes (sandboxes, inference, store, trainer) and the three stages to build them |
| [4. The lab, built for real](docs/04-lab-walkthrough.md) | The build log: every script and manifest, explained, with screenshots and the 12 problems hit on the way |
| [5. GRPO, explained with the code that ran](docs/05-grpo-explained.md) | The algorithm three times: on a table of numbers, split across pods, and on the tokens of a language model |
| [6. Results and analysis](docs/06-results-and-analysis.md) | What every run measured, and what the numbers mean |

## The lab in one picture

```mermaid
flowchart LR
    G["Gym: a shipping warehouse. Tools get_order and ship. Verifier scores 0, 0.4 or 1"] --> R["Runner: one trial = one episode + its grade"]
    R --> T["Trajectories + rewards"]
    T --> O["GRPO: compare each attempt with its group"]
    O --> P["Better policy"]
    P --> R
```

The gym is a tiny shipping warehouse with three carriers: usps (max 5 kg, $5), ups (max 10 kg, $10) and fedex (max 30 kg, $20). Each task says "ship order O-x with the cheapest carrier that can carry it". The agent cannot see the weight until it calls `get_order`, and a refused booking ends the episode. The best strategy is therefore two steps: look first, then ship with the cheapest valid carrier.

## How it was built, from simple to full

| Stage | What runs | Hardware | Main result |
|---|---|---|---|
| Part 1, laptop | The 40-line GRPO lab on a table policy | Laptop | Reward 0.30 → 0.99 in seconds |
| Stage 0, platform | EKS 1.37, Karpenter, gVisor, NVIDIA device plugin, KEDA, Prometheus, Grafana | CPU spot + GPU on demand | Each add-on proven with its own check |
| Stage 1, toy on EKS | The same lab, one pod per episode, results through S3 | CPU only | 9,600 trial pods, reward 0.30 → 0.96, same learned strategy |
| Part 2, notebook on EKS | GRPO with TRL on Qwen2.5-0.5B, plus an ablation of six variants | 1 × T4 per run | The notebook's own check reports success; a balanced check shows the model learned one fixed answer |
| Stage 2, real rollouts | vLLM, SQS queue, KEDA-scaled gVisor sandboxes running agent + MCP gym + verifier, network isolation, dashboards | CPU spot + 1 × T4 | 500 multi-turn trials from one submission in 24 minutes |
| Stage 3, the loop | A GRPO trainer on a second GPU, LoRA weight sync into vLLM every step, staleness tracking | CPU spot + 2 × T4 | The loop runs end to end with staleness 0; the 0.5B model collapses onto "always fedex" |

The full analysis is in [6. Results and analysis](docs/06-results-and-analysis.md).

## Repository layout

```
lab/part1/            the laptop lab: gym, verifier, runner, table policy, GRPO
lab/part2/            the GRPO notebook on a real language model (Colab or EKS)
eks/cluster.yaml      the EKS cluster
eks/01-platform/      Karpenter, gVisor, add-ons, network policy, and a check for each
eks/stage1/           the toy lab as Kubernetes Jobs
eks/stage2/           tasks, gym (MCP), agent, runner, vLLM, KEDA, isolation, dashboards
eks/stage3/           the GRPO trainer, LoRA-enabled vLLM, the Part 2 notebook runner
eks/teardown.sh       deletes everything this lab created
results/              logs, metrics and sample trajectories from every run
docs/                 the six pages above, screenshots and charts
tools/                the script that turned terminal captures into masked screenshots
```

## Running it yourself

1. Part 1 needs only Python 3 and numpy: `cd lab/part1 && python3 run_lab.py`.
2. For EKS you need eksctl, kubectl, Helm, Docker with buildx, and an AWS account where you can create an EKS cluster and GPU instances. Replace the bucket name and the `ACCOUNT` and `SQS_QUEUE_URL_HERE` placeholders in the manifests with your own values.
3. Follow [the walkthrough](docs/04-lab-walkthrough.md) in order. Each stage depends only on the ones before it.
4. Run `eks/teardown.sh` when you are done. GPU nodes cost money while they run.

## Credits

The lab and the three guides that this research starts from were written as teaching material for engineers new to RL gyms. The EKS build, the ablations and the analysis were done for this repository. Harbor, vLLM, TRL, Karpenter, KEDA and gVisor are open-source projects owned by their authors.
