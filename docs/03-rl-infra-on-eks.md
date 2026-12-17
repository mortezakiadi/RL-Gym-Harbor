# 3. RL infrastructure on EKS: the plan

This page is the design. [04-lab-walkthrough.md](04-lab-walkthrough.md) is the build log of doing it for real, with every script, manifest and screenshot.

It is written for an infrastructure engineer who knows Kubernetes. It does not explain pods or Jobs. It explains how to arrange them, plus the AWS services around them, into infrastructure that runs RL training.

## What we are building

One loop with four planes, plus an orchestrator around them:

```mermaid
flowchart LR
    O["Orchestrator: decides which trials run"] -->|work| S["Sandboxes: run episodes (agent + gym)"]
    S -->|"model calls"| I["Inference fleet: serves the current model"]
    S -->|"graded trajectories"| ST[("Store: S3")]
    ST -->|"groups of graded trajectories"| T["Trainer: GRPO"]
    T -->|"new weights"| I
```

- **Sandboxes** run episodes: the agent, the gym and the verifier.
- **The inference fleet** serves the current model to every sandbox.
- **The store** keeps graded trajectories.
- **The trainer** turns groups of graded trajectories into better weights and sends them back to the inference fleet.

## Three stages, each useful on its own

| Stage | What runs | What you learn |
|---|---|---|
| 1. The toy on EKS | The Part 1 laptop lab as Kubernetes Jobs. CPU only. | The trial contract: a Job goes in, a trajectory and a reward come out |
| 2. Real rollouts | A real model on a vLLM fleet, a queue, and isolated sandboxes that scale from the queue | Throughput: images, autoscaling, isolation |
| 3. Close the loop | A GRPO trainer on a GPU, and weight sync back into vLLM | Moving weights and staying on-policy |

Stages 1 and 2 are normal platform work. Stage 3 is where RL infrastructure stops being normal: weights are big, the loop is tight, and stale weights hurt learning.

## The AWS and Kubernetes parts, and the job of each

| Part | Its job here |
|---|---|
| Amazon EKS | One control plane, several node pools with different machine types |
| Karpenter | Node autoscaling: spot CPU nodes for sandbox bursts, GPU nodes on demand |
| Amazon ECR | Image registry. Image pull time becomes sandbox start time |
| Amazon S3 | The store: trajectories, rewards, policies, checkpoints |
| Amazon SQS | The work queue in Stage 2: one message is one trial |
| KEDA | Turns queue depth into sandbox Jobs |
| gVisor | Runs each sandbox pod on a user-space kernel instead of the host kernel |
| VPC CNI network policies | Limits what a sandbox can reach on the network |
| IRSA | Per-pod AWS permissions: a sandbox may write one S3 prefix and nothing more |
| NVIDIA device plugin | Advertises GPUs to the scheduler |
| vLLM | The inference server, with an OpenAI-compatible API and runtime LoRA loading |
| Prometheus + Grafana | Reward dashboards. In RL infrastructure the reward metrics are the health metrics |

Production versions add FSx for Lustre for fast checkpoint reloads, bigger GPUs (L40S or A10G for inference, A100 or H100 for training), and an ECR pull-through cache.

## Stage 1: the toy lab on EKS

Kubernetes does the runner's job. There is no GPU and no language model.

- **The gym image.** The lab's `part1/` folder in a small image. Its entrypoint runs one trial for one task with the current policy, then uploads `trajectory.json` and `reward.json` to S3.
- **The trial Job.** One pod per episode. Two settings matter more than they look. `backoffLimit: 0`: in RL a failed episode is data (reward 0), not an error to retry, because retries would bias groups toward lucky runs. `ttlSecondsAfterFinished`: at thousands of Jobs an hour, finished Jobs that linger slow down the API server.
- **The GRPO pod.** One pod that waits until a group's results are in S3, computes advantages, updates the policy, writes it back, and submits the next batch of Jobs.

Done when the average reward in the GRPO pod's log climbs from about 0.3 to about 0.99, as on the laptop, with every episode run as its own pod.

## Stage 2: real rollouts at scale

The toy policy is replaced by a real model, and rollouts become a production system. There is still no trainer. This stage is useful alone as an evaluation platform.

```mermaid
flowchart LR
    O["Orchestrator: fills the queue"] --> Q[("SQS: 1 message = 1 trial")]
    Q -->|"KEDA watches the depth"| S["Sandbox Jobs: fetch, gym, agent, verifier (gVisor)"]
    S -->|"OpenAI API"| V["vLLM Service on a GPU node"]
    S -->|"graded trial"| B[("S3")]
    B --> E["Metrics exporter"] --> P["Prometheus + Grafana"]
```

- **The inference fleet.** A vLLM Deployment on the GPU pool behind a Service. The agent keeps its OpenAI-compatible client and only changes the base URL.
- **The queue.** The orchestrator writes trial messages to SQS instead of calling the Jobs API. KEDA starts Jobs from the queue depth. That separates "what should run" from "what is running", and gives retries and backpressure.
- **Isolation.** Once agents run code inside the sandbox, a plain container is not enough. On EKS the options, in order of effort: gVisor through a RuntimeClass, Kata containers or Firecracker on self-managed nodes, or one Fargate pod per trial.

The three throughput killers you will meet:

| Problem | What it looks like | The fix |
|---|---|---|
| Image pull time | Pulls take longer than episodes | Small images, a pull-through cache, a pre-pull DaemonSet |
| Job churn | The API server slows at thousands of Jobs a minute | Batch trials per Job, or move to Argo Workflows or Ray |
| Judge latency | Model-judge verifiers queue behind rollouts | A separate small inference fleet just for judges |

Done when one queue submission runs a 500-trial suite, sandbox pods scale out and back to zero, and per-task pass rates show in Grafana.

## Stage 3: close the training loop

Add the trainer and connect its output back to the inference fleet.

```mermaid
flowchart LR
    T["Trainer (GPU)"] -->|"A: write adapter"| S3[("S3")]
    S3 -->|"A: sidecar downloads and loads it"| V["vLLM"]
    T -.->|"B: direct broadcast over NCCL / RDMA"| V
```

- **Path A, checkpoint relay.** Every step (or every k steps) the trainer writes new weights to S3, and the vLLM pod loads them in place. Simple and easy to debug. Rollouts produced during the gap come from the previous policy.
- **Path B, direct broadcast.** The trainer streams weights straight to the inference processes, or trainer and sampler share GPUs. Faster, and much more complex. Use it only when measurements show staleness hurts.

**Staleness is the number to watch.** GRPO assumes episodes come from (nearly) the current policy. Measure the policy version used for each rollout against the version being trained, and graph it.

**Scheduling.** Training wants few, large, stable GPU allocations. Rollouts want many small, bursty ones. Keep them in separate pools and never let sandbox bursts evict the trainer.

At production scale, use an existing GRPO trainer (veRL or OpenRLHF) and spend your effort on the loop around it. This lab writes a small trainer by hand so every line can be read.

Done when the Part 2 result (reward climbing on a real language model) reproduces on the cluster, with the reward curve in Grafana.

## Operating it: cost and observability

Cost levers, biggest first: sandboxes on spot (a killed trial just goes back on the queue), inference scaled to zero outside runs, training GPUs reserved only when a run is scheduled, and taints so that a small pod never keeps an expensive GPU node alive.

Dashboards specific to RL:

| Dashboard | Why it matters |
|---|---|
| Mean reward per task over time | The product metric. A run that is not climbing is burning money |
| Share of zero-variance groups | Groups where every episode scored the same teach GRPO nothing |
| Format or parse error rate | A sudden jump usually means a broken verifier deploy or a model collapse |
| Policy staleness | The health of the loop itself |

The verifier is part of the infrastructure. A silent verifier bug does not page anyone; it trains the model on garbage for a week. Version verifiers, test them with known-good and known-bad trajectories, and alert on reward shifts after every verifier change.

## Build order

| Milestone | Done when |
|---|---|
| 1. Cluster and pools | EKS is up; CPU spot and GPU pools exist with taints; Karpenter scales a burst |
| 2. Toy loop | Stage 1 runs; reward climbs to about 0.99 |
| 3. Eval platform | Stage 2 runs a 500-trial suite from one submission; pass rates in Grafana |
| 4. Isolation | Sandboxes run under gVisor and cannot reach other pods or foreign S3 prefixes |
| 5. Training loop | Stage 3 trains a real model on the cluster; staleness is graphed |
| 6. Hardening | Spot interruption drills, verifier tests, known cost per 1,000 trials |

The status of each milestone in this repository is in [06-results-and-analysis.md](06-results-and-analysis.md#milestones).
