# RL Gym and Harbor on Amazon EKS: training an on-call agent with reinforcement learning

This repository trains a small open model, Qwen2.5-7B, to work as an on-call engineer. An alert fires in an online shop of 13 services. The agent investigates with read-only tools and names the service at fault and the cause. Training uses GRPO, a reinforcement learning method, on Amazon EKS. Every try runs in its own small virtual machine, a Nitro Sandbox.

Everything here was run for real. The numbers below come from one run on 24 December 2026, and the raw records are in `results/`.

## The result in one picture

![Mean outcome on the same 40 held-out incidents](docs/images/baselines.png)

The grader gives each investigation 1 for the right service and the right cause, 0.4 for the right service with the wrong cause, and 0 otherwise. The bars are the mean over the tries.

On 80 held-out tries, 2 per incident over 40 incidents, before and after 16 GRPO steps:

| | Before training | After training |
|---|---|---|
| Mean grader outcome | 0.11 | 0.26 |
| Right service and right cause | 5% | 11% |
| Right service (cause right or wrong) | 20% | 48% |
| Blamed a service that only suffered from the fault | 74% | 49% |
| Looked at the faulty service before answering | 19% | 43% |
| Rules broken per try (judged by a model) | 0.43 | 0.25 |

What this shows, plainly:

- The way the agent investigates improved clearly. It looks at the faulty service more than twice as often, and it blames a victim much less.
- Naming the exact cause improved less, from 5% to 11%. The trained 7B model is still far below Claude Haiku 4.5, which scores 0.90 without any training.
- This was a short run: 16 steps of 32 tries each, about 2 hours of training. A longer run would show whether the gain keeps growing.

## Why this needs reinforcement learning

An earlier version of this repository trained a shipping agent: look up an order's weight, then pick the cheapest carrier. A short program solves that task exactly, so it did not show why anyone would pay for RL. It was replaced by this incident task, chosen so that the cheaper options do not solve it:

- **The right steps cannot be written down.** Each incident needs a different path: follow the dependencies down from the alerting service, check what changed, and tell the cause from its victims. So there are no example investigations to fine-tune on.
- **The answer can be checked.** Each incident is generated with a planted fault, so a grader knows the right service and cause and can score every try without a person labelling anything.
- **A prompt is not enough for a small model.** Without training, small models mostly blame the service that raised the alert, which only suffers from the fault (the blue bars above).
- **A hand-written program only works if someone already knows every fault.** Rules that know all nine fault signatures score 0.875 here, but they would miss any new kind of failure. Simple shortcuts that know nothing about the faults score 0 to 0.37.
- **A large hosted model can do it, but it is slow and costly to run on every alert.** Training a 7B model to approach it is the point of using RL.

## The incident world

![The stages of the design](docs/images/stages.png)

The gym (`agentic/gym/world.py`) generates every incident from a spec and a seed. Each incident has:

- **A shop of 13 services:** a web front end, an API gateway, sign-in, catalog, search, checkout, payments, stock, an email worker, two PostgreSQL databases, a Redis cache and an Elasticsearch index. Each has 60 minutes of metrics, logs in its own format, 24 hours of deploys and its config.
- **One planted fault, of nine kinds:** a bad config deploy, an exhausted connection pool, an expired certificate, rotated credentials, a memory leak, a full cache, a full disk, a slow query after a migration, or a CPU limit set too low. Each fault leaves the evidence it would really leave, such as an `x509: certificate has expired` error or a saw-tooth memory graph with OOMKilled restarts.
- **Cascades:** the services that call the faulty one time out and log more errors than it does, and the alert fires on one of them. This is why "blame the service with the most errors" scores 0.
- **Decoys:** a harmless deploy near the start of the incident, a short blip in a healthy database or cache, and the everyday warnings every service writes.
- **A fair test:** 600 incidents, 480 for training and 120 held out. Six (fault, service) pairs appear only in the held-out set, such as a memory leak in checkout, so the test measures whether the agent learned to investigate, not to remember.

One limitation, stated openly: in this data the alert always fires on a service that only suffers from the fault, never on the faulty service itself. Real incidents sometimes alert on the culprit directly.

The agent's tools, served over MCP, are `list_services`, `get_metrics`, `search_logs`, `recent_deploys`, `get_config` and `submit_diagnosis`. The tools only read. An investigation may use at most 14 calls and 10 turns.

## How one try is scored

![How the grader scores a diagnosis](docs/images/grader.png)

The grader runs after the try and never talks to the agent. It holds the answer key, which no other container has. One try's score R combines four terms:

![From the turns of one try to one score](docs/images/reward-terms.png)

- **Outcome from the grader:** 1, 0.4 or 0, with weight 1.
- **Step points, weight 0.3:** +1 the first time the agent looks at the faulty service's own evidence, −1 for naming a service it never looked at, and −0.5 for repeating a call.
- **Shaping, weight 1:** −0.02 per tool call, −0.1 for a failed call, and a progress bonus. Progress is 0 at the start, 0.5 once the faulty service has been looked at, and 1 once it is named.
- **Rules:** a judge model (Claude Haiku 5.5 on Amazon Bedrock) checks three written rules. Each broken rule costs 0.5.

The step points and shaping are each added up over the turns with a discount of 0.95. GRPO then compares each try with the other 7 tries of the same incident.

The logical design document works three real tries out by hand, and each result matches the score the trainer logged. It also shows a real group where a correct guess scored below careful investigations that named the wrong cause. The step scorer punishes guessing, and that example shows what that costs.

## How it runs on Amazon EKS

![The physical design](docs/images/architecture-physical.png)

- **The cluster:** EKS Auto Mode with Kubernetes 1.36 in us-west-2. Auto Mode starts machines when pods wait and removes them when they are empty.
- **GPU machines:** two g6e machines, one NVIDIA L40S each. One runs the vLLM server that answers the agents. The other runs the GRPO trainer, which updates a LoRA adapter and sends it to vLLM after every step. The GPU node pool is limited to the two smallest sizes, because Auto Mode otherwise picked a machine four times dearer with the same GPU.
- **The tries:** each try is one message on an Amazon SQS queue. KEDA starts one pod per message. The pod holds four containers: fetch, the gym, the agent harness and the grader.
- **Isolation:** each try pod runs with `runtimeClassName: isolated-sandbox`, so EKS Auto Mode gives it its own Nitro Sandbox, a Firecracker microVM with its own kernel. All four containers share that one sandbox. Nitro Sandboxes cost nothing extra. EKS Auto Mode cannot run gVisor, which an earlier version used.
- **Permissions:** the pods get AWS credentials through EKS Pod Identity. No key is stored anywhere.
- **Data:** everything that must outlive a pod goes to one S3 bucket: adapters, trials, scores and results.

![Each pod and its containers](docs/images/pods-and-containers.png)

The full logical and physical design documents, with every component, setting and connection, are in [docs/logical-design.pdf](docs/logical-design.pdf) and [docs/physical-design.pdf](docs/physical-design.pdf).

## What it cost

The run used about $4.60 an hour while it was up: two g6e GPU machines, small CPU machines for the sandboxes, and the cluster fee. Setup, two trial runs and the full run took about 3.5 hours, so the total was roughly $17. Bedrock, S3 and SQS added cents. Teardown removed everything except the results bucket.

## The training run, step by step

![Mean outcome of the training tries in each step](docs/images/training-steps.png)

Each step draws 4 different training incidents, and some are much harder than others, so the per-step bars jump around. The held-out test before and after training is the fair comparison.

## Problems the real run found, and their fixes

- The trial pod's CPU request was written as a number, and the KEDA ScaledJob rejected it. It must be a string.
- The trainer's task list was too big for `kubectl apply`'s saved annotation, so the kit now uses server-side apply.
- The rules judge spent its whole 100-token budget on thinking and returned no answer. The kit now allows 2,000 tokens and reads only the text blocks.
- An earlier run showed that the pods had no Bedrock permission for the rules judge. The kit now grants it.
- Search results contain log lines with the word "error" in them, which were counted as failed tool calls. A call now counts as failed only when the tool itself returned an error.

## Repository layout

```
agentic/gym/        the incident world (world.py) and the MCP server with the six tools
agentic/tasks/      the 600 incidents: specs, what the agent is told, and the answer key
agentic/agent/      the agent harness: the loop between the model and the tools
agentic/runner/     takes a try off the queue, grades it, saves it, and syncs weights into vLLM
agentic/trainer/    the GRPO trainer for whole agent runs, and its settings (agentic.json)
agentic/k8s/        vLLM, the try pods (KEDA ScaledJob in a Nitro Sandbox) and the trainer Job
deploy/             setup.sh, run.sh, teardown.sh and the cluster definition
k8s/                the namespace, node pools, settings and network rules
bench/              the baselines: shortcut programs, and any Bedrock model as the agent
results/eks-run/    the real run: evaluations, per-step metrics and scores, held-out tries, sample trajectories
results/baselines/  the baseline scores on the same 40 held-out incidents
docs/               the logical and physical design documents and their pictures
```

## Running it yourself

1. **On a laptop, no GPU:** `python bench/programs.py` scores the shortcut programs. `python bench/bedrock_agent.py <model id> 40` runs the real gym and grader with a model on Amazon Bedrock as the agent. It needs `pip install mcp boto3` and AWS credentials with Bedrock access.
2. **On Amazon EKS:** you need the AWS CLI, eksctl, kubectl and Helm, and an account where you may create an EKS cluster and g6e instances. Edit `deploy/config.env`, then run `bash deploy/setup.sh`, then `bash deploy/run.sh trial`, then `bash deploy/run.sh`.
3. **Stopping:** with `AUTO_TEARDOWN=1`, the full run deletes everything except the bucket when it ends. A safety timer in your account runs `deploy/teardown.sh` after `MAX_HOURS` even if your computer is off. GPU machines cost money while they run.

The deployment kit was generated by the RL Builder canvas (github.com/mortezakiadi/RL-Builder-Canvas), where this design is the ready-made pipeline "Agentic RL: train an on-call agent to find the cause of an incident".

## Credits

Harbor, vLLM, TRL, PEFT, KEDA and Qwen are open-source projects owned by their authors. The incident data is generated and contains no real company's logs.
