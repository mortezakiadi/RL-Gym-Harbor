# 4. The lab, built for real on Amazon EKS

This is the build log. It follows the plan in [03-rl-infra-on-eks.md](03-rl-infra-on-eks.md) from the simplest piece to the full loop, one layer at a time. Every command below was run, every screenshot is real terminal output, and every problem hit on the way is written down with its fix. Account IDs, ARNs and endpoint IDs are masked in all screenshots.

| Step | What gets added | Hardware |
|---|---|---|
| [Stage 0](#stage-0) | The cluster, then Karpenter, gVisor, the NVIDIA device plugin, KEDA, Prometheus and Grafana, each with a check | CPU, then one GPU for the check |
| [Part 1 on the laptop](#laptop) | The original lab, unchanged, as the reference result | Laptop |
| [Stage 1](#stage-1) | The laptop lab with Kubernetes doing the runner's job | CPU only |
| [Part 2 on EKS](#part-2) | The GRPO notebook on a real language model, run on a GPU pod, plus an ablation | 1 GPU per run |
| [Stage 2](#stage-2) | vLLM, an SQS queue, KEDA-scaled gVisor sandboxes, network isolation, dashboards | CPU spot + 1 GPU |
| [Stage 3](#stage-3) | A GRPO trainer on its own GPU, weight sync into vLLM, staleness metrics | CPU spot + 2 GPUs |

Region: us-west-2. Kubernetes 1.37. Everything is tagged `project=rl-gym-harbor-lab` and deleted at the end ([teardown](#teardown)).

---

<a id="stage-0"></a>
## Stage 0: the platform

### 0.1 The cluster

[eks/cluster.yaml](../eks/cluster.yaml) creates one control plane and one small managed node group, `sandbox`, of spot Graviton nodes. That group runs the system pods (CoreDNS, Karpenter, KEDA, Prometheus). It also turns on the OIDC provider that IRSA needs, and creates the first two per-pod IAM roles.

```yaml
iam:
  withOIDC: true                     # needed for IRSA (per-pod AWS permissions)
  serviceAccounts:
    - metadata: {name: sandbox-writer, namespace: rl-lab}   # trial pods: read policy, write rollouts
      attachPolicy: {... "s3:GetObject", "s3:PutObject" on the lab bucket only ...}
managedNodeGroups:
  - name: sandbox
    instanceTypes: ["m7g.large", "m6g.large", "c7g.large"]   # Graviton (arm64)
    spot: true                       # trials are retry-safe, so spot is fine
```

```bash
eksctl create cluster -f eks/cluster.yaml
```

**Problem 1: no GPU capacity.** The first version of this file also had a fixed GPU node group with one `g5.xlarge`. EC2 answered `InsufficientInstanceCapacity` for that type in the chosen zone for 25 minutes, and eksctl timed out. A fixed node group asks for one instance type in fixed zones, so one empty zone blocks it. The fix was to delete that node group and let Karpenter choose GPU nodes instead, from four GPU families in every zone (see 0.2). Karpenter usually had a T4 node running within two minutes after that, because when one zone or type was full it tried the next.

![The cluster](screenshots/stage0-01-cluster.png)

The screenshot was taken during Stage 3. The two `sandbox` nodes are the managed group. The `sandbox-gvisor` and `gpu` nodes were launched by Karpenter. The five service accounts each have their own IAM role.

### 0.2 Karpenter (node autoscaling)

[eks/01-platform/karpenter/install-karpenter.sh](../eks/01-platform/karpenter/install-karpenter.sh) follows the Karpenter documentation's "migrating from Cluster Autoscaler" steps:

1. Create the **node role** that Karpenter-launched EC2 instances run as.
2. Create the **controller role**, trusted only by the `karpenter` service account through the cluster's OIDC provider. Its policy ([controller-policy.json](../eks/01-platform/karpenter/controller-policy.json)) may only terminate instances that carry a `karpenter.sh/nodepool` tag.
3. Add an **EKS access entry** so nodes with the node role may join the cluster.
4. Tag the cluster's subnets and security group with `karpenter.sh/discovery`.
5. Install the Helm chart, pinned to the managed `sandbox` node group, so Karpenter never runs on a node it might delete.

Karpenter then needs **node pools**. [nodepools.yaml](../eks/01-platform/karpenter/nodepools.yaml) defines two:

```yaml
# sandbox-gvisor: spot Graviton CPU nodes for trial pods
taints:
  - {key: sandbox, value: gvisor, effect: NoSchedule}     # only trial pods land here
requirements:
  - {key: karpenter.sh/capacity-type, operator: In, values: ["spot", "on-demand"]}
  - {key: karpenter.k8s.aws/instance-cpu, operator: In, values: ["2", "4", "8"]}
disruption:
  consolidationPolicy: WhenEmptyOrUnderutilized
  consolidateAfter: 1m             # scale back to zero quickly after a burst

# gpu: NVIDIA nodes for vLLM and the trainer
taints:
  - {key: nvidia.com/gpu, value: "true", effect: NoSchedule}   # only GPU work lands here
requirements:
  - {key: karpenter.k8s.aws/instance-family, operator: In, values: ["g4dn", "g5", "g6", "g6e"]}
disruption:
  consolidationPolicy: WhenEmpty
  consolidateAfter: 10m            # GPU nodes are slow to start: keep a short warm window
```

The taints implement the guide's cost rule: a small pod can never land on, and so keep alive, an expensive GPU node.

**Check: a burst of 30 pods.** [hello-burst.yaml](../eks/01-platform/karpenter/hello-burst.yaml) starts 30 pods that each ask for a quarter of a CPU. They do not fit on the existing nodes.

![Karpenter adds a node](screenshots/stage0-03-karpenter-burst-a.png)

Karpenter launched one 8-CPU spot node for all 30 pods within a minute.

![The burst completes](screenshots/stage0-04-karpenter-burst-b.png)

All 30 pods finished in 100 seconds, on the new node, under the gVisor kernel. About a minute later Karpenter removed the empty node again.

### 0.3 gVisor (sandbox isolation)

gVisor runs a container on a kernel written in user space (`runsc`), so the container's system calls never reach the host kernel directly. Two pieces make it work on EKS:

1. **The node installs it at boot.** The `sandbox-gvisor` EC2NodeClass carries user data: a shell script that downloads and checksums the gVisor release, and an EKS `NodeConfig` that registers `runsc` as a containerd runtime:

```yaml
curl -fsSLO ${URL}/gvisor.tar.zstd
curl -fsSLO ${URL}/gvisor.tar.zstd.sha512
sha512sum -c gvisor.tar.zstd.sha512
tar --zstd -xf gvisor.tar.zstd -C /usr/local/bin
...
kind: NodeConfig
spec:
  containerd:
    config: |
      [plugins."io.containerd.cri.v1.runtime".containerd.runtimes.runsc]
        runtime_type = "io.containerd.runsc.v1"
```

2. **A RuntimeClass points pods at it** ([runtimeclass.yaml](../eks/01-platform/gvisor/runtimeclass.yaml)). A pod that sets `runtimeClassName: gvisor` is sent only to nodes labelled `gvisor: installed`, and automatically tolerates their taint:

```yaml
kind: RuntimeClass
metadata: {name: gvisor}
handler: runsc
scheduling:
  nodeSelector: {gvisor: "installed"}
  tolerations: [{key: sandbox, operator: Equal, value: gvisor, effect: NoSchedule}]
```

**Problem 2: the old download URLs are gone.** The first version downloaded the `runsc` and `containerd-shim-runsc-v1` binaries separately. Those URLs now return 404: since mid-2026 gVisor ships one tarball, and `runsc` needs a `gvisor-bin/` folder kept next to it. The node booted without gVisor, and every gVisor pod failed with `binary not installed "containerd-shim-runsc-v1"`. The fix is the tarball install above, which follows the current gVisor install page.

**Check: the same command in two pods** ([gvisor-check.yaml](../eks/01-platform/gvisor/gvisor-check.yaml)).

![gVisor check](screenshots/stage0-05-gvisor.png)

The gVisor pod reports gVisor's own kernel (`4.19.0-gvisor`) and gVisor's boot messages. The normal pod reports the host's real kernel (`6.18…amzn2023`) and is not allowed to read the kernel log at all.

### 0.4 The NVIDIA device plugin, KEDA, Prometheus and Grafana

[install-addons.sh](../eks/01-platform/install-addons.sh) installs three Helm charts, each pinned to a version:

| Chart | Version | Why it is needed |
|---|---|---|
| `nvidia-device-plugin` | 0.20.2 | Advertises `nvidia.com/gpu` on GPU nodes, so a pod can ask for one GPU. It runs only on the `gpu` pool |
| `keda` | 2.21.2 | Starts trial Jobs from the SQS queue depth in Stage 2 |
| `kube-prometheus-stack` | 96.3.0 | Prometheus and Grafana. [monitoring-values.yaml](../eks/01-platform/monitoring-values.yaml) tells Prometheus to pick up PodMonitors from every namespace, and Grafana to load dashboards from labelled ConfigMaps |

![Add-ons installed](screenshots/stage0-02-addons.png)

**Check: a GPU pod** ([gpu-check.yaml](../eks/01-platform/gpu-check.yaml)) asks for `nvidia.com/gpu: 1` and runs `nvidia-smi`. Karpenter launched a `g4dn.xlarge` (one NVIDIA T4, 16 GB) for it, the device plugin advertised the GPU, and the pod saw a `Tesla T4` with driver 580.

---

<a id="laptop"></a>
## Part 1 on the laptop: the reference result

```bash
cd lab/part1 && python3 run_lab.py
```

The full output is in [results/laptop/run_lab_output.txt](../results/laptop/run_lab_output.txt). Average reward went from 0.30 before training to 0.99 after 400 updates. The learned table picks `get_order` first with probability 0.99, then the right carrier for each weight bucket. Stage 1 must reproduce this.

---

<a id="stage-1"></a>
## Stage 1: the toy lab with Kubernetes as the runner

Goal: the same lab, but every episode runs in its own pod, and results travel through S3. There is no GPU and no language model.

```mermaid
flowchart LR
    C["GRPO controller (one pod): orchestrator and trainer"] -->|"1. policy/vNNNN.json"| S3[("S3")]
    C -->|"2. one Indexed Job per task, 8 pods each"| J["24 trial pods per update"]
    J -->|"reads the policy"| S3
    J -->|"3. trajectory.json, reward.json, rollout.json"| S3
    S3 -->|"4. 24 graded episodes"| C
```

### The pieces

**One image for everything** ([Dockerfile](../eks/stage1/Dockerfile)): the lab's `part1/` code, plus two entry points. It is small on purpose, because image pull time becomes sandbox start time.

**The trial pod** ([trial_entrypoint.py](../eks/stage1/trial_entrypoint.py)) does exactly what Harbor does for one trial:

```python
saved = json.loads(s3.get_object(Bucket=args.bucket, Key=policy_key)["Body"].read())  # 1. the model
seed = int(hashlib.sha256(f"{args.run}/{args.iteration}/{args.task}/{index}".encode()).hexdigest()[:8], 16)
policy = TablePolicy(seed=seed)                                                        # own random seed
result = run_trial(policy, task, out_dir=out_dir)                                      # 2 + 3. episode + grade
for rel in ("agent/trajectory.json", "verifier/reward.json"):                          # 4. Harbor's layout
    s3.upload_file(f"{out_dir}/{rel}", args.bucket, f"{prefix}/{rel}")
```

The per-pod seed matters. Without it all eight pods of a group would make identical choices, every group would score the same, and GRPO would learn nothing.

**The trial Job** ([trial-job.yaml](../eks/stage1/manifests/trial-job.yaml)). One Indexed Job is one GRPO group. Kubernetes gives each of its 8 pods an index (`JOB_COMPLETION_INDEX` = 0 to 7).

```yaml
spec:
  completionMode: Indexed          # each pod gets JOB_COMPLETION_INDEX = 0..7
  completions: 8                   # group size
  parallelism: 8
  backoffLimit: 0                  # a failed trial is a result, not a retry
  ttlSecondsAfterFinished: 120     # Jobs must clean themselves up at scale
  template:
    spec:
      serviceAccountName: sandbox-writer    # IRSA: may read the policy, write rollouts
```

**The controller** ([grpo_controller.py](../eks/stage1/grpo_controller.py), deployed by [controller.yaml](../eks/stage1/manifests/controller.yaml)) runs as a Job, because a training run has an end. Its Role lets it create and read Jobs in its own namespace and nothing else. Each update it writes the policy, creates three Jobs (one per task), waits for 24 `rollout.json` files, and calls the lab's own GRPO function on them. How that math works is in [05-grpo-explained.md](05-grpo-explained.md#version-2-the-same-math-on-eks-stage-1).

```bash
kubectl apply -f eks/stage1/manifests/controller.yaml
kubectl logs -n rl-lab -f job/grpo-controller
```

### The result

![Stage 1 controller log](screenshots/stage1-01-controller-log.png)

400 updates, 9,600 trial pods, 179 minutes. The eval reward went from 0.30 to 0.96, and the learned table is the same as on the laptop: look first, then the cheapest valid carrier. No trial was lost (`missing 0` on every update) and staleness was 0 on every update.

![Stage 1 trajectories](screenshots/stage1-02-trajectories.png)

The same task, ship order O-2, at update 1 and at update 400, as the pods wrote it to S3. At update 1 the untrained policy called `done` straight away and scored 0. At update 400 it called `get_order`, saw 8 kg, shipped with ups, and scored 1.0.

The curves, and what the slower climb on EKS means, are on the [results page](06-results-and-analysis.md#stage-1).

---

<a id="part-2"></a>
## Part 2 on EKS: the GRPO notebook on a GPU pod

The lab's Part 2 is a notebook meant for Colab. Here it runs unchanged inside a pod on a GPU node.

[part2-job.yaml](../eks/stage3/part2-notebook/part2-job.yaml) asks for one `nvidia.com/gpu`, which makes Karpenter launch a GPU node. The notebook and [run_notebook.py](../eks/stage3/part2-notebook/run_notebook.py) are mounted from ConfigMaps. The runner:

1. skips the notebook's `%pip install` cell, because the container installs pinned versions (TRL 0.19.1, Transformers 4.53.2, PEFT 0.16.0) on PyTorch 2.7.1 with CUDA 12.6;
2. executes every cell with a real Jupyter kernel;
3. appends two cells: one saves the training log and the reward plot, and one scores 60 new orders, 20 per weight bucket (explained on the results page);
4. uploads the executed notebook and those files to S3.

```bash
kubectl create configmap part2-notebook -n rl-lab --from-file=lab/part2/grpo_colab.ipynb
kubectl create configmap part2-runner -n rl-lab --from-file=eks/stage3/part2-notebook/run_notebook.py
kubectl apply -f eks/stage3/part2-notebook/part2-job.yaml
```

One run takes about 5 to 7 minutes on a T4, plus 90 seconds to pull the 3.4 GB PyTorch image onto a new node.

**The ablation.** [run-ablation.sh](../eks/stage3/part2-notebook/run-ablation.sh) runs variants of the notebook in parallel, each on its own GPU node. Each variant changes exact text in one code cell (for example `learning_rate=5e-6,` becomes `learning_rate=5e-5,`), so a difference in the result belongs to that setting. The runner refuses to start if the text to change is not found exactly once.

```bash
bash eks/stage3/part2-notebook/run-ablation.sh temp15 lr5e5 temp15lr5e5 balanced balanced-big
```

**Problem 3: a batch of 32 does not fit on a T4.** Four prompts per step at batch size 32 ran out of the T4's 16 GB. The same 32 completions per step as 16 × 2 gradient-accumulation steps fit.

The results, which are the most instructive part of this repository, are on the [results page](06-results-and-analysis.md#part-2-ablation).

---

<a id="stage-2"></a>
## Stage 2: real rollouts at scale

Goal: replace the toy policy with a real language model, and make rollouts a system: a queue, autoscaled isolated sandboxes, and dashboards. There is still no trainer.

```mermaid
flowchart LR
    O["submit_suite.py: 500 messages"] --> Q[("SQS rl-lab-trials")]
    Q -->|"KEDA: one Job per waiting message, at most 40"| P
    subgraph P["one trial pod, runtimeClassName: gvisor"]
      F["fetch (init): one message -> /logs/task.json"] --> G["gym (native sidecar): MCP server"]
      G --- A["agent (init): thin loop"]
      A --> V["verifier (main): grade, upload, delete message"]
    end
    A -->|"OpenAI API + tools"| L["vLLM Service, Qwen2.5-0.5B, 1 T4"]
    V --> S3[("S3: Harbor layout per trial")]
    S3 --> E["rl-metrics exporter"] --> PR["Prometheus"] --> GR["Grafana"]
```

### The task set

[make_tasks.py](../eks/stage2/tasks/make_tasks.py) writes 500 shipping tasks: 100 for evaluation and 400 different ones for training. Unlike the Part 2 notebook, the weight is **not** in the instruction. The agent must call `get_order` to learn it, as in Part 1, so these are real multi-turn episodes.

The weights are balanced on purpose: one third of orders per best carrier. With plain uniform weights between 1 and 28 kg, fedex is the best answer for 18 of the 28 possible weights, and a model that always says "fedex" without looking would score about 0.8.

The script writes three files, one per image, so no container holds more than it needs: the instruction text goes to the agent image, the order weights to the gym image, and the answer key only to the verifier's image.

### Three images, one per role

| Image | Contents | Role |
|---|---|---|
| [gym](../eks/stage2/gym/server.py) | An MCP server with two tools, `get_order` and `ship`, and the orders data | The world. It writes `state_before.json` and `state_after.json` to `/logs` |
| [agent](../eks/stage2/agent/agent.py) | A thin loop: an OpenAI-compatible client and an MCP client | Asks the model, calls the gym's tools, records everything in `trajectory.json` |
| [runner](../eks/stage2/runner/) | `fetch.py`, `verify.py`, `collect.py`, the metrics exporter and the queue filler | Harbor's side of a trial. The only image with the answer key |

The gym's tools, as the model sees them through MCP:

```python
@mcp.tool()
def ship(order_id: str, carrier: Literal["usps", "ups", "fedex"]) -> dict:
    """Ship an order with a carrier. Carriers: usps (max 5 kg, $5),
    ups (max 10 kg, $10), fedex (max 30 kg, $20). A carrier refuses an order
    that is over its weight limit, and a refusal ends the episode."""
```

The agent is thin on purpose, as [02-agent-or-model.md](02-agent-or-model.md#activity-2-a-better-model-rl-post-training) explains: no retries, no format fixing, no hints. If the model writes a broken call, the episode ends and the verifier sees it.

### vLLM, the inference fleet

[vllm.yaml](../eks/stage2/manifests/vllm.yaml) runs vLLM 0.35.0 with Qwen2.5-0.5B-Instruct on one T4, behind a Service. Two flags turn on OpenAI-style tool calls parsed from Qwen's `<tool_call>` format:

```yaml
- --dtype=half                     # T4 has no bfloat16
- --enable-auto-tool-choice        # OpenAI-style tool calls ...
- --tool-call-parser=hermes        # ... parsed from Qwen's <tool_call> format
```

**Problem 4: a Service called `vllm` breaks vLLM.** Kubernetes injects environment variables for every Service into every pod, including `VLLM_PORT=tcp://10.100.x.x:8000` for a Service named `vllm`. vLLM reads `VLLM_PORT` as its own setting and stops with `VLLM_PORT 'tcp://…' appears to be a URI`. The fix is one line in the pod spec, `enableServiceLinks: false`.

A test request with the two tools returned a parsed tool call: `ship(order_id="O-0001", carrier="ups")`, 325 prompt tokens.

### The trial pod: Harbor's layout in one pod

[trial-scaledjob.yaml](../eks/stage2/manifests/trial-scaledjob.yaml) copies Harbor's container layout using Kubernetes native sidecars (an init container with `restartPolicy: Always` keeps running beside the rest):

```yaml
runtimeClassName: gvisor
initContainers:
  - name: fetch          # takes one message off the queue -> /logs/task.json
  - name: gym            # restartPolicy: Always -> a sidecar that runs for the whole trial
    restartPolicy: Always
  - name: agent          # runs the episode; the pod waits for it to exit
containers:
  - name: verifier       # starts only after the agent has exited
```

The order is the point. The verifier starts only after the agent has exited, and the four containers share only the `/logs` volume.

**KEDA** turns queue depth into Jobs:

```yaml
kind: ScaledJob
spec:
  maxReplicaCount: 40                 # at most 40 trials at once
  rollout: {strategy: gradual}        # editing this never deletes running trials (Problem 12)
  triggers:
    - type: aws-sqs-queue
      metadata:
        queueLength: "1"              # one Job per waiting message
        scaleOnInFlight: "false"      # messages already taken by a pod need no new pod
  jobTargetRef:
    backoffLimit: 0                   # a failed trial is retried through the queue, not here
```

KEDA reads the queue depth with its own IAM role, which may only call `sqs:GetQueueAttributes`. A message is deleted only after its results are in S3. If a pod dies first (for example on a spot reclaim), the message becomes visible again after 10 minutes and another pod runs the trial.

**Problem 5: the gym's startup probe failed.** The gym listens on `127.0.0.1` only, which kubelet's TCP probe cannot reach, so kubelet killed the gym after 60 seconds. The probe now runs inside the container.

**Problem 6: empty pods crashed.** KEDA sometimes starts a pod a moment after another pod took the last message. That pod found the queue empty, and the gym crashed on a missing order. The gym now serves an empty world in that case, and the pod finishes cleanly.

### Network isolation

gVisor protects the host kernel. A NetworkPolicy limits what a trial can reach ([networkpolicy.yaml](../eks/stage2/manifests/networkpolicy.yaml)): the cluster DNS, the vLLM Service, and HTTPS to AWS APIs outside the VPC. Nothing may connect into a trial pod.

```yaml
egress:
  - to: [{namespaceSelector: {...kube-system}, podSelector: {matchLabels: {k8s-app: kube-dns}}}]
  - to: [{podSelector: {matchLabels: {app: vllm}}}]
    ports: [{protocol: TCP, port: 8000}]
  - to: [{ipBlock: {cidr: 0.0.0.0/0, except: [192.168.0.0/16, 10.100.0.0/16]}}]
    ports: [{protocol: TCP, port: 443}]
```

Enforcement needs the VPC CNI's network policy agent, turned on with [enable-network-policy.sh](../eks/01-platform/enable-network-policy.sh).

**Problem 7: turning on network policies broke new nodes, an hour later.** The first `aws eks update-addon` call passed only the new setting. That update also removed the IAM role annotation from the CNI's service account. The running nodes kept working, because their CNI pods had started with the role. An hour later spot reclaimed both system nodes. Every replacement node then failed with `ec2:DescribeNetworkInterfaces … UnauthorizedOperation`, the CNI pod crash-looped, and the nodes stayed `NotReady` ("cni plugin not initialized"). CoreDNS and Karpenter had nowhere to run. The fix: pass `--service-account-role-arn` again in the same update, then restart the CNI pods. The script does both and prints the annotation as a check.

**Problem 8: the Kubernetes API was still reachable.** The first policy excluded only the VPC range from the HTTPS rule. The CNI matches Service traffic on the ClusterIP, so `kubernetes.default.svc:443` (10.100.0.1) still matched "any address on port 443". Excluding the Service range 10.100.0.0/16 closed it.

**Check** ([isolation-check.yaml](../eks/stage2/manifests/isolation-check.yaml)): a pod with the trial label and the gVisor runtime tries five connections.

![Isolation check](screenshots/stage2-04-isolation.png)

### Pre-pulling images

**Problem 9: "pull QPS exceeded".** When Stage 3 put 64 trials on a new node at once, that node made close to 200 image pulls, kubelet refused most of them, and trials waited minutes in back-off. [prepull-daemonset.yaml](../eks/stage2/manifests/prepull-daemonset.yaml) pulls the three sandbox images once, as soon as a gVisor node joins. This is the pre-pull DaemonSet from the guide's throughput table.

### The run: 500 trials from one submission

```bash
kubectl apply -f eks/stage2/manifests/submit-suite-job.yaml   # 100 eval tasks x 5 trials
```

![Submit](screenshots/stage2-01-submit.png)

![Scale-out](screenshots/stage2-02-keda-scale-out.png)

90 seconds after the submission, 470 messages were waiting and 30 were in flight. KEDA had started 44 trial pods, and Karpenter had added two spot gVisor nodes. All 500 trials finished in 24 minutes. Afterwards the sandbox pods went to zero and Karpenter removed the gVisor nodes.

Each trial left a Harbor-style folder in S3: `eval-base/trials/<task>/trial-NN/` with `agent/trajectory.json`, `gym/state_before.json`, `gym/state_after.json` and `verifier/reward.json`.

### Dashboards

The [metrics exporter](../eks/stage2/runner/exporter.py) reads the per-trial summaries from S3 every 20 seconds and serves the four RL dashboards from the guide: mean reward per suite and per weight bucket, the parse error rate, the share of zero-variance groups, and, for Stage 3, policy staleness and weight-sync time. Prometheus scrapes it through a PodMonitor, and also scrapes vLLM's own metrics. [rl-lab-dashboard.yaml](../eks/stage2/dashboards/rl-lab-dashboard.yaml) is the Grafana dashboard, loaded from a labelled ConfigMap.

![Grafana](screenshots/grafana-rl-lab.png)

The numbers are analysed on the [results page](06-results-and-analysis.md#stage-2).

---

<a id="stage-3"></a>
## Stage 3: closing the loop

Goal: add a trainer and connect its output back to vLLM, so the model that produces rollouts is the model being trained.

```mermaid
sequenceDiagram
    participant T as Trainer (GPU 2)
    participant S as S3
    participant Y as sync sidecar (vLLM pod)
    participant V as vLLM (GPU 1)
    participant Q as SQS + KEDA sandboxes
    loop every GRPO step
      T->>S: save LoRA adapter v_n
      T->>Y: POST /sync {version: n}
      Y->>S: download adapter v_n
      Y->>V: /v1/load_lora_adapter policy-v_n
      T->>Q: 8 tasks x 8 trials, model = policy-v_n
      Q->>V: multi-turn episodes
      Q->>S: graded trajectories (with token ids)
      S->>T: 64 results
      T->>T: advantages per group, one gradient step
      T->>S: step metrics (reward, zero-var, staleness, sync time)
    end
```

### vLLM that can take new weights while it runs

[vllm-lora.yaml](../eks/stage3/manifests/vllm-lora.yaml) changes the Stage 2 Deployment in three ways:

```yaml
- --enable-lora
- --max-lora-rank=16
- --max-loras=2                    # the current policy and the one before it
env:
  - {name: VLLM_ALLOW_RUNTIME_LORA_UPDATING, value: "True"}
```

and adds a **sync sidecar** ([vllm_sync.py](../eks/stage2/runner/vllm_sync.py)). This is weight-sync Path A from the guide, the checkpoint relay. The sidecar downloads each adapter the trainer publishes, asks vLLM to load it under a new name such as `policy-v0007`, and unloads the adapter from two versions back so GPU memory stays flat. It has its own IAM role that can only read `stage3/policy/*`.

LoRA keeps the relay cheap: the adapter is about 35 MB, against roughly 1 GB for the full model. Measured sync time was about 1.1 seconds per step, of which download was about 0.4 seconds.

**Problem 10: a restarted trainer could not publish.** When the trainer was restarted, its first sync asked vLLM to load `policy-v0001` again. vLLM refused, because that name was already loaded, and the sync returned HTTP 500. The sidecar now loads with `load_inplace: true`, which replaces an adapter of the same name. It also logs vLLM's error text, which it did not do at first.

### The trainer

[trainer-job.yaml](../eks/stage3/manifests/trainer-job.yaml) runs [trainer.py](../eks/stage3/trainer/trainer.py) on its own GPU node. A pod anti-affinity rule keeps it off the vLLM node, as the guide recommends: training wants a stable GPU, rollouts want bursts. The token-level GRPO loss is explained in [05-grpo-explained.md](05-grpo-explained.md#version-3-tokens-of-a-real-language-model-stage-3).

Each step logs one line, also saved to S3 and shown in Grafana:

```
step   3: reward 0.56  lookup-first 0.00  parse-err 0.02  zero-var 0.12  staleness 0  sync 1.1s
          rollouts 71s  train 52s  kl 0.0032  rebuild-mismatch 0.00
```

- `staleness 0`: every rollout came from the policy version being trained. The loop is synchronous, so this is 0 by design; the trainer still measures it from the rollouts.
- `rebuild-mismatch 0.00`: the trainer rebuilt every prompt to exactly the length vLLM reported.
- `rollouts 60–90 s`, `train 20–60 s`: one step takes about two minutes for 64 multi-turn episodes.

**Problem 11: the first trainer pod was stopped after three minutes.** Kubelet stopped the container (`Killing … Stopping container trainer`) while Karpenter was adding and removing nodes for a burst of sandbox pods. The logs kept do not show which component asked for it, so the cause is not confirmed. The trainer pod now carries the annotation `karpenter.sh/do-not-disrupt: "true"`, which stops Karpenter from voluntarily removing its node during a run. The annotation was added after that; the next run was not interrupted either.

**Problem 12: editing the ScaledJob killed running trials.** Two changes were applied to the trial ScaledJob while a training run was going (a new agent image, then bigger CPU requests). By default KEDA deletes running Jobs whenever a ScaledJob is edited. The deleted pods had already taken their queue messages, so those messages stayed invisible until the 10-minute visibility timeout. One GRPO step waited the trainer's full 15 minutes and trained on 47 of its 64 trials. The fix is one line, `rollout: {strategy: gradual}`, which makes KEDA leave running Jobs alone and use the new spec for new Jobs only.

What the two training runs learned is on the [results page](06-results-and-analysis.md#stage-3).

---

<a id="teardown"></a>
## Teardown

[eks/teardown.sh](../eks/teardown.sh) deletes, in this order: the Kubernetes workloads (so Karpenter removes its nodes), the Karpenter-launched instances and launch templates, the IAM roles and policies created outside eksctl, the cluster (`eksctl delete cluster`), the SQS queue, the ECR repositories and the S3 bucket. It then lists anything still tagged `project=rl-gym-harbor-lab`. The run of that check is shown at the end of the [results page](06-results-and-analysis.md#teardown).
