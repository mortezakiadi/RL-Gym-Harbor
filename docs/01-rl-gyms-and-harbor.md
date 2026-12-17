# 1. RL gyms and Harbor, from zero

This page is for an engineer who is new to both ideas. It starts with the system view (boxes and messages) and leaves the software details for later.

## The two names

An **RL gym** is a small practice world for an AI agent. It holds some data, some tools that change that data, a list of tasks, and a grader that scores the result.

**Harbor** is the test runner. It starts the practice world, lets an agent work on one task inside it, then runs the grader and collects the score and the logs. Harbor is an open-source project (harborframework.com).

## What a gym physically is

The gyms in this research are built with **a custom-developed gym framework**. The framework is a Python package with a command-line tool. It gives every gym the same folder shape and the same base code (reset the world, run a tool, save a record, serve the tools over MCP). A gym author writes only the parts that are special to their domain.

A gym itself is just a folder of files. Nothing runs until a runner opens it.

```
my-gym/                            one plain folder: that is the gym
   gym.toml                        settings: name, default model
   environment/
      __init__.py                  Python code: the tools
      data/entities/orders.json    JSON: the world's data
   tasks/
      ship-order/
         instruction.md            text: what the agent must do
         tests/test.sh             script: the grader (verifier)
```

You can zip that folder, mail it, or put it in git.

## The words, with one running example

The example gym is a tiny shipping warehouse. It knows three carriers: usps (max 5 kg, $5), ups (max 10 kg, $10) and fedex (max 30 kg, $20). Order O-2 weighs 8 kg, so the right answer is ups, the cheapest carrier that accepts 8 kg.

| Word | What it means | In the shipping example |
|---|---|---|
| Gym | The practice world: data, tools, tasks and graders | The warehouse: an orders file, a `get_order` tool, a `ship` tool |
| Task | The job the agent is asked to do, written as text | "Ship order O-2 with the cheapest carrier that can carry it." |
| Agent | The program that tries the task, one tool call at a time | It decides: first look at the order, then pick a carrier |
| Model | The language model inside the agent that picks each next step | Qwen2.5-0.5B in this lab; a large hosted model in production |
| Tool | One action the agent can take | `get_order("O-2")` returns "8 kg, pending" |
| Episode | One full try, from start to stop | `get_order` → sees 8 kg → `ship(ups)` → stops |
| Trajectory | The written record of one episode | A JSON file listing both calls, their arguments and their results |
| Verifier | The grader. It reads the record and writes a score | A script that checks: is O-2 shipped, and with ups? |
| Reward | The score, between 0 and 1 | 1.0 for ups. fedex would score 0.4: it works, but costs more |
| Trial | One episode plus its grading, run by Harbor | The whole cycle, saved as one folder under `jobs/` |

## Why gyms and a shared runner exist

Before a shared framework, every team built its own gym in its own way. That caused three problems:

1. The same basic code (reset, run a tool, save the record) was copied into every gym, each copy with its own small bugs.
2. Tools that work across gyms (task generators, audits) needed special adapter code for each gym.
3. A score of 0.8 in one gym did not mean the same as 0.8 in another, because each team ran its tests differently.

The fix has two halves. The framework gives every gym the same shape. Harbor runs anything with that shape in the same way, in clean containers, so scores can be compared across gyms, machines and teams.

## Who talks to whom during one episode

```mermaid
sequenceDiagram
    participant M as Model
    participant A as Agent (the loop)
    participant G as Gym (MCP server)
    A->>G: 1. which tools do you have?
    G-->>A: 2. get_order, ship
    A->>M: 3. task text + tool list
    M-->>A: 4. call get_order("O-2")
    A->>G: 5. MCP call get_order("O-2")
    G-->>A: 6. {"weight_kg": 8}
    A->>M: 7. here is the result
    M-->>A: 8. call ship("O-2", "ups")
    A->>G: 9. MCP call ship(...)
    G-->>A: 10. shipped
    Note over A: writes trajectory.json
    Note over G: writes state files (before / after)
```

The model only picks the next step. The agent only carries messages and keeps the record. The gym only runs tools and keeps the data. Nobody grades during the episode.

**MCP** (Model Context Protocol) is a standard JSON message format for offering tools to an AI agent. Because it is a standard, any agent can talk to any gym.

## After the episode: grading

The verifier runs after the agent has stopped, in its own container. It never talks to the agent. It reads two kinds of evidence, the trajectory and the gym's state files, and writes one small file, `reward.json`.

A verifier can grade in three styles, and mix them: plain Python checks ("order O-123 must have status shipped"), ready-made checks from a library ("the agent called `refund_order` exactly once"), or a model acting as a judge against a written rubric (for soft things like tone).

One rule matters most: the gym never scores itself. All scoring lives in the task's verifier. That keeps the world and the grading apart, so one world can serve many tasks.

## How Harbor physically runs a trial

```mermaid
flowchart LR
    H["harbor run (one process on your machine)"] -->|1. reads task.toml + compose file| T["tasks/&lt;task&gt;/"]
    H -->|2. builds and starts| D
    subgraph D["Docker"]
      A["main container: the agent"] <-->|3. MCP| G["sidecar container: the gym's MCP server"]
      A -->|5. trajectory| L[("/logs volume")]
      G -->|5. state files| L
      V["verifier container (starts after the episode)"] -->|6. reads| L
    end
    A -->|4. model calls| M["model endpoint"]
    V -->|7. reward.json| J["jobs/&lt;trial&gt;/"]
```

1. Harbor reads the task folder: its settings and a docker-compose file that says which containers to start.
2. Harbor builds two images and starts them on one private network.
3. The main container runs the agent. The sidecar container runs the gym's MCP server. They talk MCP over that network.
4. When the agent needs the model, it calls the model endpoint. Credentials go into the container as environment variables.
5. Both containers write to one shared `/logs` volume: the agent writes the trajectory, the gym writes its state files.
6. When the episode ends, Harbor starts a third container, the verifier. It can see `/logs` but not the agent or the gym.
7. Harbor copies everything into `jobs/<trial>/` and deletes the containers. One trial is done.

The EKS version of this lab (Stage 2) copies this layout into one Kubernetes pod. See [04-lab-walkthrough.md](04-lab-walkthrough.md#stage-2).

## Laptop or cloud?

| | Way 1: laptop, no containers | Way 2: laptop with Docker | Way 3: cloud |
|---|---|---|---|
| What runs | Agent loop and gym in one Python process | Harbor starts the three containers above | Each trial gets its own isolated sandbox in the cloud |
| Good for | Writing and fixing a gym (seconds per run) | Real, comparable scores | Hundreds or thousands of trials |
| Needs Docker | no | yes | no |

This repository adds a fourth way: Kubernetes on Amazon EKS, built up in stages.

## Where the learning happens

Not inside the gym, and not inside Harbor. Those two produce trajectories and rewards. A training system such as GRPO uses them to change a model's weights. The two halves fit like this:

| GRPO needs | The gym + Harbor give |
|---|---|
| A prompt | One task |
| One sampled answer | One episode (trajectory) |
| A group of answers for the same prompt | Harbor running N trials of the same task |
| A score for each answer | The verifier's `reward.json` |

Rewards that a program can check, and that are hard to game, are what methods like GRPO train against. This is often called RLVR: reinforcement learning with verifiable rewards. GRPO itself is explained step by step in [05-grpo-explained.md](05-grpo-explained.md).

## Common questions

**Is a gym the same as Harbor?** No. The gym is the world with its tasks and graders. Harbor is the runner that executes tasks and collects scores.

**Can the agent read the answer key?** Not under Harbor. The verifier runs in its own container after the episode, and the agent's container never holds the grading code or the ground truth. The EKS version keeps the same rule: only the verifier's image contains the answer key, and it starts after the agent has exited.

**Do I need Docker to start?** No. Way 1 needs no containers. Docker is needed only for official, comparable scores.
