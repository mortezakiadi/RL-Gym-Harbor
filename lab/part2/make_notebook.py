"""Builds grpo_colab.ipynb. Run: python3 make_notebook.py"""
import json

def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text}

def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": text}

cells = [

md("""# Part 2 — GRPO on a real LLM, graded by a gym verifier

This notebook repeats Part 1 of the lab, but the policy is now a **real language model**
(Qwen2.5-0.5B-Instruct) trained with **TRL's GRPOTrainer**.

The mapping to the real stack:

| This notebook | Real stack |
|---|---|
| The `verify()` function below | A gym task's verifier (`tests/test.sh`) |
| One prompt about an order | One task (`instruction.md`) |
| One sampled completion | One episode / trajectory |
| `num_generations = 8` | Harbor running 8 trials of the same task |
| `GRPOTrainer` | The post-training side that consumes rewards |

**Runtime:** use a GPU (Colab: Runtime → Change runtime type → T4 GPU).
Training takes roughly 15–30 minutes on a T4.

**Simplification to be honest about:** real gym episodes are multi-turn
(many tool calls over MCP). GRPOTrainer is single-turn: one prompt, one
completion. So here the prompt already contains the order details, and the
model's whole job is to make ONE correct decision in ONE correctly
formatted tool call. The learning mechanics are identical."""),

code("""%pip install -q "trl>=0.14" "transformers>=4.47" accelerate datasets peft"""),

md("""## 1. The gym (reduced to one decision)

Same warehouse as Part 1. Three carriers, each with a weight limit and a price.
The right answer for an order is the **cheapest carrier that accepts its weight**.

The `verify()` function is the gym verifier: it reads what the model produced
and returns a reward between 0 and 1. Notice the reward shaping — partially
correct answers get partial credit, so the model always has a gradient to climb:

- `1.0` correct format AND the cheapest valid carrier
- `0.4` correct format, valid carrier, but a more expensive one
- `0.15` correct format, but that carrier refuses this weight
- `0.05` the carrier name appears somewhere, but the format is wrong
- `0.0` anything else"""),

code('''import re, random

CARRIERS = {"usps": (5, 5), "ups": (10, 10), "fedex": (30, 20)}

def cheapest_valid_carrier(weight_kg):
    options = [(price, name) for name, (max_kg, price) in CARRIERS.items()
               if weight_kg <= max_kg]
    return min(options)[1]

PROMPT_TEMPLATE = """You work in a shipping warehouse.

Carriers:
- usps: max 5 kg, costs $5
- ups: max 10 kg, costs $10
- fedex: max 30 kg, costs $20

Order {order_id} weighs {weight} kg.

Ship this order with the cheapest carrier that can carry it.
Answer with EXACTLY one tool call in this format and nothing else:
ship(carrier="<carrier_name>")"""

TOOL_CALL = re.compile(r'ship\\(carrier="(usps|ups|fedex)"\\)')

def verify(completion_text, weight):
    """The gym verifier: text in, reward out."""
    m = TOOL_CALL.search(completion_text)
    if not m:
        if any(c in completion_text.lower() for c in CARRIERS):
            return 0.05          # right idea, wrong format
        return 0.0
    carrier = m.group(1)
    max_kg, _ = CARRIERS[carrier]
    if weight > max_kg:
        return 0.15              # well formed, but the carrier refuses
    if carrier == cheapest_valid_carrier(weight):
        return 1.0               # cheapest valid carrier
    return 0.4                   # valid but too expensive'''),

md("""## 2. The dataset: many tasks

Each row is one task — one order with a random weight. In the real stack this
is a dataset of task folders; Harbor would run a group of trials per task."""),

code('''from datasets import Dataset

random.seed(0)

def make_row(i):
    weight = random.randint(1, 28)
    prompt = PROMPT_TEMPLATE.format(order_id=f"O-{i:04d}", weight=weight)
    return {"prompt": [{"role": "user", "content": prompt}],
            "weight": weight}

train_dataset = Dataset.from_list([make_row(i) for i in range(1500)])
print(train_dataset)
print(train_dataset[0]["prompt"][0]["content"])'''),

md("""## 3. The reward function, in TRL's shape

GRPOTrainer calls this with a batch of completions. Extra dataset columns
(our `weight`) arrive as keyword arguments. This function IS the verifier —
the only training signal the model will ever get."""),

code('''def gym_reward(completions, weight, **kwargs):
    rewards = []
    for completion, w in zip(completions, weight):
        text = completion[0]["content"] if isinstance(completion, list) else completion
        rewards.append(verify(text, w))
    return rewards'''),

md("""## 4. Look at one GROUP before training

GRPO's unit of learning: several completions for the SAME prompt, each scored.
The group average is the baseline; completions above it get pushed up."""),

code('''import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, torch_dtype="auto", device_map="auto")

def sample_group(row, n=8, max_new_tokens=40):
    text = tokenizer.apply_chat_template(
        row["prompt"], tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, do_sample=True, temperature=1.0,
                         num_return_sequences=n,
                         max_new_tokens=max_new_tokens,
                         pad_token_id=tokenizer.eos_token_id)
    comps = tokenizer.batch_decode(out[:, inputs.input_ids.shape[1]:],
                                   skip_special_tokens=True)
    return comps

row = train_dataset[0]
group = sample_group(row)
rewards = [verify(c, row["weight"]) for c in group]
print(f'order weight: {row["weight"]} kg  '
      f'(best carrier: {cheapest_valid_carrier(row["weight"])})\\n')
for c, r in zip(group, rewards):
    print(f"reward {r:4.2f} | {c.strip()[:90]!r}")
print(f"\\ngroup mean (the baseline): {sum(rewards)/len(rewards):.2f}")'''),

md("""## 5. Train with GRPO

The two numbers that matter most:

- `num_generations=8` — the **G** in GRPO: the group size per prompt.
- `beta` — the KL penalty that keeps the model close to its starting point
  (the safety feature Part 1 skipped).

LoRA keeps memory small enough for a free Colab T4."""),

code('''from trl import GRPOConfig, GRPOTrainer
from peft import LoraConfig

config = GRPOConfig(
    output_dir="grpo-shipping",
    learning_rate=5e-6,
    per_device_train_batch_size=8,
    num_generations=8,
    max_prompt_length=256,
    max_completion_length=40,
    max_steps=150,
    logging_steps=5,
    beta=0.04,
    report_to="none",
)

trainer = GRPOTrainer(
    model=MODEL_NAME,
    reward_funcs=gym_reward,
    args=config,
    train_dataset=train_dataset,
    peft_config=LoraConfig(r=16, lora_alpha=32,
                           target_modules="all-linear",
                           task_type="CAUSAL_LM"),
)
trainer.train()'''),

md("""## 6. Watch the reward climb"""),

code('''import matplotlib.pyplot as plt

steps, rewards_log = [], []
for entry in trainer.state.log_history:
    if "reward" in entry:
        steps.append(entry["step"])
        rewards_log.append(entry["reward"])

plt.figure(figsize=(8, 4))
plt.plot(steps, rewards_log)
plt.xlabel("GRPO step")
plt.ylabel("mean reward (from the gym verifier)")
plt.title("The verifier's scores, climbing")
plt.grid(alpha=0.3)
plt.show()'''),

md("""## 7. After training: sample a group again

Compare with section 4. The completions should now be correctly formatted
tool calls naming the cheapest valid carrier, and the group mean should be
near 1.0."""),

code('''model = trainer.model.eval()

for idx in [0, 1, 2]:
    row = train_dataset[idx]
    group = sample_group(row, n=4)
    rewards = [verify(c, row["weight"]) for c in group]
    print(f'\\norder weight {row["weight"]} kg '
          f'(best: {cheapest_valid_carrier(row["weight"])})')
    for c, r in zip(group, rewards):
        print(f"  reward {r:4.2f} | {c.strip()[:80]!r}")'''),

md("""## What you just did, in real-stack words

1. You built a **gym** (an environment with a ground truth and a verifier).
2. You ran **groups of trials** per task — that is Harbor's job
   (`harbor run ... -n 8`), done here by GRPOTrainer's sampler.
3. The **verifier** turned each trajectory into a reward.
4. **GRPO** pushed the model toward completions that beat their group average.

That is the whole pipeline: *gym → rollouts → rewards → GRPO → better model*.
The real stack separates these into different systems (MCP gyms, Harbor on
isolated sandboxes, a training cluster) and makes episodes multi-turn — but the loop
you just watched is the same loop.

**Things to try**
- Set `num_generations=2`. Learning gets noisy — tiny groups make a bad baseline.
- Remove the `0.4` partial credit in `verify()` (make it 1.0-or-nothing).
  Early training starves: almost every group scores all-zero, and a group
  with identical rewards teaches nothing.
- Change a price so two carriers tie — watch what the model settles on.
- Reward hacking: give 0.5 whenever the word "fedex" appears. See how long
  the model takes to find and abuse it."""),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"name": "python3", "display_name": "Python 3",
                       "language": "python"},
        "language_info": {"name": "python"},
        "colab": {"provenance": [], "gpuType": "T4"},
        "accelerator": "GPU",
    },
    "cells": cells,
}

with open("grpo_colab.ipynb", "w") as f:
    json.dump(nb, f, indent=1)
print("wrote grpo_colab.ipynb with", len(cells), "cells")
