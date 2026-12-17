"""Runs the Part 2 notebook on an EKS GPU node, unchanged, and keeps the evidence.

The notebook is the same grpo_colab.ipynb a learner runs on Colab. This script:
  1. skips the notebook's own `%pip install` cell (the image installs pinned versions)
  2. executes every other cell in order with a real Jupyter kernel
  3. appends one extra cell that saves the trainer's log history and the reward plot
  4. uploads the executed notebook and those files to S3
"""
import json
import os
import subprocess
import time

import boto3
import nbformat
from nbclient import NotebookClient

BUCKET = os.environ["BUCKET"]
PREFIX = os.environ.get("RUN_ID", "part2-run")
OUT = "/work/out"
os.makedirs(OUT, exist_ok=True)

nb = nbformat.read("/notebook/grpo_colab.ipynb", as_version=4)
for cell in nb.cells:
    if cell.cell_type == "code" and cell.source.lstrip().startswith("%pip"):
        cell.source = "# %pip install skipped on EKS: the image has pinned versions\n# " + cell.source

# Optional ablation: NB_REPLACE='[["learning_rate=5e-6", "learning_rate=5e-5"]]'
# swaps exact text in the code cells, so one run changes exactly one setting.
for old, new in json.loads(os.environ.get("NB_REPLACE", "[]")):
    hits = [c for c in nb.cells if c.cell_type == "code" and old in c.source]
    assert len(hits) == 1, f"expected exactly one cell containing {old!r}"
    hits[0].source = hits[0].source.replace(old, new)
    print(f"ablation: {old}  ->  {new}", flush=True)

nb.cells.append(nbformat.v4.new_code_cell(f'''
import json, torch, transformers, trl, peft
json.dump(trainer.state.log_history, open("{OUT}/log_history.json", "w"), indent=1)
plt.figure(figsize=(8, 4)); plt.plot(steps, rewards_log, marker="o")
plt.xlabel("GRPO step"); plt.ylabel("mean reward (from the gym verifier)")
plt.title("Part 2 on EKS: the verifier's scores, climbing"); plt.grid(alpha=0.3)
plt.savefig("{OUT}/reward_curve.png", dpi=140, bbox_inches="tight")
print("torch", torch.__version__, "| transformers", transformers.__version__,
      "| trl", trl.__version__, "| peft", peft.__version__)
print("GPU:", torch.cuda.get_device_name(0))
'''))

# A fair final check that the notebook does not have: the notebook's section 7
# samples orders 0, 1 and 2, which are all heavy (fedex). This cell scores 60 NEW
# orders, 20 per weight bucket, so a model that always says "fedex" cannot pass.
nb.cells.append(nbformat.v4.new_code_cell(f'''
import random, json
rng = random.Random(7)
buckets = {{"light (1-5 kg, usps)": (1, 5), "medium (6-10 kg, ups)": (6, 10), "heavy (11-28 kg, fedex)": (11, 28)}}
report = {{}}
for name, (lo, hi) in buckets.items():
    scores, answers = [], []
    for i in range(20):
        w = rng.randint(lo, hi)
        row = {{"prompt": [{{"role": "user", "content": PROMPT_TEMPLATE.format(order_id=f"E-{{i}}", weight=w)}}], "weight": w}}
        c = sample_group(row, n=1)[0]
        scores.append(verify(c, w)); answers.append(c.strip()[:30])
    report[name] = {{"mean_reward": sum(scores) / len(scores), "examples": answers[:3]}}
    print(f"{{name:26s}} mean reward {{report[name]['mean_reward']:.2f}}   e.g. {{answers[:2]}}")
json.dump(report, open("{OUT}/fair_eval.json", "w"), indent=1)
'''))

print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout, flush=True)
t0 = time.time()
client = NotebookClient(nb, timeout=7200, kernel_name="python3",
                        resources={"metadata": {"path": "/work"}})
try:
    client.execute()
    status = "ok"
except Exception as e:                       # keep the partial notebook as evidence
    status = f"failed: {type(e).__name__}: {e}"[:2000]
minutes = round((time.time() - t0) / 60, 1)
nbformat.write(nb, f"{OUT}/grpo_executed.ipynb")

# Print every cell's text output, so the pod log is a readable record of the run.
for i, cell in enumerate(nb.cells):
    if cell.cell_type != "code":
        continue
    for o in cell.get("outputs", []):
        text = o.get("text") or o.get("data", {}).get("text/plain", "")
        if text and "Training" not in text[:20]:
            print(f"--- cell {i} ---\n{text[-3000:]}", flush=True)

json.dump({"status": status, "minutes": minutes}, open(f"{OUT}/run_status.json", "w"))
s3 = boto3.client("s3")
for name in os.listdir(OUT):
    s3.upload_file(f"{OUT}/{name}", BUCKET, f"{PREFIX}/{name}")
print(f"status={status} minutes={minutes}; uploaded {sorted(os.listdir(OUT))}", flush=True)
