"""Build the incident task set: incidents.json (the gym's specs), instructions.json (what the agent
is told) and ground_truth.json (the grader's answer key).
Held-out tasks: every (fault, service) pair in EVAL_PAIRS appears ONLY in the held-out set, so the
test asks for faults in services the agent never saw them in during training; the rest of the
held-out set is drawn at random from the other pairs. Run: python make_tasks.py
"""
import json
import random
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gym"))
import world

N, N_EVAL = 600, 120
HERE = Path(__file__).resolve().parent
r = random.Random(11)
specs = world.make_specs(N)
pairs = sorted({(s["fault"], s["culprit"]) for s in specs})
movable = [p for p in pairs if len(world.FAULT_TARGETS[p[0]]) > 2]
EVAL_PAIRS = set(r.sample(movable, 6))
evals = [s for s in specs if (s["fault"], s["culprit"]) in EVAL_PAIRS]
rest = [s for s in specs if (s["fault"], s["culprit"]) not in EVAL_PAIRS]
evals += r.sample(rest, N_EVAL - len(evals))
eval_ids = {s["incident"] for s in evals}
instr, truth = {}, {}
for s in specs:
    w = world.World(s)
    instr[s["incident"]] = {"split": "eval" if s["incident"] in eval_ids else "train", "incident": s["incident"],
        "instruction": (f"You are on call for an online shop. Incident {s['incident']}: at {w.alert['fired_at']} this alert fired: "
                        f"\"{w.alert['text']}\". Customers are affected. Find the root cause: the service at fault and what is wrong "
                        "with it. Your tools only read (metrics, logs, deploys, configs); you cannot change anything. "
                        "Investigate, then call submit_diagnosis exactly once.")}
    truth[s["incident"]] = {"service": s["culprit"], "cause": s["fault"], "alert_service": s["alert_service"],
                            "victims": sorted(w.hit - {s["culprit"]})}
(HERE / "incidents.json").write_text(json.dumps(specs, indent=0))
(HERE / "instructions.json").write_text(json.dumps(instr, indent=0))
(HERE / "ground_truth.json").write_text(json.dumps(truth, indent=0))
print(f"{len(specs)} incidents: {N - len(eval_ids)} training, {len(eval_ids)} held out; held-out-only pairs: {sorted(EVAL_PAIRS)}")
