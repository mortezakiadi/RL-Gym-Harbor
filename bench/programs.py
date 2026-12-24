"""Shortcut programs on the held-out incidents: what you get without a model.
Run from the repository root: python bench/programs.py
"""
import json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent / "agentic"
sys.path.insert(0, str(ROOT / "gym")); import world
specs = {s["incident"]: s for s in json.load(open(ROOT / "tasks/incidents.json"))}
instr = json.load(open(ROOT / "tasks/instructions.json")); truth = json.load(open(ROOT / "tasks/ground_truth.json"))
ev = [k for k, v in instr.items() if v["split"] == "eval"][:40]      # the 40 incidents the trainer evaluates on
def err_lines(lines): return sum(1 for l in lines if re.search(r'ERROR|"level": 50|"error"|" 50[34] ', l))
def anomalous(w, s):
    m = w.metrics[s]; a = w.start; e = m["error_rate_pct"]; L = m["latency_p99_ms"]
    return max(e[a:]) > 3 * (sum(e[:a]) / a + 0.3) or max(L[a:]) > 3 * (sum(L[:a]) / a)
SIGNATURES = [("x509|CERTIFICATE_VERIFY", "expired_certificate"), ("password authentication", "expired_credentials"),
              ("OutOfMemory|OOMKilled|out of memory|MemoryError", "memory_leak"), ("maxmemory", "cache_out_of_memory"),
              ("No space left|flood stage", "disk_full"), ("duration: \\d{4}", "slow_query"),
              ("Connection is not available|pool exhausted", "connection_pool_exhausted"), ("liveness probe|took \\d{4}ms", "cpu_throttling")]
def cause_of(w, s):
    txt = "\n".join(w.logs[s])
    return next((c for pat, c in SIGNATURES if re.search(pat, txt)), "bad_config_deploy")
NAMES = {"alert": "Blame the alerting service", "most_errors": "Blame the service with the most error lines",
         "latest_deploy": "Blame the latest deploy", "deepest": "Follow the anomalies down the dependencies (no fault knowledge)",
         "expert": "Hand-written rules that know all nine fault signatures"}
score = {k: 0.0 for k in NAMES}
for k in ev:
    w = world.World(specs[k]); t = truth[k]
    g = lambda s, c: 1.0 if (s == t["service"] and c == t["cause"]) else (0.4 if s == t["service"] else 0.0)
    score["alert"] += g(t["alert_service"], "bad_config_deploy")
    score["most_errors"] += g(max(world.SERVICES, key=lambda s: err_lines(w.logs[s])), "bad_config_deploy")
    score["latest_deploy"] += g([d for d in w.deploys if d["at"] <= w.now][0]["service"], "bad_config_deploy")
    an = [s for s in world.SERVICES if anomalous(w, s)]
    leaf = [s for s in an if not any(d in an for d in world.SERVICES[s][2])] or an or ["api-gateway"]
    s3 = max(leaf, key=lambda s: max(w.metrics[s]["error_rate_pct"]))
    score["deepest"] += g(s3, "bad_config_deploy"); score["expert"] += g(s3, cause_of(w, s3))
out = [{"name": NAMES[k], "kind": "program", "mean_outcome": round(v / len(ev), 3), "n": len(ev)} for k, v in score.items()]
print(json.dumps(out, indent=1))
