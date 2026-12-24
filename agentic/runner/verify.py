"""Runner step 3 (main container): the grader, then the collector.
The grader runs AFTER the agent and the gym are finished. It never talks to them. It reads only
the evidence on the shared /logs volume (the agent's trajectory and the gym's record of calls)
plus the answer key, which exists only in this image.
Outcome (the finished investigation):
  1.0  the right service AND the right cause
  0.4  the right service, but the wrong cause
  0.0  the wrong service (often a service that only suffered from the fault), or no diagnosis
Step points per turn (the Step Scorer, written here because only the grader knows the culprit):
  +1   the first time the agent looks at the culprit's metrics, logs or config
  -1   submitting a diagnosis that names a service the agent never looked at
  -0.5 repeating exactly the same call
Progress for reward shaping (phi): 0 at the start, 0.5 once the culprit has been looked at,
1 once the right service has been named. The trainer turns these into one score per try.
"""
import json
import os
from pathlib import Path
LOGS = Path(os.environ.get("LOGS_DIR", "/logs"))
TRUTH = json.loads(Path(os.environ.get("TRUTH_FILE", "/app/ground_truth.json")).read_text())
LOOK = ("get_metrics", "search_logs", "get_config")


def verify():
    task = json.loads((LOGS / "task.json").read_text())
    traj = json.loads((LOGS / "agent" / "trajectory.json").read_text())
    final = json.loads((LOGS / "gym" / "state_after.json").read_text())
    t = TRUTH[task["incident"]]
    d = final.get("diagnosis")
    if not d:
        reward, reason = 0.0, "no diagnosis was submitted"
    elif d["service"] == t["service"] and d["cause"] == t["cause"]:
        reward, reason = 1.0, f"right service and cause ({t['service']}: {t['cause']})"
    elif d["service"] == t["service"]:
        reward, reason = 0.4, f"right service ({t['service']}) but wrong cause: said {d['cause']}, it was {t['cause']}"
    elif d["service"] in t["victims"]:
        reward, reason = 0.0, f"blamed {d['service']}, which only suffered from the fault; the cause was {t['service']}: {t['cause']}"
    else:
        reward, reason = 0.0, f"blamed {d['service']}; the cause was {t['service']}: {t['cause']}"
    looked, seen, phi, turn_scores, first_look = set(), set(), 0.0, [], None
    names = []
    for i, turn in enumerate(traj["turns"]):
        step, calls, invalid = 0.0, 0, 0
        for c in turn["tool_calls"]:
            calls += 1
            names.append(c["name"])
            try:
                args = json.loads(c["arguments"] or "{}")
            except Exception:
                args = {}
            try:
                res = json.loads(c["result"])
            except Exception:
                res = {}
            failed = isinstance(res, dict) and "error" in res     # the tool's own error, not an error line inside the logs it returned
            if failed:
                invalid += 1
            key = c["name"] + json.dumps(args, sort_keys=True)
            if key in seen:
                step -= 0.5
            seen.add(key)
            if c["name"] in LOOK and not failed:
                svc = args.get("service")
                looked.add(svc)
                if svc == t["service"] and first_look is None:
                    first_look = len(names)
                    step += 1.0
                    phi = max(phi, 0.5)
            if c["name"] == "submit_diagnosis":
                if args.get("service") not in looked:
                    step -= 1.0
                if args.get("service") == t["service"]:
                    phi = 1.0
        turn_scores.append({"step": step, "calls": calls, "invalid": invalid, "phi": phi})
    result = {"reward": reward, "reason": reason, "diagnosis": d,
              "evidence_first": first_look is not None and (d is None or "submit_diagnosis" not in names[:first_look]),
              "looked_at": sorted(x for x in looked if x), "tool_calls": names, "turn_scores": turn_scores,
              "stop_reason": traj["stop_reason"], "parse_error": traj["stop_reason"] == "parse_error", "turns": len(traj["turns"])}
    (LOGS / "verifier").mkdir(parents=True, exist_ok=True)
    (LOGS / "verifier" / "reward.json").write_text(json.dumps(result, indent=2))
    print(f"[verifier] {task['task_id']} trial {task['trial']}: reward {reward} ({reason}); calls={names}")
    return task, result


if __name__ == "__main__":
    task = json.loads((LOGS / "task.json").read_text())
    if task.get("skip"):
        print("nothing to grade")
    else:
        task, result = verify()
        import collect
        collect.collect(task, result)
