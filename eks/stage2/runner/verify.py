"""Runner step 3 (main container): the verifier, then the collector.

The verifier runs AFTER the agent and the gym are finished. It never talks to
them. It reads only the evidence on the shared /logs volume (the trajectory and
the gym's final state) plus the answer key, which exists only in this image.
Scoring is the same as the Part 1 gym:
  1.0  shipped with the cheapest carrier that can carry the order
  0.4  shipped, but with a more expensive carrier than needed
  0.0  a carrier refused the order, or the order was never shipped
"""
import json
import os
from pathlib import Path

LOGS = Path(os.environ.get("LOGS_DIR", "/logs"))
TRUTH = json.loads(Path("/app/ground_truth.json").read_text())


def verify():
    task = json.loads((LOGS / "task.json").read_text())
    traj = json.loads((LOGS / "agent" / "trajectory.json").read_text())
    final = json.loads((LOGS / "gym" / "state_after.json").read_text())
    truth = TRUTH[task["task_id"]]
    order = final["orders"][truth["order_id"]]
    names = [c["name"] for t in traj["turns"] for c in t["tool_calls"]]
    looked_first = bool(names) and names[0] == "get_order"

    if order["status"] == "refused":
        reward, reason = 0.0, "a carrier refused the package and the window was lost"
    elif order["status"] != "shipped":
        reward, reason = 0.0, "order was never shipped"
    elif order["carrier"] == truth["best_carrier"]:
        reward, reason = 1.0, f"shipped with the cheapest valid carrier ({truth['best_carrier']})"
    else:
        reward, reason = 0.4, (f"shipped with {order['carrier']}, but {truth['best_carrier']} "
                               f"was cheaper for {truth['weight_kg']}kg")
    result = {"reward": reward, "reason": reason, "looked_up_first": looked_first,
              "tool_calls": names, "stop_reason": traj["stop_reason"],
              "parse_error": traj["stop_reason"] == "parse_error", "turns": len(traj["turns"])}
    (LOGS / "verifier").mkdir(parents=True, exist_ok=True)
    (LOGS / "verifier" / "reward.json").write_text(json.dumps(result, indent=2))
    print(f"[verifier] {task['task_id']} trial {task['trial']}: reward {reward} ({reason}); "
          f"calls={names}")
    return task, result


if __name__ == "__main__":
    task = json.loads((LOGS / "task.json").read_text())
    if task.get("skip"):
        print("nothing to grade")
    else:
        task, result = verify()
        import collect
        collect.collect(task, result)
