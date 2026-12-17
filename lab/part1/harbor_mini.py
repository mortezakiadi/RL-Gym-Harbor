"""The runner: a 60-line Harbor.

Harbor's real job, reduced to its essence:
  1. set up a clean world (reset)
  2. let the agent work (the episode loop)
  3. run the verifier on the evidence
  4. collect everything into a jobs/<trial>/ folder

The output folder layout below is the same one real Harbor writes:
  jobs/<trial>/agent/trajectory.json
  jobs/<trial>/verifier/reward.json
"""

import json
from pathlib import Path

from gym_mini import MiniEnvironment, verify
from policy import ACTIONS

MAX_STEPS = 3


def run_trial(policy, task, out_dir=None):
    """One trial = one episode + one grading. Returns a result dict."""
    env = MiniEnvironment(task)                     # 1. clean world
    trajectory = []

    for step in range(MAX_STEPS):                   # 2. the episode loop
        obs = env.observation()
        action, probs = policy.act(obs)
        result = env.step(ACTIONS[action])
        trajectory.append({
            "step": step,
            "observation": obs,
            "tool": ACTIONS[action],
            "result": result,
            "probs": probs,          # kept so GRPO can compute gradients
            "action": int(action),
        })
        if env.episode_over:
            break

    final_state = env.get_state()
    reward, reason = verify(task, trajectory, final_state)   # 3. grade

    if out_dir is not None:                         # 4. collect, Harbor-style
        out = Path(out_dir)
        (out / "agent").mkdir(parents=True, exist_ok=True)
        (out / "verifier").mkdir(parents=True, exist_ok=True)
        clean = [{k: t[k] for k in ("step", "observation", "tool", "result")}
                 for t in trajectory]
        (out / "agent" / "trajectory.json").write_text(json.dumps(clean, indent=2))
        (out / "verifier" / "reward.json").write_text(
            json.dumps({"reward": reward, "reason": reason}, indent=2))

    return {"task": task, "trajectory": trajectory,
            "reward": reward, "reason": reason}


def run_group(policy, task, group_size):
    """GRPO's key ingredient: a GROUP of trials for the SAME task.

    Real command: harbor run -p tasks/<task> -n 8
    """
    return [run_trial(policy, task) for _ in range(group_size)]
