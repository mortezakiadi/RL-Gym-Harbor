"""The lab, end to end. Run it:   python3 run_lab.py

What you will watch:
  1. An untrained policy stumbles around the gym (reward ~0.2).
  2. GRPO trains it, using only group rewards from the verifier.
  3. The trained policy looks up the order first, then ships with the
     cheapest valid carrier (reward ~1.0) -- a two-step strategy nobody
     programmed. It fell out of the scores.
"""

import numpy as np

from gym_mini import TASKS
from policy import TablePolicy
from harbor_mini import run_trial
from grpo import grpo_update

ITERATIONS = 400
GROUP_SIZE = 8


def evaluate(policy, n=200):
    """Average reward across tasks (fresh episodes, no learning)."""
    rewards = [run_trial(policy, TASKS[i % len(TASKS)])["reward"]
               for i in range(n)]
    return float(np.mean(rewards))


def show_one_episode(policy, task):
    r = run_trial(policy, task)
    print(f'  task: "{task["instruction"]}"')
    for t in r["trajectory"]:
        print(f'    sees {t["observation"]:<9} -> calls {t["tool"]:<10}'
              f' -> {t["result"]}')
    print(f'  verifier: reward {r["reward"]}  ({r["reason"]})\n')


def main():
    policy = TablePolicy(seed=0)

    print("=" * 70)
    print("BEFORE TRAINING -- the policy knows nothing")
    print("=" * 70)
    print(f"average reward: {evaluate(policy):.2f}  (random tool calls)\n")
    show_one_episode(policy, TASKS[1])

    print("=" * 70)
    print(f"TRAINING -- {ITERATIONS} GRPO updates, group size {GROUP_SIZE}")
    print("=" * 70)
    for i in range(1, ITERATIONS + 1):
        # One step = a batch of all tasks, one group per task.
        grpo_update(policy, TASKS, group_size=GROUP_SIZE)
        if i % 50 == 0:
            print(f"  after {i:4d} updates: average reward "
                  f"{evaluate(policy, n=120):.2f}")

    print()
    print("=" * 70)
    print("AFTER TRAINING")
    print("=" * 70)
    print(f"average reward: {evaluate(policy):.2f}\n")
    for task in TASKS:
        show_one_episode(policy, task)

    print("The learned policy, printed as P(tool | observation):")
    policy.show()

    print("\nWriting three graded trials in Harbor's jobs/ layout ...")
    for i, task in enumerate(TASKS):
        run_trial(policy, task, out_dir=f"jobs/trial_{i:03d}_{task['id']}")
    print("Look inside jobs/: each trial has agent/trajectory.json "
          "and verifier/reward.json,\nthe same files real Harbor produces.")


if __name__ == "__main__":
    main()
