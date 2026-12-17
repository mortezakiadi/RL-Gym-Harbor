"""GRPO, written out by hand. ~40 lines of real logic.

The whole idea of Group Relative Policy Optimization:

  1. For one task, sample a GROUP of episodes from the current policy.
  2. Grade each one with the verifier -> rewards r_1 .. r_G.
  3. Advantage of each episode = how much it beat the group:
         A_i = (r_i - mean(r)) / (std(r) + eps)
     No value network, no critic. The group IS the baseline.
     (PPO needs a second model to estimate this baseline. GRPO does not.
      That is the main difference, and the reason GRPO is cheaper.)
  4. Make every action in above-average episodes more likely,
     every action in below-average episodes less likely:
         gradient of log P(action | obs), scaled by A_i.

Real GRPO adds two safety features we skip here (see README exercise 4):
a clipped ratio and a KL penalty, both of which stop the policy from
jumping too far in one update.
"""

import numpy as np

from harbor_mini import run_group
from policy import ACTIONS


def grpo_update(policy, tasks, group_size=8, lr=0.4):
    """One GRPO step over a batch of tasks. Returns the mean reward.

    Important detail, true in real GRPO too: one training step covers
    MANY prompts, and each prompt gets its OWN group. Advantages are
    computed inside each group (you are only compared against episodes
    of the same task), but the policy update sums over all of them.
    If you train on one task at a time, the policy just memorizes that
    task's answer and forgets the others -- try it (README exercise 2).
    """
    groups = [run_group(policy, task, group_size) for task in tasks]  # steps 1 + 2
    return grpo_update_from_groups(policy, groups, lr=lr)


def grpo_update_from_groups(policy, groups, lr=0.4):
    """Steps 3 + 4 only: update the policy from groups that are already graded.

    Each group is a list of episodes for ONE task. Each episode is a dict with
    "reward" and "trajectory" (steps holding "observation", "action", "probs").
    On the laptop the groups come from run_group(). On EKS they come from
    trial pods that each ran one episode and uploaded it to S3. Same math.
    """
    grads = {obs: np.zeros(len(ACTIONS)) for obs in policy.logits}
    all_rewards = []

    for group in groups:
        group_size = len(group)
        rewards = np.array([g["reward"] for g in group])
        all_rewards.extend(rewards)

        std = rewards.std()
        if std < 1e-8:
            # Every episode in this group got the same reward -> no one
            # beat anyone -> zero signal. GRPO learns NOTHING from such
            # a group. (This is why group size and task difficulty matter.)
            continue

        advantages = (rewards - rewards.mean()) / (std + 1e-8)   # step 3

        for episode, adv in zip(group, advantages):              # step 4
            for t in episode["trajectory"]:
                onehot = np.zeros(len(ACTIONS))
                onehot[t["action"]] = 1.0
                # d/d_logits of log softmax(chosen) = onehot - probs
                grads[t["observation"]] += adv * (onehot - np.asarray(t["probs"])) / group_size

    for obs in policy.logits:
        policy.logits[obs] += lr * grads[obs] / len(groups)

    return float(np.mean(all_rewards))
