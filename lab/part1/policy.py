"""The policy: the thing GRPO trains. It plays the role of the model.

In real post-training, this is an LLM with billions of weights.
Here it is a tiny table: for each observation, a list of 5 numbers
(logits), one per tool. Softmax turns them into probabilities.
Small enough that you can print it and watch it learn.
"""

import numpy as np

from gym_mini import MiniEnvironment

ACTIONS = MiniEnvironment.TOOL_NAMES          # the 5 tools
OBSERVATIONS = ["start", "w:light", "w:medium", "w:heavy"]


class TablePolicy:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        # All logits start at zero: every tool equally likely. Pure ignorance.
        self.logits = {obs: np.zeros(len(ACTIONS)) for obs in OBSERVATIONS}

    def probs(self, obs):
        z = self.logits[obs]
        e = np.exp(z - z.max())
        return e / e.sum()

    def act(self, obs):
        """Sample one tool. Returns (action index, probabilities used)."""
        p = self.probs(obs)
        a = self.rng.choice(len(ACTIONS), p=p)
        return a, p

    def show(self):
        """Print the whole brain: P(tool | observation)."""
        header = "observation".ljust(12) + "".join(a.rjust(11) for a in ACTIONS)
        print(header)
        for obs in OBSERVATIONS:
            row = obs.ljust(12)
            row += "".join(f"{p:11.2f}" for p in self.probs(obs))
            print(row)
