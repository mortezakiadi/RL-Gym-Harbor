# 2. Agent or model? What you improve when you run gyms

People say "we run an agent in the gym under Harbor." The agent is not the model. The agent contains the model. So when scores go up, what got better: the agent around the model, or the model itself?

The gym and Harbor do not care. They measure the whole stack. What you are improving depends on which layer you change between runs.

## One trial scores three layers at once

```mermaid
flowchart LR
    subgraph S["reward = f(model + harness + gym)"]
      H["Harness (the agent): the loop, prompts, tool descriptions, retry and stop rules"]
      M["Model: the weights. The only part that can be trained"]
      G["Gym: tasks, tools and the verifier. Held fixed, because it is the ruler"]
    end
    S --> R["reward.json"]
```

- **The model** is the weights. It reads text and picks the next step.
- **The harness** is everything wrapped around the model: the loop that feeds it the task, the system prompt, the tool descriptions, the retry logic and the stopping rule. It is code in a repository. You edit it; you do not train it.
- **The gym** is the world and the grading. It is normally held fixed. If you change the ruler between two measurements, the numbers mean nothing.

The rule everything below rests on: **credit an improvement only to the layer you changed while the others were held fixed.**

## The three activities

| | 1. Harness engineering | 2. RL post-training | 3. Benchmarking |
|---|---|---|---|
| You change | Prompts, tool docs, retry and stop logic | Model weights (for example with GRPO) | Which finished model is plugged in |
| You freeze | Model and gym | Harness (kept thin) and gym | Harness and gym, both standard |
| You get | A better product agent | A better model | A fair comparison |
| Cost | Hours | GPUs, days to weeks | Inference only |

### Activity 1: a better agent (harness engineering)

Freeze the model, edit the scaffold, re-run the tasks. Nothing is trained. Three examples with the shipping gym (the numbers are illustrative):

- **Tool description.** The model keeps calling `ship(carrier="UPS")` in capitals and the gym rejects it. Adding one sentence ("carrier must be one of: usps, ups, fedex, lowercase") moves the average reward from about 0.55 to about 0.82.
- **Retry rule.** Version 1 stops at the first tool error. Version 2 shows the error text to the model and allows one more try, so "usps refuses: 8 kg over limit" becomes information.
- **Strategy in the prompt.** One line, "Always call get_order and check the weight before shipping", gives in seconds the behaviour that GRPO took 400 updates to learn in the lab.

The gain lives in your repository and helps your product only. A prompt tuned for one model can even hurt the next model.

### Activity 2: a better model (RL post-training)

Freeze the harness, run many trials, and let GRPO move the weights. That is what Stage 1 and Stage 3 of this repository do. The look-first-then-ship strategy appears in the trained policy although no code says to do it.

**Why the harness must stay thin during training.** Credit flows to whatever caused the reward. Suppose the harness quietly fixes every malformed tool call and retries. Episodes succeed and rewards are high, but the model never learns to format calls, because its mistakes never reach the reward. That is why the agent in this repository ([eks/stage2/agent/agent.py](../eks/stage2/agent/agent.py)) has no retries and no format fixing: a broken tool call ends the episode, and the verifier sees it.

**Specialization risk.** A model trained inside one harness can stumble in a different one, because its habits (when to stop, how to phrase calls) assume the old wrapper. Training across several harness variants and prompt phrasings reduces this.

The gain lives in the weights, so every team and every future harness benefits.

### Activity 3: comparing models (benchmarking)

Freeze the harness and the gym; swap only the model. Only then is a score difference about the models.

| Setup | Model A | Model B | What it means |
|---|---|---|---|
| Same gym, same standard harness | 0.62 | 0.78 | B is better at these tasks |
| A in a tuned harness, B in a thin one | 0.80 | 0.78 | Nothing: you measured harness quality |

Three ways a benchmark misleads:

- **Contamination.** If the tasks were in a model's training data, its score is memory. Keep some tasks private and rotate them.
- **Judge bias.** If the verifier is a model judge related to a contestant, scores tilt. Prefer program checks; pin a neutral judge otherwise.
- **Variance.** One trial per task is a coin flip. Run groups and report the mean over N trials, with N stated. Stage 2 of this repository runs 5 trials per task for that reason.

## When two things change at once: the ablation grid

A new model version arrives the same week someone rewrites the prompts, and the score jumps from 0.55 to 0.82. The team credits the model. The fix is to run all four combinations:

| | Old harness | New harness |
|---|---|---|
| Old model | 0.55 (start) | 0.70 (+0.15 from the harness) |
| New model | 0.60 (+0.05 from the model) | 0.82 (both, plus 0.02 from how they interact) |

Four runs instead of one show the real split. This repository uses the same idea on the Part 2 notebook: one run per setting changed, plus one with both (see [06-results-and-analysis.md](06-results-and-analysis.md#part-2-ablation)).

## Which layer needs work: read the failures

| What failed trials show | Layer at fault | Cheapest next step |
|---|---|---|
| Malformed calls, wrong tool names, gives up after errors | Harness | Fix tool docs and the retry rule (minutes to hours) |
| Clean calls, wrong decisions (wrong carrier, skips the lookup) | Model | Better prompt first; train if it must last |
| The agent did the right thing but scored 0 | Gym | Fix the verifier, and add a test for it |

Climb the cost ladder in order: prompt edit, then tool descriptions, then harness logic, then RL training. The cheap steps improve your agent. The expensive step improves the model for everyone.
