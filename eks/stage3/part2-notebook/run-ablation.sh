#!/usr/bin/env bash
# Runs the Part 2 notebook in several variants at once, each on its own GPU node.
# Each variant changes ONE thing (or, for the last one, the two together), so a
# difference in the result can be credited to the setting that changed.
#   base      : the notebook exactly as written (learning_rate 5e-6, temperature 1.0)
#   temp15    : sampling temperature 1.5 instead of 1.0
#   lr5e5     : learning rate 5e-5 instead of 5e-6
#   temp15lr5e5 : both
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)

kubectl create configmap part2-runner -n rl-lab --from-file="$HERE/run_notebook.py" \
  --dry-run=client -o yaml | kubectl apply -f -

launch() {   # $1 = variant name, $2 = NB_REPLACE json
  sed -e "s/name: part2-grpo-notebook/name: part2-$1/" \
      -e "s/value: part2-run}/value: part2-$1}/" "$HERE/part2-job.yaml" \
  | python3 -c "
import sys, yaml, json
docs = list(yaml.safe_load_all(sys.stdin))
c = docs[0]['spec']['template']['spec']['containers'][0]
c['env'].append({'name': 'NB_REPLACE', 'value': sys.argv[1]})
print(yaml.safe_dump(docs[0]))" "$2" | kubectl apply -f -
}

TEMP='["beta=0.04,", "beta=0.04,\n    temperature=1.5,"]'
LR='["learning_rate=5e-6,", "learning_rate=5e-5,"]'
# Balanced tasks: one third of orders per best carrier, instead of uniform 1-28 kg
# (with uniform weights fedex is the best answer for 18 of 28 weights).
BAL='["    weight = random.randint(1, 28)", "    weight = random.randint(*random.choice([(1, 5), (6, 10), (11, 28)]))"]'

# 4 prompts per GRPO step instead of 1 (16 x 2 accumulation = 32 completions = 4 prompts x 8), 300 steps.
# (A plain batch of 32 ran out of memory on the 16 GB T4.)
BIG='["per_device_train_batch_size=8,", "per_device_train_batch_size=16,\n    gradient_accumulation_steps=2,"], ["max_steps=150,", "max_steps=300,"]'

# Usage: bash run-ablation.sh temp15 lr5e5 temp15lr5e5 balanced
for v in "${@:-temp15 lr5e5 temp15lr5e5}"; do
  case "$v" in
    temp15)      launch temp15      "[$TEMP]" ;;
    lr5e5)       launch lr5e5       "[$LR]" ;;
    temp15lr5e5) launch temp15lr5e5 "[$TEMP, $LR]" ;;
    balanced)    launch balanced    "[$TEMP, $LR, $BAL]" ;;
    balanced-big) launch balanced-big "[$TEMP, $LR, $BAL, $BIG]" ;;
    *) echo "unknown variant $v"; exit 1 ;;
  esac
done
