#!/usr/bin/env bash
# Runs the pipeline on the cluster made by setup.sh.
#   bash deploy/run.sh trial    every stage for a few steps (TRIAL_MAX_STEPS, TRIAL_TRAIN_ROWS)
#   bash deploy/run.sh          the full run
#   bash deploy/run.sh status   jobs, pods and GPU nodes right now
source "$(dirname "$0")/common.sh"
MODE=${1:-full}
aws eks update-kubeconfig --name "$CLUSTER_NAME" >/dev/null
if [ "$MODE" = status ]; then kubectl -n rl-canvas get jobs,pods -o wide; kubectl get nodeclaims; exit 0; fi
MAXS=0; ROWS=0; [ "$MODE" = trial ] && { MAXS=$TRIAL_MAX_STEPS; ROWS=$TRIAL_TRAIN_ROWS; }
# Whichever way the run ends, the results come back; after a full run, AUTO_TEARDOWN=1 deletes everything but the bucket.
finish() {
  local rc=$?; trap - EXIT
  step "Results"
  mkdir -p "$ROOT/results"
  aws s3 cp "s3://$BUCKET/runs/" "$ROOT/results/" --recursive --quiet --exclude "*/model/*" || true
  echo "logs, metrics and scores are in $ROOT/results; models stay in s3://$BUCKET/runs/<stage>/model"
  
  if [ "$MODE" = full ] && [ "${AUTO_TEARDOWN:-0}" = 1 ]; then step "Automatic teardown (AUTO_TEARDOWN=1)"; bash "$HERE/teardown.sh" || rc=1; fi
  exit $rc
}
trap finish EXIT

step "Project Code"
TAG=$(bash "$HERE/push_code.sh"); echo "${TAG:-no Project Code}"

step "Shared settings"
OUT="$STATE/rendered"; rm -rf "$OUT"; mkdir -p "$OUT"
for f in "$ROOT"/k8s/*.yaml; do
  sed -e "s|YOUR_BUCKET|$BUCKET|g" -e "s|YOUR_REGISTRY|$REGISTRY|g" -e "s|YOUR_REGION|$AWS_REGION|g" -e "s|YOUR_CODE_TAG|$TAG|g" "$f" > "$OUT/$(basename "$f")"
done
python3 - "$OUT/02-settings.yaml" "$MAXS" "$ROWS" <<'PY'
import sys
p, steps, rows = sys.argv[1:]
open(p, "a").write(f'  RLC_MAX_STEPS: "{steps}"\n  RLC_TRAIN_ROWS: "{rows}"\n')
PY
for f in "$OUT"/0[0-9]-*.yaml; do case "$f" in *01-secrets*) ;; *) kubectl apply -f "$f";; esac; done

wait_job() {  # prints progress every 30 seconds; returns 0 when the job succeeded
  local job=$1 t0=$(date +%s)
  while true; do
    s=$(kubectl -n rl-canvas get job "$job" -o jsonpath='{.status.succeeded}/{.status.failed}' 2>/dev/null || echo "/")
    [ "${s%/*}" = 1 ] && { echo "  $job: done after $(( ($(date +%s)-t0)/60 )) min"; return 0; }
    [ -n "${s#*/}" ] && [ "${s#*/}" != 0 ] && { echo "  $job: FAILED"; kubectl -n rl-canvas logs "job/$job" --tail=40 || true; return 1; }
    p=$(kubectl -n rl-canvas get pods -l job-name="$job" -o jsonpath='{.items[0].status.phase}' 2>/dev/null || true)
    n=$(kubectl get nodeclaims --no-headers 2>/dev/null | wc -l | tr -d ' ')
    echo "  $job: pod ${p:-waiting}, node claims $n, $(( ($(date +%s)-t0)/60 )) min"
    sleep 30
  done
}
job_of() { awk '/^kind: Job/{j=1} j && /^  name:/{print $2; exit}' "$1"; }
run_job_file() {  # applies one Job file and waits for it
  local f=$1 job; job=$(job_of "$f")
  kubectl -n rl-canvas delete job "$job" --ignore-not-found >/dev/null
  kubectl apply -f "$f"
  wait_job "$job"
}
agentic_run() {  # the vLLM server the agents call, the trial sandboxes (KEDA), then the GRPO trainer
  step "Agentic RL: vLLM server, trial sandboxes, GRPO trainer"
  local A="$STATE/agentic"; rm -rf "$A"; mkdir -p "$A"
  QUEUE_URL=$(aws sqs get-queue-url --queue-name "$QUEUE_NAME" --query QueueUrl --output text)
  aws sqs purge-queue --queue-url "$QUEUE_URL" 2>/dev/null || true
  aws s3 rm "s3://$BUCKET/runs/agentic/" --recursive --quiet || true
  eval "$(python3 -c "
import json; c = json.load(open('$ROOT/agentic/agentic.json'))
print('MODEL_ID=%s MAX_PARALLEL=%d MAX_TURNS=%d TRIAL_TIMEOUT=%d TRIAL_CPU=%s RUNTIME_CLASS=%s' % (c['model'], c['max_parallel'], c['max_turns'], c['trial_timeout_s'], c['trial_cpu'], c.get('runtime_class') or 'none'))")"
  for f in "$ROOT"/agentic/k8s/*.yaml; do
    sed -e "s|YOUR_BUCKET|$BUCKET|g" -e "s|YOUR_REGISTRY|$REGISTRY|g" -e "s|YOUR_REGION|$AWS_REGION|g" -e "s|YOUR_QUEUE_URL|$QUEUE_URL|g" \
        -e "s|AGENT_MODEL|$MODEL_ID|g" -e "s|GPU_FAMILY|g6e|g" -e "s|MAX_PARALLEL|$MAX_PARALLEL|g" -e "s|\"MAX_TURNS\"|\"$MAX_TURNS\"|g" \
        -e "s|TRIAL_TIMEOUT|$TRIAL_TIMEOUT|g" -e "s|TRIAL_CPU|$TRIAL_CPU|g" -e "s|RUNTIME_CLASS|$RUNTIME_CLASS|g" -e "/runtimeClassName: none/d" -e "s|TRIAL_STEPS|$MAXS|g" "$f" > "$A/$(basename "$f")"
  done
  kubectl apply -f "$A/agent-vllm.yaml"
  echo "  waiting for the vLLM server (a GPU node starts, then the model loads)"
  kubectl -n rl-canvas rollout status deploy/vllm-agent --timeout=40m
  kubectl apply -f "$A/trial-scaledjob.yaml"
  kubectl -n rl-canvas create configmap agentic-trainer --from-file=trainer.py="$ROOT/agentic/trainer/trainer.py" \
    --from-file=agentic.json="$ROOT/agentic/agentic.json" --from-file=instructions.json="$ROOT/agentic/tasks/instructions.json" --dry-run=client -o yaml | kubectl apply --server-side --force-conflicts -f -   # server-side: the task list is too big for the last-applied annotation
  run_job_file "$A/trainer-job.yaml" || { kubectl -n rl-canvas logs job/agentic-grpo --tail=60 || true; return 1; }
  kubectl -n rl-canvas logs job/agentic-grpo | grep -E "^(Agentic GRPO|step |EVAL )" || true
  kubectl delete -f "$A/trial-scaledjob.yaml" --ignore-not-found >/dev/null
  kubectl delete -f "$A/agent-vllm.yaml" --ignore-not-found >/dev/null
}
run_stage() {  # number, file prefix; a Pareto Sweep stage has one Job file per weight, run one after another
  local n=$1 pre=$2
  step "Stage $n"
  for f in "$OUT"/$pre-1-*.yaml; do [ -e "$f" ] || continue; kubectl apply -f "$f"; kubectl -n rl-canvas rollout status deploy/vllm-$n --timeout=40m; done
  for f in "$OUT"/$pre-2-*.yaml; do run_job_file "$f" || exit 1; done
  for f in "$OUT"/$pre-1-*.yaml; do [ -e "$f" ] || continue; kubectl delete -f "$f" --ignore-not-found; done
}
agentic_run || exit 1

