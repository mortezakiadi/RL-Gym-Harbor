# Shared by the deploy scripts: reads config.env and works out names.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
set -a; source "$HERE/config.env"; set +a
export AWS_PROFILE AWS_REGION AWS_DEFAULT_REGION="$AWS_REGION"
# Inside the safety-timer job in AWS there is no profile: the job's own role is used.
if [ -n "${CODEBUILD_BUILD_ID:-}" ]; then unset AWS_PROFILE; fi
for t in aws eksctl kubectl python3; do command -v "$t" >/dev/null || { echo "Missing $t on this computer."; exit 1; }; done
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
BUCKET=${BUCKET:-rl-canvas-$ACCOUNT-$AWS_REGION}
# The Hugging Face token: this file, or the one saved in the canvas, or your huggingface-cli login.
if [ -z "${HF_TOKEN:-}" ]; then
  HF_TOKEN=$(python3 -c "import json,os; p=os.path.expanduser('~/.rl-canvas/secrets.json'); t=os.path.expanduser('~/.cache/huggingface/token'); print((json.load(open(p)).get('HF_TOKEN','') if os.path.exists(p) else '') or (open(t).read().strip() if os.path.exists(t) else ''))" 2>/dev/null || true)
fi
REGISTRY="$ACCOUNT.dkr.ecr.$AWS_REGION.amazonaws.com"
IMAGE_TAG=v1
POD_ROLE="rl-canvas-pods-$CLUSTER_NAME"
BUILD_ROLE="rl-canvas-codebuild-$CLUSTER_NAME"
BUILD_PROJECT="rl-canvas-image-$CLUSTER_NAME"
# The safety timer: a schedule that starts a CodeBuild job, which runs teardown.sh in AWS.
STOP_PROJECT="rl-canvas-stop-$CLUSTER_NAME"
# The images this kit builds, and for agentic RL the trial queue and KEDA's own role.
IMAGES="rl-canvas-gym rl-canvas-agent rl-canvas-runner"
AGENTIC=1
QUEUE_NAME="rl-canvas-trials-$CLUSTER_NAME"
KEDA_ROLE="rl-canvas-keda-$CLUSTER_NAME"
STOP_ROLE="rl-canvas-stop-$CLUSTER_NAME"
SCHED_ROLE="rl-canvas-scheduler-$CLUSTER_NAME"
SCHEDULE="rl-canvas-stop-$CLUSTER_NAME"
STATE="$HERE/.state"; mkdir -p "$STATE"
NEEDS_BEDROCK=1
step() { printf '\n== %s\n' "$*"; }
