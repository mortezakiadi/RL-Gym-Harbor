#!/usr/bin/env bash
# Stage 2/3 per-pod AWS permissions (IRSA). Each pod gets only what its job needs.
#   trial-runner  (sandbox pods) : take/delete one queue message, write trial results
#   keda-operator (KEDA)         : read the queue depth, nothing else
#   vllm-sync     (vLLM pod)     : read the trainer's published LoRA adapters (Stage 3)
#   grpo-trainer  (trainer, orchestrator) : read/write the bucket + send queue messages
set -euo pipefail
CLUSTER=rl-gym-harbor-lab
ACCT=$(aws sts get-caller-identity --query Account --output text)
BUCKET=rl-gym-harbor-lab-ceb31d4c
QUEUE_ARN="arn:aws:sqs:us-west-2:${ACCT}:rl-lab-trials"

policy() {   # $1 = name, $2 = JSON statements
  local arn="arn:aws:iam::${ACCT}:policy/rl-lab-$1"
  aws iam create-policy --policy-name "rl-lab-$1" --tags Key=project,Value=rl-gym-harbor-lab \
    --policy-document "{\"Version\":\"2012-10-17\",\"Statement\":$2}" >/dev/null 2>&1 \
    || aws iam create-policy-version --policy-arn "$arn" --set-as-default \
       --policy-document "{\"Version\":\"2012-10-17\",\"Statement\":$2}" >/dev/null
  echo "$arn"
}

TRIAL=$(policy trial-runner "[
 {\"Effect\":\"Allow\",\"Action\":[\"sqs:ReceiveMessage\",\"sqs:DeleteMessage\",\"sqs:ChangeMessageVisibility\"],\"Resource\":\"$QUEUE_ARN\"},
 {\"Effect\":\"Allow\",\"Action\":[\"s3:PutObject\"],\"Resource\":[\"arn:aws:s3:::$BUCKET/eval-*\",\"arn:aws:s3:::$BUCKET/stage3/rollouts/*\"]}]")
KEDA=$(policy keda-queue-reader "[
 {\"Effect\":\"Allow\",\"Action\":[\"sqs:GetQueueAttributes\"],\"Resource\":\"$QUEUE_ARN\"}]")
SYNC=$(policy vllm-sync "[
 {\"Effect\":\"Allow\",\"Action\":[\"s3:GetObject\"],\"Resource\":\"arn:aws:s3:::$BUCKET/stage3/policy/*\"},
 {\"Effect\":\"Allow\",\"Action\":[\"s3:ListBucket\"],\"Resource\":\"arn:aws:s3:::$BUCKET\"}]")
TRAINER_SQS=$(policy trainer-queue "[
 {\"Effect\":\"Allow\",\"Action\":[\"sqs:SendMessage\",\"sqs:GetQueueAttributes\",\"sqs:PurgeQueue\"],\"Resource\":\"$QUEUE_ARN\"}]")

eksctl create iamserviceaccount --cluster $CLUSTER --namespace rl-lab --name trial-runner \
  --attach-policy-arn "$TRIAL" --approve --override-existing-serviceaccounts
eksctl create iamserviceaccount --cluster $CLUSTER --namespace rl-lab --name vllm-sync \
  --attach-policy-arn "$SYNC" --approve --override-existing-serviceaccounts
eksctl create iamserviceaccount --cluster $CLUSTER --namespace keda --name keda-operator \
  --attach-policy-arn "$KEDA" --approve --override-existing-serviceaccounts
# The grpo-trainer account already exists from Stage 1 (S3). Add queue sending to its role.
ROLE=$(kubectl get sa -n rl-lab grpo-trainer -o jsonpath='{.metadata.annotations.eks\.amazonaws\.com/role-arn}')
aws iam attach-role-policy --role-name "${ROLE##*/}" --policy-arn "$TRAINER_SQS"
# KEDA must restart to pick up its new identity.
kubectl rollout restart deploy/keda-operator -n keda
kubectl rollout status deploy/keda-operator -n keda --timeout=120s
