#!/usr/bin/env bash
# Deletes everything this lab created, then lists anything still tagged
# project=rl-gym-harbor-lab. Run from the repo root with the same AWS profile.
set -uo pipefail
CLUSTER=rl-gym-harbor-lab
REGION=${AWS_REGION:-us-west-2}
BUCKET=${BUCKET:-rl-gym-harbor-lab-ceb31d4c}
ACCT=$(aws sts get-caller-identity --query Account --output text)

echo "== 1. workloads first, so Karpenter removes its own nodes"
kubectl delete namespace rl-lab --wait=true --timeout=300s
kubectl delete nodepool --all --wait=true --timeout=300s
kubectl delete ec2nodeclass --all --wait=true --timeout=300s

echo "== 2. any Karpenter instance left behind"
IDS=$(aws ec2 describe-instances --region "$REGION" \
  --filters "Name=tag:karpenter.sh/discovery,Values=$CLUSTER" "Name=tag-key,Values=karpenter.sh/nodepool" \
            "Name=instance-state-name,Values=pending,running,stopping,stopped" \
  --query 'Reservations[].Instances[].InstanceId' --output text)
[ -n "$IDS" ] && aws ec2 terminate-instances --region "$REGION" --instance-ids $IDS >/dev/null

echo "== 3. IAM created outside eksctl"
for r in KarpenterControllerRole-$CLUSTER; do
  aws iam delete-role-policy --role-name "$r" --policy-name "KarpenterControllerPolicy-$CLUSTER" 2>/dev/null
  aws iam delete-role --role-name "$r" 2>/dev/null
done
for p in $(aws iam list-attached-role-policies --role-name KarpenterNodeRole-$CLUSTER --query 'AttachedPolicies[].PolicyArn' --output text 2>/dev/null); do
  aws iam detach-role-policy --role-name KarpenterNodeRole-$CLUSTER --policy-arn "$p"
done
for ip in $(aws iam list-instance-profiles-for-role --role-name KarpenterNodeRole-$CLUSTER --query 'InstanceProfiles[].InstanceProfileName' --output text 2>/dev/null); do
  aws iam remove-role-from-instance-profile --instance-profile-name "$ip" --role-name KarpenterNodeRole-$CLUSTER
  aws iam delete-instance-profile --instance-profile-name "$ip"
done
aws iam delete-role --role-name KarpenterNodeRole-$CLUSTER 2>/dev/null

echo "== 4. the cluster (also deletes the eksctl-managed IRSA roles)"
eksctl delete cluster --name "$CLUSTER" --region "$REGION" --disable-nodegroup-eviction --wait

echo "== 5. customer-managed IAM policies (after the roles that used them are gone)"
for n in trial-runner keda-queue-reader vllm-sync trainer-queue; do
  arn="arn:aws:iam::$ACCT:policy/rl-lab-$n"
  for v in $(aws iam list-policy-versions --policy-arn "$arn" --query 'Versions[?!IsDefaultVersion].VersionId' --output text 2>/dev/null); do
    aws iam delete-policy-version --policy-arn "$arn" --version-id "$v"
  done
  aws iam delete-policy --policy-arn "$arn" 2>/dev/null
done

echo "== 6. queue, images, bucket"
Q=$(aws sqs get-queue-url --region "$REGION" --queue-name rl-lab-trials --query QueueUrl --output text 2>/dev/null) \
  && aws sqs delete-queue --region "$REGION" --queue-url "$Q"
for r in mini-gym gym agent runner; do
  aws ecr delete-repository --region "$REGION" --repository-name "rl-lab/$r" --force >/dev/null 2>&1
done
aws s3 rb "s3://$BUCKET" --force >/dev/null

echo "== 7. check: anything still tagged project=rl-gym-harbor-lab"
aws resourcegroupstaggingapi get-resources --region "$REGION" \
  --tag-filters Key=project,Values=rl-gym-harbor-lab --query 'ResourceTagMappingList[].ResourceARN' --output text
aws ec2 describe-instances --region "$REGION" --filters "Name=tag:karpenter.sh/discovery,Values=$CLUSTER" \
  "Name=instance-state-name,Values=pending,running" --query 'Reservations[].Instances[].InstanceId' --output text
aws eks list-clusters --region "$REGION" --output text
