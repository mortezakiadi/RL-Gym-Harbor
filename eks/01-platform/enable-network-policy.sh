#!/usr/bin/env bash
# Turns on NetworkPolicy enforcement in the VPC CNI add-on (needed for Stage 2 isolation).
#
# Pass the add-on's existing IAM role again. If you leave --service-account-role-arn
# out, the update removes the IRSA annotation from the aws-node service account.
# Running nodes keep working until they restart; every NEW node then fails with
# "ec2:DescribeNetworkInterfaces ... UnauthorizedOperation", aws-node crash-loops,
# and the node stays NotReady ("cni plugin not initialized"). That happened in this
# lab when spot reclaimed both system nodes an hour after the update.
set -euo pipefail
CLUSTER=rl-gym-harbor-lab
ROLE=$(aws eks describe-addon --cluster-name $CLUSTER --addon-name vpc-cni \
        --query addon.serviceAccountRoleArn --output text)
aws eks update-addon --cluster-name $CLUSTER --addon-name vpc-cni \
  --service-account-role-arn "$ROLE" \
  --configuration-values '{"enableNetworkPolicy":"true"}' \
  --resolve-conflicts OVERWRITE
aws eks wait addon-active --cluster-name $CLUSTER --addon-name vpc-cni
kubectl get sa -n kube-system aws-node -o jsonpath='{.metadata.annotations.eks\.amazonaws\.com/role-arn}'; echo
kubectl rollout status ds/aws-node -n kube-system --timeout=300s
