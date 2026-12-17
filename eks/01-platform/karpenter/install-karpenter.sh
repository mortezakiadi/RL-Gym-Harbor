#!/usr/bin/env bash
# Installs Karpenter on the existing lab cluster (node autoscaling).
# Follows the "Migrating from Cluster Autoscaler" steps of the Karpenter docs:
# https://karpenter.sh/docs/getting-started/migrating-from-cas/
# Run from the repo root:  bash eks/01-platform/karpenter/install-karpenter.sh
set -euo pipefail

CLUSTER_NAME=rl-gym-harbor-lab
KARPENTER_NAMESPACE=kube-system
KARPENTER_VERSION=1.15.4
AWS_PARTITION=aws
AWS_REGION=${AWS_REGION:-us-west-2}
AWS_ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
OIDC_ENDPOINT=$(aws eks describe-cluster --name "$CLUSTER_NAME" --query cluster.identity.oidc.issuer --output text)
OIDC_HOST=${OIDC_ENDPOINT#*//}
HERE=$(cd "$(dirname "$0")" && pwd)
TMP=$(mktemp -d)

# 1. The node role: the IAM role every Karpenter-launched EC2 node runs as.
cat > "$TMP/node-trust.json" <<'EOF'
{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}
EOF
aws iam create-role --role-name "KarpenterNodeRole-$CLUSTER_NAME" \
  --assume-role-policy-document "file://$TMP/node-trust.json" \
  --tags Key=project,Value=rl-gym-harbor-lab >/dev/null 2>&1 || echo "node role exists"
for p in AmazonEKSWorkerNodePolicy AmazonEKS_CNI_Policy AmazonEC2ContainerRegistryPullOnly AmazonSSMManagedInstanceCore; do
  aws iam attach-role-policy --role-name "KarpenterNodeRole-$CLUSTER_NAME" \
    --policy-arn "arn:$AWS_PARTITION:iam::aws:policy/$p"
done

# 2. The controller role: what the Karpenter pod may do in EC2 (via IRSA).
cat > "$TMP/controller-trust.json" <<EOF
{"Version":"2012-10-17","Statement":[{"Effect":"Allow",
 "Principal":{"Federated":"arn:$AWS_PARTITION:iam::$AWS_ACCOUNT_ID:oidc-provider/$OIDC_HOST"},
 "Action":"sts:AssumeRoleWithWebIdentity",
 "Condition":{"StringEquals":{"$OIDC_HOST:aud":"sts.amazonaws.com",
   "$OIDC_HOST:sub":"system:serviceaccount:$KARPENTER_NAMESPACE:karpenter"}}}]}
EOF
aws iam create-role --role-name "KarpenterControllerRole-$CLUSTER_NAME" \
  --assume-role-policy-document "file://$TMP/controller-trust.json" \
  --tags Key=project,Value=rl-gym-harbor-lab >/dev/null 2>&1 || echo "controller role exists"
sed -e "s/\${AWS_PARTITION}/$AWS_PARTITION/g; s/\${AWS_ACCOUNT_ID}/$AWS_ACCOUNT_ID/g" \
    -e "s/\${AWS_REGION}/$AWS_REGION/g; s/\${CLUSTER_NAME}/$CLUSTER_NAME/g" \
    "$HERE/controller-policy.json" > "$TMP/controller-policy.json"
aws iam put-role-policy --role-name "KarpenterControllerRole-$CLUSTER_NAME" \
  --policy-name "KarpenterControllerPolicy-$CLUSTER_NAME" \
  --policy-document "file://$TMP/controller-policy.json"

# 3. Let nodes with the node role join the cluster (EKS access entry, no aws-auth edit).
aws eks create-access-entry --cluster-name "$CLUSTER_NAME" --type EC2_LINUX \
  --principal-arn "arn:$AWS_PARTITION:iam::$AWS_ACCOUNT_ID:role/KarpenterNodeRole-$CLUSTER_NAME" \
  >/dev/null 2>&1 || echo "access entry exists"

# 4. Tag the subnets and the cluster security group so Karpenter can discover them.
SUBNETS=$(aws eks describe-cluster --name "$CLUSTER_NAME" --query 'cluster.resourcesVpcConfig.subnetIds' --output text)
SG=$(aws eks describe-cluster --name "$CLUSTER_NAME" --query cluster.resourcesVpcConfig.clusterSecurityGroupId --output text)
# shellcheck disable=SC2086
aws ec2 create-tags --tags "Key=karpenter.sh/discovery,Value=$CLUSTER_NAME" --resources $SUBNETS $SG

# 5. Install the controller with Helm, pinned to the managed "sandbox" node group.
helm upgrade --install karpenter oci://public.ecr.aws/karpenter/karpenter \
  --version "$KARPENTER_VERSION" --namespace "$KARPENTER_NAMESPACE" \
  --set "settings.clusterName=$CLUSTER_NAME" \
  --set "serviceAccount.annotations.eks\.amazonaws\.com/role-arn=arn:$AWS_PARTITION:iam::$AWS_ACCOUNT_ID:role/KarpenterControllerRole-$CLUSTER_NAME" \
  --set replicas=1 \
  --set controller.resources.requests.cpu=500m --set controller.resources.requests.memory=768Mi \
  --set controller.resources.limits.memory=768Mi \
  --set "affinity.nodeAffinity.requiredDuringSchedulingIgnoredDuringExecution.nodeSelectorTerms[0].matchExpressions[0].key=eks.amazonaws.com/nodegroup" \
  --set "affinity.nodeAffinity.requiredDuringSchedulingIgnoredDuringExecution.nodeSelectorTerms[0].matchExpressions[0].operator=In" \
  --set "affinity.nodeAffinity.requiredDuringSchedulingIgnoredDuringExecution.nodeSelectorTerms[0].matchExpressions[0].values[0]=sandbox" \
  --wait

kubectl -n "$KARPENTER_NAMESPACE" rollout status deploy/karpenter --timeout=180s
echo "Karpenter $KARPENTER_VERSION installed"
