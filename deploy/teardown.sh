#!/usr/bin/env bash
# Deletes everything setup.sh created, then checks each service directly.
#   bash deploy/teardown.sh                 keeps the S3 bucket (your results)
#   bash deploy/teardown.sh --delete-bucket also empties and deletes the bucket
source "$(dirname "$0")/common.sh"
TIMER_JOB=${CODEBUILD_BUILD_ID:+1}   # set when the safety timer runs this in AWS
step "Safety timer"
aws scheduler delete-schedule --name "$SCHEDULE" >/dev/null 2>&1 && echo "cancelled" || echo "none waiting"
step "Workloads and GPU nodes"
if aws eks describe-cluster --name "$CLUSTER_NAME" >/dev/null 2>&1; then
  aws eks update-kubeconfig --name "$CLUSTER_NAME" >/dev/null
  # Remember the cluster's machines, to check afterwards that each one is really gone.
  kubectl get nodes -o jsonpath='{range .items[*]}{.spec.providerID}{"\n"}{end}' 2>/dev/null | sed 's#.*/##' | grep '^i-' > "$STATE/instances.txt" || true
  kubectl delete namespace rl-canvas --ignore-not-found --wait=true --timeout=10m || true
  kubectl delete nodepool gpu-g6e --ignore-not-found || true
  for i in $(seq 1 30); do [ "$(kubectl get nodeclaims --no-headers 2>/dev/null | grep -c gpu-)" = 0 ] && break; sleep 10; done
  kubectl delete nodeclass rl-canvas-gpu --ignore-not-found || true
  step "Cluster (about 10 minutes)"
  eksctl delete cluster --name "$CLUSTER_NAME" --region "$AWS_REGION" --wait
  # update-kubeconfig added this cluster to your kubeconfig; remove it so kubectl does not point at a deleted cluster.
  K="arn:aws:eks:$AWS_REGION:$ACCOUNT:cluster/$CLUSTER_NAME"
  if [ "$(kubectl config current-context 2>/dev/null)" = "$K" ]; then kubectl config unset current-context >/dev/null; fi
  kubectl config delete-context "$K" >/dev/null 2>&1 || true; kubectl config delete-cluster "$K" >/dev/null 2>&1 || true; kubectl config unset "users.$K" >/dev/null 2>&1 || true
else echo "no cluster $CLUSTER_NAME"; fi
step "IAM roles, image build, image repository, safety timer job"
ROLES="$POD_ROLE $BUILD_ROLE $SCHED_ROLE"; [ "$AGENTIC" = 1 ] && ROLES="$ROLES $KEDA_ROLE"; [ -z "$TIMER_JOB" ] && ROLES="$ROLES $STOP_ROLE"
for r in $ROLES; do
  if aws iam get-role --role-name "$r" >/dev/null 2>&1; then
    for p in $(aws iam list-role-policies --role-name "$r" --query PolicyNames --output text); do aws iam delete-role-policy --role-name "$r" --policy-name "$p"; done
    aws iam delete-role --role-name "$r" && echo "deleted role $r"
  fi
done
aws codebuild delete-project --name "$BUILD_PROJECT" >/dev/null 2>&1 && echo "deleted CodeBuild project $BUILD_PROJECT" || true
[ -z "$TIMER_JOB" ] && { aws codebuild delete-project --name "$STOP_PROJECT" >/dev/null 2>&1 && echo "deleted CodeBuild project $STOP_PROJECT" || true; }
# The build logs of the image build and of the timer job.
aws logs delete-log-group --log-group-name "/aws/codebuild/$BUILD_PROJECT" >/dev/null 2>&1 && echo "deleted its build logs" || true
[ -z "$TIMER_JOB" ] && { aws logs delete-log-group --log-group-name "/aws/codebuild/$STOP_PROJECT" >/dev/null 2>&1 || true; }
for R in $IMAGES; do aws ecr delete-repository --repository-name $R --force >/dev/null 2>&1 && echo "deleted ECR repository $R" || true; done
if [ "$AGENTIC" = 1 ]; then
  Q=$(aws sqs get-queue-url --queue-name "$QUEUE_NAME" --query QueueUrl --output text 2>/dev/null) && aws sqs delete-queue --queue-url "$Q" && echo "deleted queue $QUEUE_NAME" || true
fi
if [ "${1:-}" = --delete-bucket ]; then
  step "Bucket"
  aws s3 rm "s3://$BUCKET" --recursive --quiet || true
  aws s3api delete-bucket --bucket "$BUCKET" && echo "deleted $BUCKET" || true
fi
step "Check: what is left"
left=0
aws eks describe-cluster --name "$CLUSTER_NAME" >/dev/null 2>&1 && { echo "cluster still exists"; left=1; }
# Auto Mode machines do not show up in a tag-filtered EC2 search, so each recorded machine is asked for by id.
if [ -s "$STATE/instances.txt" ]; then
  n=$(aws ec2 describe-instances --instance-ids $(cat "$STATE/instances.txt") --query "length(Reservations[].Instances[?State.Name!='terminated' && State.Name!='shutting-down'][])" --output text 2>/dev/null || echo 0)
  [ "$n" != 0 ] && { echo "$n EC2 machines of the cluster still run"; left=1; } || echo "all $(wc -l < "$STATE/instances.txt" | tr -d ' ') machines of the cluster are gone"
fi
aws scheduler get-schedule --name "$SCHEDULE" >/dev/null 2>&1 && { echo "safety timer schedule still exists"; left=1; }
for r in $ROLES; do aws iam get-role --role-name "$r" >/dev/null 2>&1 && { echo "role $r still exists"; left=1; }; done
for R in $IMAGES; do aws ecr describe-repositories --repository-names $R >/dev/null 2>&1 && { echo "ECR repository $R still exists"; left=1; }; done
[ "$AGENTIC" = 1 ] && aws sqs get-queue-url --queue-name "$QUEUE_NAME" >/dev/null 2>&1 && { echo "queue $QUEUE_NAME still exists"; left=1; }
aws codebuild batch-get-projects --names "$BUILD_PROJECT" --query 'projects[0].name' --output text 2>/dev/null | grep -q "$BUILD_PROJECT" && { echo "CodeBuild project still exists"; left=1; }
aws cloudformation describe-stacks --stack-name "eksctl-$CLUSTER_NAME-cluster" >/dev/null 2>&1 && { echo "eksctl CloudFormation stack still exists"; left=1; }
aws s3api head-bucket --bucket "$BUCKET" >/dev/null 2>&1 && echo "bucket $BUCKET kept (results); delete with --delete-bucket"
[ $left = 0 ] && echo "Nothing else is left." || exit 1
