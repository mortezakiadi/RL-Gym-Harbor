#!/usr/bin/env bash
# Creates everything this pipeline needs. Safe to run again: each step skips what exists.
source "$(dirname "$0")/common.sh"

step "Account and quota"
echo "Account: $ACCOUNT  Region: $AWS_REGION  Cluster: $CLUSTER_NAME  Bucket: $BUCKET"
Q=$(aws service-quotas get-service-quota --service-code ec2 --quota-code L-DB2E81BA --query Quota.Value --output text 2>/dev/null || echo 0)
echo "Running On-Demand G and VT instances quota: $Q vCPUs (this pipeline needs at least 16)"
python3 -c "import sys; sys.exit(0 if float('$Q') >= 16 else 1)" || echo "WARNING: the quota looks too small; request an increase in Service Quotas."

step "S3 bucket"
if aws s3api head-bucket --bucket "$BUCKET" 2>/dev/null; then echo "exists"; else
  if [ "$AWS_REGION" = us-east-1 ]; then aws s3api create-bucket --bucket "$BUCKET" >/dev/null
  else aws s3api create-bucket --bucket "$BUCKET" --create-bucket-configuration LocationConstraint="$AWS_REGION" >/dev/null; fi
  aws s3api put-public-access-block --bucket "$BUCKET" --public-access-block-configuration BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
  aws s3api put-bucket-tagging --bucket "$BUCKET" --tagging 'TagSet=[{Key=created-by,Value=rl-post-training-canvas}]'
  echo "created (private, encrypted by default)"
fi

step "Images (ECR + CodeBuild): $IMAGES"
for R in $IMAGES; do aws ecr describe-repositories --repository-names $R >/dev/null 2>&1 || \
  aws ecr create-repository --repository-name $R --image-scanning-configuration scanOnPush=true --tags Key=created-by,Value=rl-post-training-canvas >/dev/null; done
MISSING=0; for R in $IMAGES; do aws ecr describe-images --repository-name $R --image-ids imageTag=$IMAGE_TAG >/dev/null 2>&1 || MISSING=1; done
if [ $MISSING = 0 ]; then echo "images $IMAGE_TAG exist"; else
  if ! aws iam get-role --role-name "$BUILD_ROLE" >/dev/null 2>&1; then
    aws iam create-role --role-name "$BUILD_ROLE" --tags Key=created-by,Value=rl-post-training-canvas --assume-role-policy-document '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"codebuild.amazonaws.com"},"Action":"sts:AssumeRole"}]}' >/dev/null
    sleep 10
  fi
  aws iam put-role-policy --role-name "$BUILD_ROLE" --policy-name build --policy-document "{\"Version\":\"2012-10-17\",\"Statement\":[
    {\"Effect\":\"Allow\",\"Action\":[\"logs:CreateLogGroup\",\"logs:CreateLogStream\",\"logs:PutLogEvents\"],\"Resource\":\"*\"},
    {\"Effect\":\"Allow\",\"Action\":[\"s3:GetObject\",\"s3:GetObjectVersion\"],\"Resource\":\"arn:aws:s3:::$BUCKET/build/*\"},
    {\"Effect\":\"Allow\",\"Action\":\"ecr:GetAuthorizationToken\",\"Resource\":\"*\"},
    {\"Effect\":\"Allow\",\"Action\":[\"ecr:BatchCheckLayerAvailability\",\"ecr:InitiateLayerUpload\",\"ecr:UploadLayerPart\",\"ecr:CompleteLayerUpload\",\"ecr:PutImage\",\"ecr:BatchGetImage\"],\"Resource\":\"arn:aws:ecr:$AWS_REGION:$ACCOUNT:repository/rl-canvas-*\"}]}"
  TMP=$(mktemp -d); cp "$HERE/buildspec.yml" "$TMP/"
  if [ "$AGENTIC" = 1 ]; then cp -R "$ROOT/agentic" "$TMP/"; else cp "$ROOT/k8s/Dockerfile" "$TMP/"; fi
  (cd "$TMP" && python3 -c "
import os, zipfile
z = zipfile.ZipFile('context.zip', 'w')
for d, ds, fs in os.walk('.'):
    for f in fs:
        if f != 'context.zip': z.write(os.path.join(d, f))
")
  aws s3 cp "$TMP/context.zip" "s3://$BUCKET/build/context.zip" --quiet
  if ! aws codebuild batch-get-projects --names "$BUILD_PROJECT" --query 'projects[0].name' --output text 2>/dev/null | grep -q "$BUILD_PROJECT"; then
    aws codebuild create-project --name "$BUILD_PROJECT" --service-role "arn:aws:iam::$ACCOUNT:role/$BUILD_ROLE" \
      --source "type=S3,location=$BUCKET/build/context.zip" --artifacts type=NO_ARTIFACTS \
      --environment "type=LINUX_CONTAINER,image=aws/codebuild/standard:7.0,computeType=BUILD_GENERAL1_LARGE,privilegedMode=true,environmentVariables=[{name=REGISTRY,value=$REGISTRY},{name=IMAGE_TAG,value=$IMAGE_TAG}]" \
      --tags key=created-by,value=rl-post-training-canvas >/dev/null
  fi
  # A role or policy made seconds ago takes a little while to work everywhere in IAM. A build that fails
  # before it starts (CLIENT_ERROR while queued or provisioning) is tried again, up to 3 times.
  for TRY in 1 2 3; do
    B=$(aws codebuild start-build --project-name "$BUILD_PROJECT" --query build.id --output text)
    echo "building $B (about 15 minutes)"
    while true; do S=$(aws codebuild batch-get-builds --ids "$B" --query 'builds[0].buildStatus' --output text); [ "$S" != IN_PROGRESS ] && break; sleep 30; done
    EARLY=$(aws codebuild batch-get-builds --ids "$B" --query "builds[0].phases[?phaseStatus=='CLIENT_ERROR' && (phaseType=='QUEUED' || phaseType=='PROVISIONING')] | length(@)" --output text)
    if [ "$S" != SUCCEEDED ] && [ "$EARLY" != 0 ] && [ "$TRY" -lt 3 ]; then echo "the build could not start yet (new IAM permissions still spreading); trying again in 30 seconds"; sleep 30; continue; fi
    break
  done
  echo "build: $S"; [ "$S" = SUCCEEDED ] || { echo "Build log: aws logs tail /aws/codebuild/$BUILD_PROJECT --since 1h, or the CodeBuild console: $BUILD_PROJECT"; exit 1; }
fi

step "EKS Auto Mode cluster"
if aws eks describe-cluster --name "$CLUSTER_NAME" >/dev/null 2>&1; then echo "exists"; aws eks update-kubeconfig --name "$CLUSTER_NAME" >/dev/null; else
  sed -e "s/CLUSTER_NAME/$CLUSTER_NAME/" -e "s/AWS_REGION/$AWS_REGION/" -e "s/K8S_VERSION/$K8S_VERSION/" "$HERE/cluster.yaml" > "$STATE/cluster.yaml"
  eksctl create cluster -f "$STATE/cluster.yaml"
fi
kubectl get nodepools

step "GPU NodeClass (the default NodeClass with a 200 GiB disk)"
for i in $(seq 1 30); do kubectl get nodeclass default >/dev/null 2>&1 && break; sleep 10; done
kubectl get nodeclass default -o json | python3 -c "
import json, sys
d = json.load(sys.stdin)
spec = dict(d['spec'])
spec['ephemeralStorage'] = dict(spec.get('ephemeralStorage', {}), size='200Gi')
print(json.dumps({'apiVersion': 'eks.amazonaws.com/v1', 'kind': 'NodeClass', 'metadata': {'name': 'rl-canvas-gpu'}, 'spec': spec}))
" | kubectl apply -f -

step "IAM role for the pods (EKS Pod Identity)"
if ! aws iam get-role --role-name "$POD_ROLE" >/dev/null 2>&1; then
  aws iam create-role --role-name "$POD_ROLE" --tags Key=created-by,Value=rl-post-training-canvas --assume-role-policy-document '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"pods.eks.amazonaws.com"},"Action":["sts:AssumeRole","sts:TagSession"]}]}' >/dev/null
fi
BEDROCK=""
[ "$NEEDS_BEDROCK" = 1 ] && BEDROCK=",{\"Effect\":\"Allow\",\"Action\":[\"bedrock:InvokeModel\",\"bedrock:InvokeModelWithResponseStream\"],\"Resource\":[\"arn:aws:bedrock:*::foundation-model/*\",\"arn:aws:bedrock:*:$ACCOUNT:inference-profile/*\"]}"
aws iam put-role-policy --role-name "$POD_ROLE" --policy-name pods --policy-document "{\"Version\":\"2012-10-17\",\"Statement\":[
  {\"Effect\":\"Allow\",\"Action\":\"s3:ListBucket\",\"Resource\":\"arn:aws:s3:::$BUCKET\"},
  {\"Effect\":\"Allow\",\"Action\":[\"s3:GetObject\",\"s3:PutObject\"],\"Resource\":\"arn:aws:s3:::$BUCKET/*\"}$BEDROCK]}"
aws eks list-pod-identity-associations --cluster-name "$CLUSTER_NAME" --namespace rl-canvas --service-account rl-trainer --query 'associations[0].associationId' --output text | grep -q '^a-' || \
  aws eks create-pod-identity-association --cluster-name "$CLUSTER_NAME" --namespace rl-canvas --service-account rl-trainer --role-arn "arn:aws:iam::$ACCOUNT:role/$POD_ROLE" >/dev/null
echo "pods act as $POD_ROLE$([ "$NEEDS_BEDROCK" = 1 ] && echo ' (S3 + Bedrock)' || echo ' (S3)')"

if [ "$AGENTIC" = 1 ]; then
  step "Agentic RL: trial queue (SQS), queue permissions, KEDA"
  QUEUE_URL=$(aws sqs create-queue --queue-name "$QUEUE_NAME" --attributes VisibilityTimeout=900,MessageRetentionPeriod=86400 --tags created-by=rl-post-training-canvas --query QueueUrl --output text)
  QUEUE_ARN="arn:aws:sqs:$AWS_REGION:$ACCOUNT:$QUEUE_NAME"
  echo "queue $QUEUE_NAME"
  aws iam put-role-policy --role-name "$POD_ROLE" --policy-name trials --policy-document "{\"Version\":\"2012-10-17\",\"Statement\":[{\"Effect\":\"Allow\",\"Action\":[\"sqs:SendMessage\",\"sqs:ReceiveMessage\",\"sqs:DeleteMessage\",\"sqs:GetQueueAttributes\",\"sqs:ChangeMessageVisibility\"],\"Resource\":\"$QUEUE_ARN\"}]}"
  aws iam get-role --role-name "$KEDA_ROLE" >/dev/null 2>&1 || aws iam create-role --role-name "$KEDA_ROLE" --tags Key=created-by,Value=rl-post-training-canvas \
    --assume-role-policy-document '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"pods.eks.amazonaws.com"},"Action":["sts:AssumeRole","sts:TagSession"]}]}' >/dev/null
  aws iam put-role-policy --role-name "$KEDA_ROLE" --policy-name read-queue-length --policy-document "{\"Version\":\"2012-10-17\",\"Statement\":[{\"Effect\":\"Allow\",\"Action\":\"sqs:GetQueueAttributes\",\"Resource\":\"$QUEUE_ARN\"}]}"
  aws eks list-pod-identity-associations --cluster-name "$CLUSTER_NAME" --namespace keda --service-account keda-operator --query 'associations[0].associationId' --output text | grep -q '^a-' || \
    aws eks create-pod-identity-association --cluster-name "$CLUSTER_NAME" --namespace keda --service-account keda-operator --role-arn "arn:aws:iam::$ACCOUNT:role/$KEDA_ROLE" >/dev/null
  command -v helm >/dev/null || { echo "Missing helm on this computer (needed to install KEDA)."; exit 1; }
  helm repo add kedacore https://kedacore.github.io/charts >/dev/null 2>&1 || true
  helm repo update kedacore >/dev/null
  helm upgrade --install keda kedacore/keda --namespace keda --create-namespace --wait --timeout 10m >/dev/null
  kubectl -n keda rollout restart deploy/keda-operator >/dev/null   # pick up the Pod Identity association
  echo "KEDA installed (namespace keda); it reads the queue length as $KEDA_ROLE"
fi
step "Namespace"
kubectl apply -f "$ROOT/k8s/00-namespace-access.yaml"
if [ -n "${HF_TOKEN:-}" ]; then kubectl -n rl-canvas create secret generic rl-canvas-tokens --from-literal=HF_TOKEN="$HF_TOKEN" --dry-run=client -o yaml | kubectl apply -f -; fi

step "Safety timer"
if [ "${MAX_HOURS:-0}" = 0 ]; then echo "off (MAX_HOURS=0 in config.env)"; else
  role() {  # name, AWS service that may use it
    aws iam get-role --role-name "$1" >/dev/null 2>&1 || { aws iam create-role --role-name "$1" --tags Key=created-by,Value=rl-post-training-canvas \
      --assume-role-policy-document '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"'"$2"'"},"Action":"sts:AssumeRole"}]}' >/dev/null; sleep 10; }
  }
  role "$STOP_ROLE" codebuild.amazonaws.com
  role "$SCHED_ROLE" scheduler.amazonaws.com
  # What the teardown job may do: delete this cluster, its eksctl stacks and network, the kit's roles,
  # image build and repository, and this schedule. It can read the kit from the bucket and write logs.
  export ACCOUNT BUCKET CLUSTER_NAME AWS_REGION STOP_PROJECT SCHEDULE
  python3 - "$STATE/stop-policy.json" "$STATE/sched-policy.json" "$STATE/target.json" <<'PY'
import json, os, sys
A, B, C, R = os.environ["ACCOUNT"], os.environ["BUCKET"], os.environ["CLUSTER_NAME"], os.environ["AWS_REGION"]
P, S = os.environ["STOP_PROJECT"], os.environ["SCHEDULE"]
allow = lambda act, res: {"Effect": "Allow", "Action": act, "Resource": res}
stop = {"Version": "2012-10-17", "Statement": [
    allow(["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents", "logs:DeleteLogGroup"], "*"),
    allow(["s3:GetObject", "s3:GetObjectVersion", "s3:ListBucket"], [f"arn:aws:s3:::{B}", f"arn:aws:s3:::{B}/*"]),
    allow("eks:*", [f"arn:aws:eks:{R}:{A}:cluster/{C}", f"arn:aws:eks:{R}:{A}:*/{C}/*"]),
    allow(["eks:ListClusters", "eks:DescribeClusterVersions"], "*"),
    allow("cloudformation:*", f"arn:aws:cloudformation:{R}:{A}:stack/eksctl-{C}-*/*"),
    allow(["cloudformation:ListStacks", "cloudformation:DescribeStacks"], "*"),
    allow(["ec2:Describe*", "ec2:Delete*", "ec2:Detach*", "ec2:Disassociate*", "ec2:Revoke*", "ec2:Release*", "ec2:TerminateInstances", "elasticloadbalancing:Describe*", "elasticloadbalancing:Delete*"], "*"),
    allow(["iam:Get*", "iam:List*", "iam:Delete*", "iam:Detach*", "iam:Remove*"], [f"arn:aws:iam::{A}:role/eksctl-{C}-*", f"arn:aws:iam::{A}:role/rl-canvas-*-{C}", f"arn:aws:iam::{A}:instance-profile/eksctl-{C}-*"]),
    allow(["iam:List*", "iam:GetOpenIDConnectProvider"], "*"),
    allow(["ecr:Describe*", "ecr:DeleteRepository", "ecr:BatchDeleteImage"], f"arn:aws:ecr:{R}:{A}:repository/rl-canvas-*"),
    allow(["sqs:GetQueueUrl", "sqs:DeleteQueue"], f"arn:aws:sqs:{R}:{A}:rl-canvas-trials-{C}"),
    allow(["codebuild:BatchGetProjects", "codebuild:DeleteProject"], f"arn:aws:codebuild:{R}:{A}:project/rl-canvas-*-{C}"),
    allow(["scheduler:GetSchedule", "scheduler:DeleteSchedule"], f"arn:aws:scheduler:{R}:{A}:schedule/default/{S}")]}
sched = {"Version": "2012-10-17", "Statement": [allow("codebuild:StartBuild", f"arn:aws:codebuild:{R}:{A}:project/{P}")]}
target = {"Arn": "arn:aws:scheduler:::aws-sdk:codebuild:startBuild", "RoleArn": f"arn:aws:iam::{A}:role/rl-canvas-scheduler-{C}", "Input": json.dumps({"ProjectName": P})}
for path, doc in zip(sys.argv[1:], (stop, sched, target)): open(path, "w").write(json.dumps(doc))
PY
  aws iam put-role-policy --role-name "$STOP_ROLE" --policy-name stop --policy-document "file://$STATE/stop-policy.json"
  aws iam put-role-policy --role-name "$SCHED_ROLE" --policy-name start-teardown --policy-document "file://$STATE/sched-policy.json"
  # The job needs kubectl access to the cluster to remove the GPU nodes first.
  aws eks create-access-entry --cluster-name "$CLUSTER_NAME" --principal-arn "arn:aws:iam::$ACCOUNT:role/$STOP_ROLE" >/dev/null 2>&1 || true
  aws eks associate-access-policy --cluster-name "$CLUSTER_NAME" --principal-arn "arn:aws:iam::$ACCOUNT:role/$STOP_ROLE" \
    --policy-arn arn:aws:eks::aws:cluster-access-policy/AmazonEKSClusterAdminPolicy --access-scope type=cluster >/dev/null
  # The kit itself goes to the bucket, so the job runs the same teardown.sh you would.
  TMP=$(mktemp -d); (cd "$ROOT" && python3 -c "
import os, zipfile
z = zipfile.ZipFile('$TMP/stop.zip', 'w')
for top in ('deploy', 'k8s'):
    for d, ds, fs in os.walk(top):
        ds[:] = [x for x in ds if x != '.state']
        for f in fs: z.write(os.path.join(d, f))
z.writestr('buildspec.yml', open('deploy/stop-buildspec.yml').read())
")
  aws s3 cp "$TMP/stop.zip" "s3://$BUCKET/build/stop.zip" --quiet
  if ! aws codebuild batch-get-projects --names "$STOP_PROJECT" --query 'projects[0].name' --output text 2>/dev/null | grep -q "$STOP_PROJECT"; then
    aws codebuild create-project --name "$STOP_PROJECT" --service-role "arn:aws:iam::$ACCOUNT:role/$STOP_ROLE" --timeout-in-minutes 90 \
      --source "type=S3,location=$BUCKET/build/stop.zip" --artifacts type=NO_ARTIFACTS \
      --environment "type=LINUX_CONTAINER,image=aws/codebuild/standard:7.0,computeType=BUILD_GENERAL1_SMALL" \
      --tags key=created-by,value=rl-post-training-canvas >/dev/null
  fi
  AT=$(python3 -c "import datetime, os; print((datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=float(os.environ.get('MAX_HOURS', '8')))).strftime('%Y-%m-%dT%H:%M:%S'))")
  aws scheduler delete-schedule --name "$SCHEDULE" >/dev/null 2>&1 || true
  aws scheduler create-schedule --name "$SCHEDULE" --schedule-expression "at($AT)" --schedule-expression-timezone UTC \
    --flexible-time-window Mode=OFF --action-after-completion DELETE --target "file://$STATE/target.json" >/dev/null
  echo "on: unless teardown.sh runs first, AWS deletes the cluster at $AT UTC ($MAX_HOURS hours from now)"
fi
step "Done. Next: bash deploy/run.sh trial"
